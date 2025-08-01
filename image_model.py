import io
import os
import random
import urllib.parse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, Subset

from datasets import load_dataset

# ============================================================================
# 1. Определение класса датасета YFCC с аугментациями
# ============================================================================

class YFCCDataset(Dataset):
    def __init__(self, dataset_stream, transform_1=None, transform_2=None, max_samples=5000):
        """
        Загружает данные из потока. Для каждого объекта:
          – загружается изображение (PIL.Image).
          – применяются две разные аугментации для создания позитивной пары.
        """
        self.transform_1 = transform_1
        self.transform_2 = transform_2
        self.data = []
        self.original_images = []  # Для визуализации

        print("Загрузка и предварительная обработка данных...")
        count = 0
        for item in dataset_stream.take(max_samples):
            try:
                img_bytes = item['img']
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue

            self.data.append({
                'image': image,
                'label': count  # Уникальный идентификатор
            })
            self.original_images.append(image)
            count += 1
        print(f"Всего собрано образцов: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        image = sample['image']
        # Применяем две разные аугментации
        if self.transform_1 is not None:
            image_1 = self.transform_1(image)
        else:
            image_1 = image
        if self.transform_2 is not None:
            image_2 = self.transform_2(image)
        else:
            image_2 = image
        return {
            'image_1': image_1,
            'image_2': image_2,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'index': idx  # Добавляем индекс для визуализации
        }

# ============================================================================
# 2. Определение модели на базе свёрточных нейронных сетей (CNN)
# ============================================================================

class SimpleCNN(nn.Module):
    def __init__(self, embed_dim=128):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),  # (batch,64,64,64)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # (batch,64,32,32)
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (batch,128,32,32)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # (batch,128,16,16)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),# (batch,256,16,16)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # (batch,256,8,8)
            nn.Conv2d(256, 512, kernel_size=3, padding=1),# (batch,512,8,8)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))                   # (batch,512,1,1)
        )
        self.fc = nn.Linear(512, embed_dim)
    
    def forward(self, x):
        features = self.conv_layers(x)
        features = features.view(features.size(0), -1)  # (batch,512)
        embeddings = self.fc(features)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        return embeddings

class MultimodalModel(nn.Module):
    def __init__(self, embed_dim=128):
        super(MultimodalModel, self).__init__()
        self.cnn = SimpleCNN(embed_dim)
    
    def forward(self, images):
        image_embeddings = self.cnn(images)
        return image_embeddings

# ============================================================================
# 3. Функция потерь NT-Xent (InfoNCE для SimCLR)
# ============================================================================

class NT_Xent(nn.Module):
    def __init__(self, batch_size, temperature=0.5):
        super(NT_Xent, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.mask = self._get_correlated_mask().type(torch.bool)

    def _get_correlated_mask(self):
        N = 2 * self.batch_size
        mask = torch.ones((N, N), dtype=torch.float32)
        mask.fill_diagonal_(0)
        for i in range(self.batch_size):
            mask[i, self.batch_size + i] = 0
            mask[self.batch_size + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        N = 2 * self.batch_size
        z = torch.cat((z_i, z_j), dim=0)
        sim = torch.matmul(z, z.T) / self.temperature
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)
        positives = torch.cat([sim_i_j, sim_j_i], dim=0)
        negatives = sim[self.mask].view(N, -1)
        logits = torch.cat((positives.unsqueeze(1), negatives), dim=1)
        labels = torch.zeros(N, dtype=torch.long).to(z.device)
        loss = self.criterion(logits, labels)
        loss = loss / N
        return loss

# ============================================================================
# 4. Функции для оценки модели и визуализации
# ============================================================================

def compute_retrieval_metrics(sim_matrix, query_labels, gallery_labels, k_values=[1, 5, 10]):
    """
    Вычисляет метрики на основе матрицы сходства.
    
    Для каждого запроса находит ранг первого совпадения в галерее.
    Далее вычисляются:
      - Recall@k: доля запросов, для которых нужный объект найден в топ-k.
      - Улучшенный Precision@k: для каждого запроса, если нужный объект находится 
        среди топ-k, его вклад равен 1/(ранг), иначе 0. Среднее значение по всем запросам.
      - F1@k: гармоническое среднее между Recall и Precision.
    Также возвращаются Median Rank и MRR.
    """
    num_queries = sim_matrix.shape[0]
    ranks = []
    for i in range(num_queries):
        sorted_indices = np.argsort(-sim_matrix[i])
        sorted_gallery_labels = gallery_labels[sorted_indices]
        correct_label = query_labels[i]
        match_indices = np.where(sorted_gallery_labels == correct_label)[0]
        if len(match_indices) > 0:
            rank = match_indices[0] + 1  # ранги начинаются с 1
        else:
            rank = len(gallery_labels) + 1
        ranks.append(rank)
    ranks = np.array(ranks)
    metrics = {}
    for k in k_values:
        recall = np.mean(ranks <= k)
        # Улучшенный расчет Precision: если нужный объект найден в топ-k, вклад = 1/ранг
        precision = np.mean([1.0/r if r <= k else 0.0 for r in ranks])
        if (precision + recall) > 0:
            f1 = (2 * precision * recall) / (precision + recall)
        else:
            f1 = 0
        metrics[f"Recall@{k}"] = recall
        metrics[f"Precision@{k}"] = precision
        metrics[f"F1@{k}"] = f1
    metrics["Median Rank"] = np.median(ranks)
    metrics["MRR"] = np.mean(1.0 / ranks)
    return metrics, ranks

def evaluate_model(model, query_loader, gallery_loader, device, k_values=[1, 5, 10]):
    """
    Оценивает модель на отдельном наборе запросов и галереи.
    """
    model.eval()
    all_query_embeddings = []
    all_query_labels = []
    with torch.no_grad():
        for batch in query_loader:
            images = batch['image_1'].to(device)
            embeddings = model(images)
            all_query_embeddings.append(embeddings.cpu())
            all_query_labels.extend(batch['label'].cpu().numpy())
    all_query_embeddings = torch.cat(all_query_embeddings, dim=0).numpy()
    all_query_labels = np.array(all_query_labels)
    
    all_gallery_embeddings = []
    all_gallery_labels = []
    with torch.no_grad():
        for batch in gallery_loader:
            images = batch['image_2'].to(device)
            embeddings = model(images)
            all_gallery_embeddings.append(embeddings.cpu())
            all_gallery_labels.extend(batch['label'].cpu().numpy())
    all_gallery_embeddings = torch.cat(all_gallery_embeddings, dim=0).numpy()
    all_gallery_labels = np.array(all_gallery_labels)
    
    sim_matrix = np.matmul(all_query_embeddings, all_gallery_embeddings.T)
    metrics, ranks = compute_retrieval_metrics(sim_matrix, all_query_labels, all_gallery_labels, k_values)
    print("\nОценка модели:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    return metrics, ranks, all_query_embeddings, all_gallery_embeddings, all_query_labels, all_gallery_labels

def plot_metrics_over_epochs(metrics_list, k_values=[1, 5, 10]):
    epochs = range(1, len(metrics_list) + 1)
    for k in k_values:
        recalls = [metrics[f'Recall@{k}'] for metrics in metrics_list]
        plt.plot(epochs, recalls, marker='o', label=f'Recall@{k}')
    plt.xlabel('Эпоха')
    plt.ylabel('Recall@k')
    plt.title('Recall@k по эпохам')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    median_ranks = [metrics['Median Rank'] for metrics in metrics_list]
    plt.plot(epochs, median_ranks, marker='o', color='red')
    plt.xlabel('Эпоха')
    plt.ylabel('Median Rank')
    plt.title('Median Rank по эпохам')
    plt.grid(True)
    plt.show()

def visualize_recommendations(dataset, query_embeddings, gallery_embeddings, query_labels, gallery_labels, num_samples=5, k=5):
    """
    Визуализирует рекомендации для случайных запросов.
    """
    for _ in range(num_samples):
        idx = random.randint(0, len(query_embeddings) - 1)
        query_embed = query_embeddings[idx]
        sims = query_embed @ gallery_embeddings.T
        topk_indices = np.argsort(-sims)[:k]
        query_image = dataset.original_images[query_labels[idx]]
        
        fig, axes = plt.subplots(1, k+1, figsize=(15, 5))
        axes[0].imshow(query_image)
        axes[0].set_title('Запрос')
        axes[0].axis('off')
        
        for i, gallery_idx in enumerate(topk_indices):
            recommended_image = dataset.original_images[gallery_labels[gallery_idx]]
            cosine_similarity = sims[gallery_idx]
            axes[i+1].imshow(recommended_image)
            axes[i+1].set_title(f'Рекомендация {i+1}\nСходство: {cosine_similarity:.2f}')
            axes[i+1].axis('off')
        plt.show()

# ============================================================================
# 5. Основная функция
# ============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")
    max_samples = 10000  # Увеличьте при необходимости
    transform_1 = T.Compose([
        T.RandomResizedCrop(size=64),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])
    transform_2 = T.Compose([
        T.RandomResizedCrop(size=64),
        T.RandomVerticalFlip(),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    print("Загрузка датасета...")
    ds_stream = load_dataset("dalle-mini/YFCC100M_OpenAI_subset", split='train', streaming=True)
    dataset = YFCCDataset(ds_stream, transform_1=transform_1, transform_2=transform_2, max_samples=max_samples)

    total = len(dataset)
    indices = list(range(total))
    random.shuffle(indices)
    train_size = int(0.7 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size+val_size]
    test_indices = indices[train_size+val_size:]
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader_query = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    val_loader_gallery = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader_query = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader_gallery = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    model = MultimodalModel(embed_dim=128).to(device)
    criterion = NT_Xent(batch_size=batch_size, temperature=0.5)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    num_epochs = 5
    train_losses = []
    val_metrics_list = []

    print("Начало обучения...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            images_1 = batch['image_1'].to(device)
            images_2 = batch['image_2'].to(device)
            optimizer.zero_grad()
            z_i = model(images_1)
            z_j = model(images_2)
            loss = criterion(z_i, z_j)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)
        print(f"Эпоха [{epoch+1}/{num_epochs}] Потеря: {epoch_loss:.4f}")

        if (epoch + 1) % 1 == 0:
            print("Оценка на валидационном наборе...")
            val_metrics, val_ranks, _, _, _, _ = evaluate_model(model, val_loader_query, val_loader_gallery, device)
            val_metrics_list.append(val_metrics)
        scheduler.step()
    
    print("Оценка на тестовом наборе...")
    test_metrics, test_ranks, query_embeddings, gallery_embeddings, query_labels, gallery_labels = evaluate_model(
        model, test_loader_query, test_loader_gallery, device)

    # График потерь
    plt.figure()
    plt.plot(range(1, num_epochs+1), train_losses, marker='o')
    plt.title('Потеря при обучении')
    plt.xlabel('Эпоха')
    plt.ylabel('Потеря')
    plt.grid(True)
    plt.show()

    # Графики Recall@k, Precision@k, F1@k и Median Rank
    plot_metrics_over_epochs(val_metrics_list)

    # Визуализация рекомендаций
    visualize_recommendations(dataset, query_embeddings, gallery_embeddings, query_labels, gallery_labels, num_samples=5, k=5)
    
    torch.save(model.state_dict(), 'model.pth')
    print("Модель сохранена.")

if __name__ == "__main__":
    main()
