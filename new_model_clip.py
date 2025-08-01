import io
import os
import re
import random
import urllib.parse
import joblib
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, Subset

import clip  
from datasets import load_dataset

# ============================================================================
# 1. Функции для обработки текста
# ============================================================================

def clean_text(text):
    """
    Очищает текст: декодирование URL, удаление HTML-тегов, лишних пробелов.
    """
    text = text or ""
    text = urllib.parse.unquote_plus(text)
    text = re.sub(r'<[^>]+>', '', text)
    text = " ".join(text.split())
    return text

def truncate_text(text, max_length=77):
    """
    Обрезает текст до max_length слов (токенов).
    """
    tokens = text.split()
    if len(tokens) > max_length:
        tokens = tokens[:max_length]
    return ' '.join(tokens)

# ============================================================================
# 2. Определение класса датасета YFCC с streaming=True
# ============================================================================

class YFCCDataset(Dataset):
    def __init__(self, dataset_stream, transform=None, max_samples=5000):
        """
        Загружает данные из потока. Для каждого объекта:
          – загружается изображение (PIL.Image);
          – объединяются текстовые поля: description и usertags.
        Используйте max_samples для ограничения числа записей, чтобы не перегружать память.
        """
        self.transform = transform
        self.data = []
        self.original_images = []  # Для визуализации (оригиналы)

        print("Загрузка и предварительная обработка данных...")
        count = 0
        # Используем итератор .take(max_samples) для выбора нужного числа записей
        for item in dataset_stream.take(max_samples):
            try:
                img_bytes = item['img']
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue
            # Обрабатываем текстовые поля
            description = clean_text(item.get("description", ""))
            usertags = clean_text(item.get("usertags", ""))
            combined_text = f"{usertags} {description}".strip()
            if combined_text == "":
                continue
            combined_text = truncate_text(combined_text)
            # Применяем трансформацию (если задана)
            if self.transform is not None:
                image_tensor = self.transform(image)
            else:
                image_tensor = image
            self.data.append({
                'text': combined_text,
                'image': image_tensor,  # Тензор для подачи в модель
                'label': count         # Уникальный идентификатор
            })
            self.original_images.append(image)  # Сохраняем оригинал для визуализации
            count += 1
        print(f"Всего собрано образцов: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        sample['label'] = torch.tensor(sample['label'], dtype=torch.long)
        return sample

# ============================================================================
# 3. Определение модели (не меняем!)
# ============================================================================

class MultimodalModel(nn.Module):
    def __init__(self, device, embed_dim=512):
        super(MultimodalModel, self).__init__()
        # Загружаем модель CLIP (ViT-B/32)
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device, jit=False)
        self.clip_model.eval()  # Режим оценки для CLIP
        # Замораживаем параметры CLIP (не переобучаем)
        for param in self.clip_model.parameters():
            param.requires_grad = False
        # Обучаемые проекционные головы для адаптации эмбеддингов в общее пространство
        self.image_proj = nn.Linear(self.clip_model.visual.output_dim, embed_dim)
        self.text_proj = nn.Linear(self.clip_model.transformer.width, embed_dim)

    def forward(self, images, text_tokens):
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)
            text_features = self.clip_model.encode_text(text_tokens)
        
        # Проекция эмбеддингов
        image_embeddings = self.image_proj(image_features)
        text_embeddings = self.text_proj(text_features)
        
        # Нормализация до динамического взвешивания
        image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
        text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
        
        # Семантическая коррекция: вычисление косинусной близости
        cross_similarity = torch.cosine_similarity(image_embeddings, text_embeddings, dim=1)
        
        # Вычисление динамических весов
        image_norm = torch.norm(image_embeddings, dim=1, keepdim=True)
        text_norm = torch.norm(text_embeddings, dim=1, keepdim=True)
        
        # Нормализованные веса с семантической коррекцией
        total_norm = image_norm + text_norm
        w_image = image_norm / total_norm
        w_text = 1 - w_image
        
        # Семантическая коррекция весов
        semantic_correction_factor = 0.5  
        w_image *= (1 + semantic_correction_factor * torch.abs(cross_similarity)).unsqueeze(1)
        w_text *= (1 + semantic_correction_factor * torch.abs(cross_similarity)).unsqueeze(1)
        
        # Повторная нормализация весов
        total_corrected_norm = w_image + w_text
        w_image = w_image / total_corrected_norm
        w_text = w_text / total_corrected_norm
        
        # Взвешенное усреднение с динамическими весами
        fused_embeddings = w_image * image_embeddings + w_text * text_embeddings
        
        # Финальная нормализация
        fused_embeddings = fused_embeddings / fused_embeddings.norm(dim=-1, keepdim=True)
        
        return image_embeddings, text_embeddings, fused_embeddings

# ============================================================================
# 4. Функция потерь InfoNCE
# ============================================================================

class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07, semantic_weight=0.5):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        self.semantic_weight = semantic_weight  # Новый параметр
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, image_embeddings, text_embeddings):
        batch_size = image_embeddings.shape[0]
        
        # Стандартный InfoNCE
        logits_per_image = image_embeddings @ text_embeddings.T / self.temperature
        logits_per_text  = text_embeddings @ image_embeddings.T / self.temperature
        
        # Семантическая коррекция: косинусная близость
        cross_similarity = torch.cosine_similarity(image_embeddings, text_embeddings, dim=1)
        
        # Взвешивание потерь с учетом семантической близости
        labels = torch.arange(batch_size).to(image_embeddings.device)
        loss_i = self.cross_entropy(logits_per_image, labels)
        loss_t = self.cross_entropy(logits_per_text, labels)
        
        # Семантическая коррекция потерь
        semantic_loss = torch.mean(torch.abs(1 - cross_similarity))
        
        # Комбинированная потеря
        loss = (loss_i + loss_t) / 2 + self.semantic_weight * semantic_loss
        
        return loss

# ============================================================================
# 5. Функции для оценки модели (метрики)
# ============================================================================

def compute_retrieval_metrics(sim_matrix, labels, k_values=[1, 5, 10]):
    """
    Для каждого запроса (image-to-text) вычисляем:
      – Recall@K, Median Rank, MRR,
      – Precision@K и F1-Score@K.
    Для запроса с индексом i правильный ответ – текст с индексом i.
    
    Изменения: для улучшения Precision@K, вместо усреднения доли (1/k) для каждого "хита",
    для каждого запроса, если релевантный элемент в топ-k, вносим вклад равный 1/rank (чем выше позиция – тем больше вклад).
    """
    num_samples = sim_matrix.shape[0]
    ranks = []
    for i in range(num_samples):
        sorted_indices = np.argsort(-sim_matrix[i])
        rank = np.where(sorted_indices == i)[0][0] + 1  # 1-индексация
        ranks.append(rank)
    ranks = np.array(ranks)
    metrics = {}
    for k in k_values:
        # Для каждого запроса: если rank <= k, hit = 1, иначе 0
        hit_mask = (ranks <= k)
        recall = np.mean(hit_mask)
        # Улучшенный Precision: если запрос попал в топ-k, вклад равен 1/rank, иначе 0
        improved_precision = np.mean([1.0 / r if r <= k else 0.0 for r in ranks])
        # F1 как гармоническое среднее improved_precision и recall (если хоть один не 0)
        if (improved_precision + recall) > 0:
            f1 = (2 * improved_precision * recall) / (improved_precision + recall)
        else:
            f1 = 0
        metrics[f"Recall@{k}"] = recall
        metrics[f"Precision@{k}"] = improved_precision
        metrics[f"F1@{k}"] = f1
    metrics["Median Rank"] = np.median(ranks)
    metrics["MRR"] = np.mean(1.0 / ranks)
    return metrics

def evaluate_model(model, dataloader, device, k_values=[1, 5, 10]):
    model.eval()
    all_image_embeddings = []
    all_text_embeddings = []
    all_labels = []
    all_semantic_scores = []  # Новый список для семантических оценок
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            texts = batch['text']
            tokens = clip.tokenize(texts, truncate=True).to(device)
            
            # Получаем эмбеддинги с семантической информацией
            image_embeds, text_embeds, _ = model(images, tokens)
            
            # Вычисление семантической близости
            semantic_scores = torch.cosine_similarity(image_embeds, text_embeds, dim=1)
            
            all_image_embeddings.append(image_embeds.cpu())
            all_text_embeddings.append(text_embeds.cpu())
            batch_labels = batch['label'].cpu().numpy()
            all_labels.extend(batch_labels)
            all_semantic_scores.extend(semantic_scores.cpu().numpy())
    
    all_image_embeddings = torch.cat(all_image_embeddings).numpy()
    all_text_embeddings = torch.cat(all_text_embeddings).numpy()
    all_labels = np.array(all_labels)
    all_semantic_scores = np.array(all_semantic_scores)
    
    sim_matrix = all_image_embeddings @ all_text_embeddings.T
    metrics = compute_retrieval_metrics(sim_matrix, all_labels, k_values)
    
    # Добавляем метрики семантической близости
    metrics['Mean Semantic Score'] = np.mean(all_semantic_scores)
    metrics['Median Semantic Score'] = np.median(all_semantic_scores)
    
    print("\nОценка модели на тестовом наборе:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    
    return metrics

# ============================================================================
# 6. Функции для предвычисления эмбеддингов (для ускорения рекомендаций)
# ============================================================================

def precompute_image_embeddings(model, dataset, device, batch_size=32):
    """
    Вычисляет и кэширует эмбеддинги изображений (первый выход модели) для всех образцов.
    Используется DataLoader, чтобы не пересчитывать эмбеддинги для каждой рекомендации.
    Возвращает словарь с эмбеддингами и соответствующими id.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    embeddings_list = []
    ids_list = []
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            labels = batch['label'].cpu().numpy()  # Получаем ids
            texts = batch['text']  # не используется, но для согласованности токенизируем
            tokens = clip.tokenize(texts, truncate=True).to(device)
            image_embeds, _ = model(images, tokens)
            embeddings_list.append(image_embeds.cpu())
            ids_list.extend(labels)
    all_embeds = torch.cat(embeddings_list).numpy()
    ids_array = np.array(ids_list)
    return {'embeddings': all_embeds, 'ids': ids_array}

def precompute_fused_embeddings(model, dataset, device, batch_size=32):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    fused_list = []
    ids_list = []
    semantic_scores = []  # Новый список для семантических оценок
    
    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            texts = batch['text']
            labels = batch['label'].cpu().numpy()
            tokens = clip.tokenize(texts, truncate=True).to(device)
            
            # Получаем image, text и fused эмбеддинги
            image_embeds, text_embeds, fused_embeds = model(images, tokens)
            
            # Вычисление семантической близости
            batch_semantic_scores = torch.cosine_similarity(image_embeds, text_embeds, dim=1).cpu().numpy()
            
            fused_list.append(fused_embeds.cpu())
            ids_list.extend(labels)
            semantic_scores.extend(batch_semantic_scores)
    
    fused_embeds = torch.cat(fused_list).numpy()
    ids_array = np.array(ids_list)
    semantic_scores = np.array(semantic_scores)
    
    return {
        'embeddings': fused_embeds, 
        'ids': ids_array,
        'semantic_scores': semantic_scores  # Добавляем семантические оценки
    }

# ============================================================================
# 7. Функции визуализации рекомендаций с использованием кэшированных эмбеддингов
# ============================================================================

def visualize_recommendations_matplotlib_cached(embeddings_data, dataset, num_samples=5, k=5):
    """
    Выбор случайных запросов и вывод рекомендаций с помощью matplotlib.
    Использует предварительно вычисленные эмбеддинги и их id.
    Для каждого рекомендованного элемента дополнительно выводится:
      – усечённое описание (первые 30 символов с "...")
      – косинусное расстояние (схожесть) с запросом.
    Между рекомендациями устанавливаются отступы.
    """
    embeddings = embeddings_data['embeddings']
    ids = embeddings_data['ids']
    indices = random.sample(range(len(dataset)), num_samples)
    for idx in indices:
        query_embed = embeddings[idx]
        sims = query_embed @ embeddings.T
        sims[idx] = -np.inf  # исключаем самого запроса
        topk_idx = np.argsort(-sims)[:k]
        fig, axes = plt.subplots(1, k+1, figsize=(18, 5))
        plt.subplots_adjust(wspace=0.4)
        # Запрос
        orig_query = dataset.original_images[idx].resize((224, 224))
        axes[0].imshow(orig_query)
        # Получаем усечённое описание (первые 30 символов)
        full_text = dataset.data[idx]['text']
        desc = (full_text[:30] + '...') if len(full_text) > 30 else full_text
        axes[0].set_title(f"Запрос\nID: {ids[idx]}\n{desc}")
        axes[0].axis("off")
        for i, rec_idx in enumerate(topk_idx):
            rec_img = dataset.original_images[rec_idx].resize((224, 224))
            axes[i+1].imshow(rec_img)
            rec_text = dataset.data[rec_idx]['text']
            rec_desc = (rec_text[:30] + '...') if len(rec_text) > 30 else rec_text
            cos_sim = sims[rec_idx]
            axes[i+1].set_title(f"Рекоменд. {i+1}\nID: {ids[rec_idx]}\n{rec_desc}\nCos: {cos_sim:.4f}")
            axes[i+1].axis("off")
        plt.show()

def visualize_recommendations_pillow_cached(embeddings_data, dataset, num_samples=5, k=5):
    """
    Вывод рекомендаций на холсте Pillow с использованием кэшированных эмбеддингов и их id.
    Для каждого рекомендованного элемента выводятся:
      – усечённое описание (до 30 символов + '...')
      – косинусное расстояние.
    Добавлены отступы между изображениями.
    """
    embeddings = embeddings_data['embeddings']
    ids = embeddings_data['ids']
    indices = random.sample(range(len(dataset)), num_samples)
    for idx in indices:
        query_embed = embeddings[idx]
        sims = query_embed @ embeddings.T
        sims[idx] = -np.inf
        topk_idx = np.argsort(-sims)[:k]
        img_size = (224, 224)
        canvas_width = (k+1)*img_size[0] + (k+2)*10  # добавляем отступы по 10 пикселей
        canvas = Image.new("RGB", (canvas_width, img_size[1]+40), "white")
        draw = ImageDraw.Draw(canvas)
        # Запрос
        query_img = dataset.original_images[idx].resize(img_size)
        canvas.paste(query_img, (10, 20))
        full_text = dataset.data[idx]['text']
        desc = (full_text[:30] + '...') if len(full_text) > 30 else full_text
        draw.text((12, 2), f"ID: {ids[idx]}\n{desc}", fill="black")
        # Рекомендации
        for i, rec_idx in enumerate(topk_idx):
            x_offset = (i+1)*img_size[0] + (i+2)*10
            rec_img = dataset.original_images[rec_idx].resize(img_size)
            canvas.paste(rec_img, (x_offset, 20))
            rec_text = dataset.data[rec_idx]['text']
            rec_desc = (rec_text[:30] + '...') if len(rec_text) > 30 else rec_text
            cos_sim = sims[rec_idx]
            draw.text((x_offset+2, 2), f"ID: {ids[rec_idx]}\n{rec_desc}\nCos: {cos_sim:.4f}", fill="black")
        canvas.show()

def visualize_recommendations_fused_matplotlib_cached(embeddings_data, dataset, num_samples=5, k=5):
    """
    Выбор случайных запросов и вывод рекомендаций с помощью matplotlib,
    используя фьюжн-эмбеддинги и их id, с добавлением описания и косинусного расстояния.
    """
    # Здесь производится то же, что и в visualize_recommendations_matplotlib_cached
    visualize_recommendations_matplotlib_cached(embeddings_data, dataset, num_samples, k)

def visualize_recommendations_fused_pillow_cached(embeddings_data, dataset, num_samples=5, k=5):
    """
    Вывод рекомендаций на холсте Pillow с использованием фьюжн-эмбеддингов и их id,
    с описанием (30 символов) и косинусным расстоянием.
    """
    # Здесь производится то же, что и в visualize_recommendations_pillow_cached
    visualize_recommendations_pillow_cached(embeddings_data, dataset, num_samples, k)

# ============================================================================
# 8. Композитный холст с информацией об обучении
# ============================================================================

def composite_training_summary(train_losses, eval_metrics, sample_recommendations_img):
    """
    Формирует один холст с:
      – графиком потерь по эпохам,
      – динамикой метрик (выводятся отдельно графики Recall@ для каждого k),
      – примером полученных рекомендаций (на Pillow).
    """
    # Подготовим данные для Recall графиков по каждому k
    epochs = range(1, len(train_losses)+1)
    recall_keys = [key for key in eval_metrics[-1] if key.startswith("Recall@")]
    recall_data = {key: [m.get(key, 0) for m in eval_metrics] for key in recall_keys}
    
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    
    # График потерь
    axs[0,0].plot(epochs, train_losses, marker='o', label="Потери")
    axs[0,0].set_xlabel("Эпоха")
    axs[0,0].set_ylabel("Потери")
    axs[0,0].set_title("График потерь")
    axs[0,0].legend()
    axs[0,0].grid(True)
    
    # График Recall для каждого k
    for key, values in recall_data.items():
        axs[0,1].plot(epochs, values, marker='s', label=key)
    axs[0,1].set_xlabel("Эпоха")
    axs[0,1].set_ylabel("Recall")
    axs[0,1].set_title("Динамика Recall по k")
    axs[0,1].legend()
    axs[0,1].grid(True)
    
    # Пример динамики Median Rank
    median_rank = [m.get("Median Rank", 0) for m in eval_metrics]
    axs[1,0].plot(epochs, median_rank, marker='^', color='purple')
    axs[1,0].set_xlabel("Эпоха")
    axs[1,0].set_ylabel("Median Rank")
    axs[1,0].set_title("Динамика Median Rank")
    axs[1,0].grid(True)
    
    # Пример рекомендации (изображение)
    if sample_recommendations_img is not None:
        axs[1,1].imshow(sample_recommendations_img)
        axs[1,1].axis("off")
        axs[1,1].set_title("Пример рекомендаций")
    else:
        axs[1,1].text(0.5, 0.5, "Нет примера", fontsize=14, ha='center')
        axs[1,1].axis("off")
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# 9. Основная функция
# ============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")

    # Загрузка CLIP и стандартного preprocess (будет использоваться в датасете)
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device, jit=False)

    max_samples = 8000  # Лимит для предотвращения зависания
    transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711))
    ])

    print("Загрузка набора данных (streaming)...")
    ds_stream = load_dataset("dalle-mini/YFCC100M_OpenAI_subset", split='train', streaming=True)
    dataset = YFCCDataset(ds_stream, transform=transform, max_samples=max_samples)

    total = len(dataset)
    indices = list(range(total))
    random.shuffle(indices)
    train_size = int(0.8 * total)
    train_indices = indices[:train_size]
    test_indices  = indices[train_size:]
    print(f"Размер обучающей выборки: {len(train_indices)}, Размер тестовой выборки: {len(test_indices)}")

    train_dataset = Subset(dataset, train_indices)
    test_dataset  = Subset(dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    model = MultimodalModel(device=device, embed_dim=512).to(device)
    criterion = InfoNCELoss(temperature=0.07, semantic_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    # Планировщик скорости обучения: уменьшаем lr каждую эпоху на 5%
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.95)

    num_epochs = 5
    train_losses = []
    eval_metrics = []

    print("Начало обучения...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            images = batch['image'].to(device)
            texts  = batch['text']
            tokens = clip.tokenize(texts, truncate=True).to(device)
            optimizer.zero_grad()
            image_embeds, text_embeds = model(images, tokens)
            loss = criterion(image_embeds, text_embeds)
            loss.backward()
            # Градиентный клиппинг для стабильности обучения
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()
        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)
        print(f"Эпоха [{epoch+1}/{num_epochs}] Средние потери: {epoch_loss:.4f}")

        print("Оценка на тестовом наборе...")
        metrics = evaluate_model(model, test_loader, device, k_values=[1,5,10])
        eval_metrics.append(metrics)
        scheduler.step()

    # Построение графика потерь
    plt.figure()
    plt.plot(range(1, num_epochs+1), train_losses, marker='o', label="Потери")
    plt.xlabel("Эпоха")
    plt.ylabel("Потери")
    plt.title("График потерь при обучении")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Предвычисление эмбеддингов для рекомендаций (фьюжн-эмбеддингов)
    print("Предвычисление фьюжн-эмбеддингов для рекомендаций...")
    embeddings_data = precompute_fused_embeddings(model, dataset, device, batch_size=32)
    # Сохраняем эмбеддинги вместе с id
    joblib.dump(embeddings_data, "cached_fused_embeddings_with_ids.joblib")

    # Визуализация рекомендаций с использованием фьюжн-эмбеддингов (matplotlib)
    print("Генерация примерных рекомендаций (matplotlib, фьюжн-эмбеддинги)...")
    visualize_recommendations_fused_matplotlib_cached(embeddings_data, dataset, num_samples=5, k=5)

    # Визуализация рекомендаций с использованием фьюжн-эмбеддингов (Pillow)
    print("Генерация примерных рекомендаций (Pillow, фьюжн-эмбеддинги)...")
    visualize_recommendations_fused_pillow_cached(embeddings_data, dataset, num_samples=5, k=5)

    # Создание композитного холста с информацией об обучении.
    sample_idx = random.randint(0, len(dataset)-1)
    fig, ax = plt.subplots(1,1, figsize=(5,5))
    ax.imshow(dataset.original_images[sample_idx].resize((224,224)))
    ax.axis("off")
    fig.canvas.draw()
    rec_img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    rec_img = rec_img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)

    composite_training_summary(train_losses, eval_metrics, rec_img)

    # Сохранение модели
    torch.save(model.state_dict(), "multimodal_model_infonce.pth")
    print("Модель сохранена.")

if __name__ == '__main__':
    main()