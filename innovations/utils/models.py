import torch.nn as nn
import torch
import clip

class MultimodalModel(nn.Module):
    def __init__(self, device, embed_dim=512):
        super(MultimodalModel, self).__init__()
        # Загружаем модель CLIP
        self.clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
        self.clip_model.eval()
        # Замораживаем параметры CLIP
        for param in self.clip_model.parameters():
            param.requires_grad = False
        # Обучаемые проекционные головы
        self.image_proj = nn.Linear(self.clip_model.visual.output_dim, embed_dim)
        self.text_proj = nn.Linear(self.clip_model.transformer.width, embed_dim)

    def forward(self, images, text_tokens):
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)
            text_features = self.clip_model.encode_text(text_tokens)
        image_embeddings = self.image_proj(image_features)
        text_embeddings = self.text_proj(text_features)
        # Нормализация эмбеддингов
        image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
        text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
        return image_embeddings, text_embeddings