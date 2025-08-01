class AdaptiveNormalization(nn.Module):
    def __init__(self, embed_dim=128, epsilon=1e-8):
        super().__init__()
        # Обучаемые параметры
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
        self.epsilon = epsilon

    def forward(self, embeddings):
        # Статистические характеристики
        mean = torch.mean(embeddings, dim=-1, keepdim=True)
        std = torch.std(embeddings, dim=-1, keepdim=True)

        # Нормализация с центрированием
        normalized = (embeddings - mean) / (std + self.epsilon)

        # Адаптивное масштабирование
        scaled = normalized * self.scale + self.shift

        # L2 нормализация
        l2_norm = torch.norm(scaled, dim=-1, keepdim=True)
        return scaled / (l2_norm + self.epsilon)