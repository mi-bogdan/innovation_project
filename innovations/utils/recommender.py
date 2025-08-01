from utils.models import MultimodalModel
import os
import threading
import numpy as np
import faiss
import torch
import clip
from PIL import Image
from torchvision import transforms as T
from django.conf import settings
from pathlib import Path
from django.core.cache import cache

# Ограничиваем число потоков
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

faiss.omp_set_num_threads(1)
torch.set_num_threads(1)

# Путь к обученной модели (предполагается, что она сохранена)
BASE_DIR = settings.BASE_DIR
MODEL_PATH = os.path.join(BASE_DIR, 'multimodal_model_infonce.pth')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_lock = threading.Lock()

# Импорт модели из приложения


def load_multimodal_model():
    with model_lock:
        model = MultimodalModel(device=device, embed_dim=512).to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    return model


multimodal_model = load_multimodal_model()

# Преобразования для изображения
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711))
])


def compute_embedding(image_path, text):
    with model_lock:
        image = Image.open(image_path).convert("RGB")
        image_input = transform(image).unsqueeze(0).to(device)
        text_input = clip.tokenize([text], truncate=True).to(device)
        with torch.no_grad():
            image_embeds, text_embeds = multimodal_model(
                image_input, text_input)
            fused_embedding = (image_embeds + text_embeds) / 2
            fused_embedding = fused_embedding / \
                fused_embedding.norm(dim=-1, keepdim=True)
            embedding = fused_embedding.cpu().numpy().flatten().tolist()
    return embedding


# Глобальные переменные для FAISS
faiss_index = None
faiss_ids = None


def build_faiss_index():
    from idea.models import Pin
    global faiss_index, faiss_ids
    pins = Pin.objects.exclude(embedding__isnull=True)
    if not pins.exists():
        faiss_index = None
        return
    embeddings = np.array([pin.embedding for pin in pins]).astype('float32')
    ids = np.array([pin.id for pin in pins])
    dimension = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)
    faiss_ids = ids


# Вызывается после сохранения новой идеи (см. post_save в модели)
build_faiss_index()


def get_recommendations_for_user(user=None, session=None, top_k=10):
    from idea.models import Pin
    global faiss_index, faiss_ids
    if faiss_index is None:
        return Pin.objects.none()

    if user and user.is_authenticated:
        cache_key = f"recommendations_user_{user.id}"
        rec_from_cache = cache.get(cache_key)
        if rec_from_cache:
            return rec_from_cache
        viewed_pins = user.viewed_pins.exclude(embedding__isnull=True)
        viewed_pins_ids = list(viewed_pins.values_list('id', flat=True))
    else:
        session_key = session.session_key
        if not session_key:
            session.save()
            session_key = session.session_key
        cache_key = f"recommendations_session_{session_key}"
        rec_from_cache = cache.get(cache_key)
        if rec_from_cache:
            return rec_from_cache
        viewed_pins_ids = session.get('viewed_pins', [])
        viewed_pins = Pin.objects.filter(
            id__in=viewed_pins_ids).exclude(embedding__isnull=True)

    if not viewed_pins.exists():
        recommendations = Pin.objects.all().order_by('-create_at')[:top_k]
        cache.set(cache_key, recommendations, 15 * 60)
        return recommendations

    embeddings = np.array(
        [pin.embedding for pin in viewed_pins]).astype('float32')
    faiss.normalize_L2(embeddings)
    user_embedding = np.mean(embeddings, axis=0).reshape(1, -1)
    distances, indices = faiss_index.search(user_embedding, k=top_k*2)
    indices = indices.flatten()
    recommended_ids = [int(faiss_ids[i]) for i in indices if int(
        faiss_ids[i]) not in viewed_pins_ids]
    recommendations = Pin.objects.filter(id__in=recommended_ids[:top_k])
    cache.set(cache_key, recommendations, 15 * 60)
    return recommendations
