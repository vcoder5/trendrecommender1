#Used Chat GPT to load data and create skeleton code for mactching, then modified it

# backend/app/ml/hashtag_model.py
#
# CLIP-based hashtag ranking over precomputed Inflact text embeddings.

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F

from app.ml.clip_model import get_image_embeddings  # your existing helper

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# This must match OUT_PATH from your build_inflact script
INDEX_PATH = Path(__file__).resolve().parents[1] / "data" / "inflact_clip.pt"


@lru_cache(maxsize=1)
def load_inflact_index() -> Tuple[List[str], torch.Tensor]:
    """
    Load the precomputed Inflact CLIP text index once and cache it.

    Expects a torch.save({...}) file with keys:
      - "hashtags": List[str]
      - "embeddings": Tensor [N, 512] (L2-normalized)
    """
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Inflact CLIP index not found at {INDEX_PATH}. "
            "Run your build_inflact script first."
        )

    data = torch.load(INDEX_PATH, map_location="cpu")
    hashtags: List[str] = data["hashtags"]
    text_embs: torch.Tensor = data["embeddings"]

    # move embeddings to the right device (CPU or GPU)
    text_embs = text_embs.to(DEVICE)
    return hashtags, text_embs


def rank_inflact_hashtags_for_image(
    image_bytes: bytes,
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """
    Given raw image bytes, compute a CLIP image embedding and rank Inflact hashtags
    by cosine similarity.

    Returns a list of (hashtag, score) sorted by score descending.
    """
    from PIL import Image
    import io

    # 1) Decode bytes into a PIL image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # 2) Get CLIP image embedding using your existing helper
    image_vec = get_image_embeddings(image)  # [512] or [1, 512]
    if image_vec.dim() == 2:
        image_vec = image_vec.squeeze(0)

    image_vec = image_vec.to(DEVICE)
    # L2-normalize so cosine similarity is a dot product
    image_vec = F.normalize(image_vec, p=2, dim=-1)  # [512]

    # 3) Load precomputed hashtag text embeddings
    hashtags, text_embs = load_inflact_index()  # text_embs: [N, 512]

    # 4) Cosine similarities (dot product because all vectors are normalized)
    sims = torch.matmul(text_embs, image_vec)  # [N]

    # 5) Top-K
    top_k = min(top_k, sims.shape[0])
    scores, indices = torch.topk(sims, k=top_k)

    ranked: List[Tuple[str, float]] = []
    for score, idx in zip(scores.tolist(), indices.tolist()):
        ranked.append((hashtags[idx], float(score)))

    return ranked
