import io
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@lru_cache(maxsize=1)
def get_clip():
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor= CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.eval()
    return clip_model, clip_processor

#Function written with debugging help from Chat GPT
def get_image_embeddings(image_pil: Image.Image) -> torch.Tensor:
    clip_model, clip_processor = get_clip()
    inputs = clip_processor(images=image_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        image_embeddings = clip_model.get_image_features(**inputs)
        image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
    return image_embeddings.squeeze(0)

def get_text_embeddings(prompt: str) -> torch.Tensor:
    clip_model, clip_processor = get_clip()
    inputs = clip_processor(text = [prompt], return_tensors = "pt", padding = True).to(device)
    with torch.no_grad():
        text_embeddings = clip_model.get_text_features(**inputs)
        text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
    return text_embeddings.squeeze(0)

def get_image_embeddings_from_bytes(image_bytes: bytes) -> List[float]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_vec = get_image_embeddings(image)
    return image_vec.cpu().tolist()

# def rank_hashtags_for_image(
#     image_bytes: bytes, 
#     hashtag_list: List[str],
#     top_k: int = 5,
#     ) -> List[Tuple[str, float]]:
#     image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#     image_vec = get_image_embeddings(image)

#     scores: List[Tuple[str, float]] = []
#     for hashtag in hashtag_list:
#         hashtag_with_no_hash = hashtag.lstrip("#")
#         prompt = f"A photo of {hashtag_with_no_hash}"
#         text_vec = get_text_embeddings(prompt)
#         similarity = torch.dot(image_vec, text_vec).item()
#         scores.append((hashtag, similarity))

#     sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
#     return sorted_scores[:top_k]

class HashtagMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

CHECKPOINT_PATH = Path(__file__).resolve().parent / "hashtag_head.pt"

@lru_cache(maxsize=1)
def load_hashtag_head():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    input_dim = checkpoint.get("input_dim", 512)
    hidden_dim = checkpoint.get("hidden_dim", 256)
    output_dim = checkpoint.get("output_dim", len(checkpoint["token_to_idx"]))

    model = HashtagMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim, dropout=0.2,).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    token_to_idx = checkpoint["token_to_idx"]
    idx_to_token = {idx: token for token, idx in token_to_idx.items()}

    return model, token_to_idx, idx_to_token

#Made with help from Chat GPT to use trained head and what Fast API will call
def predict_hashtags_from_image_bytes(
    image_bytes: bytes,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    # 1. Decode image and get CLIP embedding
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_vec = get_image_embeddings(image).to(device)  # [512]

    # 2. Load trained head
    model, token_to_idx, idx_to_token = load_hashtag_head()

    # 3. Forward pass through MLP
    with torch.no_grad():
        logits = model(image_vec.unsqueeze(0))  # [1, vocab_size]
        probs = torch.sigmoid(logits).squeeze(0)  # [vocab_size]

    # 4. Take top-k tokens
    top_k = min(top_k, probs.shape[0])
    scores, indices = torch.topk(probs, k=top_k)

    results: List[Tuple[str, float]] = []
    for score, idx in zip(scores, indices):
        token = idx_to_token[int(idx)]
        hashtag = f"#{token}"
        results.append((hashtag, float(score)))

    return results
