#Used Chat GPT to create basic skeleton of code to quickly use Fast API and learn syntax for it, then modified it myself to add in the CLIP and hashtags

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
import time
from typing import List
from app.ml.clip_model import predict_hashtags_from_image_bytes
from app.ml.clip_model import load_hashtag_head
from app.ml.hashtag_model import rank_inflact_hashtags_for_image
from app.ml.caption_model import generate_caption_for_image_bytes

app = FastAPI()

# Allow browser frontend to call this backend during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # in prod, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# HASHTAG_LIST: List[str] = [
#     "#boy",
#     "#girl",
#     "#robot",
#     "#dog",
#     "#goingout",
#     "#fun",
#     "#room",
#     "#icecream",
#     "#nature",
# ]

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", include_in_schema=False)
async def root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    return FileResponse(index_path)


@app.post("/api/generate")
async def generate(image: UploadFile = File(...)):
    """
    - Accepts an uploaded image
    - Saves it in backend/data/raw/
    - Returns a caption and relevant hashtags (placeholder)
    """
    # Figure out repo root: .../trendrecommender/
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = repo_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    timestamp = int(time.time() * 1000)
    safe_name = Path(image.filename).name or "upload"
    filename = f"upload_{timestamp}_{safe_name}"
    file_path = raw_dir / filename

    contents = await image.read()
    file_path.write_bytes(contents)

    #CLIP stuff modified with GPT help to use Inflact index first then fallback to trained head
    try:
        ranked_hashtags = rank_inflact_hashtags_for_image(contents, top_k=10)
        top_hashtags = [hashtag for hashtag, _ in ranked_hashtags]

        #Fallback if no results
        if not top_hashtags:
            fallback_ranked = predict_hashtags_from_image_bytes(contents, top_k=10)
            top_hashtags = [hashtag for hashtag, _ in fallback_ranked]
            ranked_hashtags = fallback_ranked

    except Exception:
        fallback_ranked = predict_hashtags_from_image_bytes(contents, top_k=10)
        top_hashtags = [hashtag for hashtag, _ in fallback_ranked]
        ranked_hashtags = fallback_ranked

    caption = generate_caption_for_image_bytes(contents)

    return {
        "filename": file_path.name,
        "caption": caption,
        "hashtags": top_hashtags,
        "debug_scores": ranked_hashtags
    }

@app.get("/api/debug/vocab")
def debug_vocab():
    _, token_to_idx, _ = load_hashtag_head()
    tokens = list(token_to_idx.keys())
    return {
        "vocab_size": len(tokens),
        "sample_tokens": tokens[:20],
    }