# Used Chat GPT to generate API connection for Open AI API key

from __future__ import annotations

import logging
import os
from typing import List, Tuple, Optional

from openai import OpenAI

from app.ml.clip_model import predict_hashtags_from_image_bytes

logger = logging.getLogger(__name__)

# Feature flag to turn GPT captions on/off without code changes
ENABLE_GPT_CAPTIONS = os.getenv("ENABLE_GPT_CAPTIONS", "1") not in {"0", "false", "False"}

# Lazily created OpenAI client
_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    """
    Create (or return) a singleton OpenAI client.

    Relies on OPENAI_API_KEY being set in the environment.
    """
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; cannot generate GPT captions.")

        # The client will automatically read OPENAI_API_KEY from the environment.
        _client = OpenAI()
    return _client


SYSTEM_PROMPT = """
You are an assistant that writes short, GenZ-style, engaging social media captions for images.

You only receive semantic tags predicted by a computer vision model (e.g. "sunset", "mountains", "friends").
The tags may be noisy or incomplete.

Rules:
- Use only what is plausibly implied by the tags; do NOT invent specific people, places, brands, or objects.
- Do NOT include any hashtags.
- Write a single caption sentence, 8–25 words.
- Captions should not just be a description of the image. They should describe a feeling.
- Tone: friendly, natural, non-cringe that can be used on a platform like Instagram.
- If semantic tags are generic, keep the caption generic and classy while also still being unique.
- Emojis: optional, at most 2.
""".strip()


def extract_semantic_tags_from_image_bytes(
    image_bytes: bytes,
    top_k: int = 20,
    score_threshold: float = 0.1,
) -> List[str]:
    """
    Use the MLP head to get semantic tokens for this image, then normalize them
    into simple text tags suitable for GPT.

    This uses your existing predict_hashtags_from_image_bytes() helper.
    """
    ranked: List[Tuple[str, float]] = predict_hashtags_from_image_bytes(
        image_bytes, top_k=top_k
    )

    if not ranked:
        return []

    # Filter by score threshold
    filtered = [tok for tok, score in ranked if score >= score_threshold]
    if not filtered:
        filtered = [tok for tok, _ in ranked]

    # Normalize & deduplicate (e.g. "sunset_photography" -> "sunset photography")
    seen = set()
    tags: List[str] = []
    for tok in filtered:
        norm = tok.replace("_", " ").strip()
        if norm and norm not in seen:
            seen.add(norm)
            tags.append(norm)

    return tags


def _build_user_prompt(semantic_tags: List[str]) -> str:
    tags_str = ", ".join(semantic_tags) if semantic_tags else "(none)"
    return f"""
Here are semantic tags describing an image:

{tags_str}

Task:
- Using ONLY these tags, write ONE social-media caption.
- No hashtags, 8–25 words.
- Return just the caption text, nothing else.
""".strip()


def _simple_fallback_caption(semantic_tags: List[str]) -> str:
    """
    A non-GPT backup caption if GPT is disabled or fails.
    """
    if not semantic_tags:
        return "Here’s your photo!"

    top = semantic_tags[:3]
    if len(top) == 1:
        return f"Captured the vibe of {top[0]}."
    elif len(top) == 2:
        return f"Captured the vibe of {top[0]} and {top[1]}."
    else:
        return f"Captured the vibes of {top[0]}, {top[1]} and {top[2]}."


def generate_caption_for_image_bytes(image_bytes: bytes) -> str:
    """
    Main entrypoint for FastAPI:

    - Extract tags using your MLP head.
    - If GPT captioning is enabled and configured, call GPT.
    - On any failure, fall back to a simple caption.
    """
    tags = extract_semantic_tags_from_image_bytes(image_bytes)

    # If feature flag off, always use fallback
    if not ENABLE_GPT_CAPTIONS:
        return _simple_fallback_caption(tags)

    try:
        client = _get_client()
        user_prompt = _build_user_prompt(tags)

        resp = client.chat.completions.create(
            model=os.getenv("CAPTION_MODEL_NAME", "gpt-4.1-mini"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_tokens=80,
        )

        caption = (resp.choices[0].message.content or "").strip()
        if not caption:
            raise RuntimeError("Empty caption from GPT.")
        return caption

    except Exception as e:
        print("GPT caption failed:", e)
        # Log the error but never expose secrets
        logger.warning("GPT caption failed, falling back to simple caption: %s", e, exc_info=True)
        return _simple_fallback_caption(tags)
