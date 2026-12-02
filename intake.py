"""Multimodal intake: image (Nexus vision), audio (Nexus speech-to-text), pasted text."""
import io
import json
import os
import re

from PIL import Image, ImageStat

import config as C
import nexus
import prompts


class UserInputError(Exception):
    """Bad or unsupported input; shown to the user as-is."""


IMAGE_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
AUDIO_EXT = {".ogg", ".opus", ".mp3", ".m4a", ".wav", ".webm", ".mp4"}


def parse_json(text):
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model output")
    return json.loads(t[start:end + 1])


def read_image(path):
    ext = os.path.splitext(path)[1].lower()
    if ext not in IMAGE_EXT:
        raise UserInputError(f"Unsupported image type '{ext}'. Use PNG, JPG or WEBP.")
    data = open(path, "rb").read()
    if len(data) > C.LIMITS["max_image_mb"] * 1024 * 1024:
        raise UserInputError(f"Image is larger than {C.LIMITS['max_image_mb']} MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise UserInputError("The image file could not be opened (corrupt or not an image).") from e

    warnings = []
    if min(img.size) < 300:
        warnings.append("low_resolution_image")
    if ImageStat.Stat(img.convert("L")).mean[0] < 40:
        warnings.append("very_dark_image")

    raw = nexus.chat("vision", C.MODELS["vision"], prompts.get("vision"),
                     "Transcribe this forwarded image.", max_tokens=700,
                     image_bytes=data, image_mime=IMAGE_EXT[ext])
    try:
        j = parse_json(raw)
    except ValueError:
        j = {"readable": bool(raw.strip()), "text": raw.strip(), "visual_notes": ""}
    if not j.get("readable", True) or not j.get("text", "").strip():
        warnings.append("unreadable_image")
    return {"modality": "image", "text": j.get("text", "").strip(),
            "visual_notes": j.get("visual_notes", ""), "warnings": warnings}


def read_audio(path):
    ext = os.path.splitext(path)[1].lower()
    if ext not in AUDIO_EXT:
        raise UserInputError(f"Unsupported audio type '{ext}'. Use OGG/OPUS, MP3, M4A or WAV.")
    data = open(path, "rb").read()
    if len(data) > C.LIMITS["max_audio_mb"] * 1024 * 1024:
        raise UserInputError(f"Audio is larger than {C.LIMITS['max_audio_mb']} MB.")
    text = nexus.transcribe(data, os.path.basename(path)).strip()
    warnings = ["unclear_audio"] if len(text.split()) < 4 else []
    return {"modality": "audio", "text": text, "visual_notes": "", "warnings": warnings}


def read_text(text):
    text = (text or "").strip()
    warnings = []
    if len(text) > C.LIMITS["max_text_chars"]:
        text = text[: C.LIMITS["max_text_chars"]]
        warnings.append("text_truncated")
    return {"modality": "text", "text": text, "visual_notes": "", "warnings": warnings}
