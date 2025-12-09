from fastapi import FastAPI, Query
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pykakasi import kakasi
import torch
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(DEVICE)


# ----------------------------------------------------
# TRANSLATION FUNCTIONS
# ----------------------------------------------------

def translate_ja_to_en(text: str):
    tokenizer.src_lang = "jpn_Jpan"
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    tgt_lang_id = tokenizer.convert_tokens_to_ids("eng_Latn")

    outputs = model.generate(**inputs, forced_bos_token_id=tgt_lang_id)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def translate_en_to_ja(text: str):
    tokenizer.src_lang = "eng_Latn"
    inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
    tgt_lang_id = tokenizer.convert_tokens_to_ids("jpn_Jpan")

    outputs = model.generate(**inputs, forced_bos_token_id=tgt_lang_id)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ----------------------------------------------------
# ROMAJI CONVERSION
# ----------------------------------------------------

kks = kakasi()
kks.setMode("H", "a")   # Hiragana → Romaji
kks.setMode("K", "a")   # Katakana → Romaji
kks.setMode("J", "a")   # Kanji → Romaji
kks.setMode("r", "Hepburn")  # Hepburn
kks.setMode("s", True)
converter = kks.getConverter()


def to_romaji(jp_text: str):
    # Step 1: Convert to romaji using kakasi
    romaji = converter.do(jp_text)

    # Step 2: Fix grammar particles
    romaji = re.sub(r"\bha\b", "wa", romaji)   # は → wa (particle)
    romaji = re.sub(r"\bwo\b", "o", romaji)    # を → o
    romaji = re.sub(r"、", ", ", romaji)       # add space after comma
    romaji = re.sub(r"。", ". ", romaji)       # add space after period

    # Step 3: Clean spacing
    romaji = re.sub(r"\s+", " ", romaji).strip()

    # Step 4: Capitalize first letter of sentence
    if romaji:
        romaji = romaji[0].upper() + romaji[1:]

    return romaji


# Serve static files from 'static' folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Route for homepage
@app.get("/", response_class=HTMLResponse)
def root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


# ----------------------------------------------------
# API ROUTES
# ----------------------------------------------------

@app.get("/translate/ja-to-en")
def api_ja_to_en(text: str = Query(..., description="Japanese text to translate")):
    return {
        "input": text,
        "translation": translate_ja_to_en(text)
    }


@app.get("/translate/en-to-ja")
def api_en_to_ja(text: str = Query(..., description="English text to translate")):
    jp = translate_en_to_ja(text)
    return {
        "input": text,
        "translation": jp,
        "romaji": to_romaji(jp)
    }
