# MASTER OCR sidecar for the Suiren Rust engine.
#
# POST /ocr  (multipart field "image", PNG crop)  ->  {"text": str, "score": float}
# GET  /health
#
# Start:
#   source ~/Projects/mmocr1-env/bin/activate
#   MASTER_CFG=/path/mmocr-repo/configs/textrecog/master/master_resnet31_12e_st_mj_sa.py \
#   MASTER_CKPT=/path/weights/master_zoo.pth \
#   uvicorn server:app --host 127.0.0.1 --port 8899
#
# Engine env: MASTER_OCR_URL=http://127.0.0.1:8899/ocr
import os

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

CFG = os.environ.get(
    "MASTER_CFG",
    "/home/shemhazai/Projects/mmocr-repo/configs/textrecog/master/master_resnet31_12e_st_mj_sa.py",
)
CKPT = os.environ.get("MASTER_CKPT", "/home/shemhazai/Projects/mmocr-poc/weights/master_zoo.pth")
DEVICE = os.environ.get("MASTER_DEVICE", "cpu")

from mmocr.apis import TextRecInferencer  # noqa: E402

infer = TextRecInferencer(model=CFG, weights=CKPT, device=DEVICE)

# The base MASTER checkpoint drops inter-word spaces on comic lettering.
# Restore them with a greedy longest-match pass over a common-word list.
try:
    from wordfreq import top_n_list, zipf_frequency

    WORDS = set()
    for lang in ("en",):
        WORDS.update(top_n_list(lang, 40000, wordlist="large"))
    MAXW = max(len(w) for w in WORDS)

    def allowed(frag: str) -> bool:
        # dictionary words: rare 2-3 char fragments need high frequency
        # non-words: keep long runs intact (proper nouns / OCR quirks)
        if len(frag) >= 5:
            return True
        return len(frag) >= 4 or zipf_frequency(frag, "en", wordlist="large") >= 6.0
except Exception:  # wordfreq missing -> despace disabled
    WORDS = set()
    MAXW = 0

    def allowed(frag: str) -> bool:
        return len(frag) >= 5


def despace(text: str) -> str:
    if not WORDS or " " in text or len(text) < 9:
        return text
    # keep trailing punctuation out of the split
    tail = ""
    while text and not text[-1].isalnum():
        tail = text[-1] + tail
        text = text[:-1]
    low = text.lower()
    n = len(low)
    # optimal word segmentation: dict word cost = -zipf (prob), unknown
    # runs (len>=5) cost a fixed penalty + per-char, gate >30% unknown after.
    best = [None] * (n + 1)
    best[0] = (0.0, 0, None)
    for i in range(n):
        if best[i] is None:
            continue
        for j in range(min(n, i + MAXW), i + 1, -1):  # fragments >=2 chars
            frag = low[i:j]
            if frag in WORDS and allowed(frag):
                c = -zipf_frequency(frag, "en", wordlist="large")
                u = best[i][1]
            elif len(frag) >= 5:
                c = 2.5 + 0.5 * len(frag)
                u = best[i][1] + len(frag)
            else:
                continue
            cand = (best[i][0] + c, u, i)
            if best[j] is None or cand[0] < best[j][0]:
                best[j] = cand
    if best[n] is None or best[n][1] > 0:  # any unknown run: leave whole
        return text + tail
    words, i = [], n
    while i:
        start = best[i][2]
        words.append(text[start:i])
        i = start
    return " ".join(reversed(words)) + tail


app = FastAPI()


@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE}


@app.post("/ocr")
async def ocr(image: UploadFile = File(...)):
    data = await image.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    import cv2

    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"text": "", "score": 0.0}, status_code=422)
    # detector crops are often 20-40px tall; MASTER reads upscaled lines far
    # better (bench: same page, 3x LANCZOS => KANDOR/SUNSTONE clean)
    if img.shape[0] < 48:
        img = cv2.resize(img, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    out = infer(img)
    pred = out["predictions"][0]
    text = str(pred.get("text", "")).strip()
    score = float(pred.get("scores", 0.5))
    return {"text": despace(text), "score": score}
