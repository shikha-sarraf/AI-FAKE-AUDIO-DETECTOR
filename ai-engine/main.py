from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import soundfile as sf
import numpy as np
import librosa
import math
import tempfile
import os
from pathlib import Path
from datetime import datetime

from spoof_model import SpoofDetector

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

SAMPLE_RATE = 16000
LOG_FILE = "detections.log"
CKPT = Path(__file__).resolve().parent / "models" / "spoofnet_itw_finetuned.pt"

# Score > THRESHOLD means fake. Demo setting, adjust with: SPOOF_THRESHOLD=1.0 uvicorn ...
THRESHOLD = float(os.environ.get("SPOOF_THRESHOLD", "1.0"))

detector = SpoofDetector(CKPT)
print(f"Loaded {detector.name}, threshold {THRESHOLD}")


def save_log(filename, score, verdict):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{timestamp}] file={filename} score={score:.4f} verdict={verdict}\n"
    with open(LOG_FILE, "a") as f:
        f.write(entry)
    print(entry.strip())


@app.get("/hello")
def hello():
    return {"message": "ok", "model": detector.name, "threshold": THRESHOLD}


@app.get("/logs")
def get_logs():
    if not os.path.exists(LOG_FILE):
        return {"logs": []}
    with open(LOG_FILE, "r") as f:
        lines = f.readlines()
    return {"total": len(lines), "logs": [l.strip() for l in lines]}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        audio, sr = sf.read(tmp_path, dtype="float32")
    finally:
        os.unlink(tmp_path)

    if audio.ndim > 1:                      # stereo -> mono
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:                   # the 16 kHz fix
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    score, n_seg = detector.score(audio)
    verdict = "fake" if score > THRESHOLD else "real"

    # Rough confidence from distance to the threshold (not a calibrated probability)
    p_fake = 1.0 / (1.0 + math.exp(-(score - THRESHOLD)))
    confidence = p_fake if verdict == "fake" else 1.0 - p_fake

    save_log(file.filename, score, verdict)
    return {
        "verdict": verdict,
        "confidence": f"{confidence*100:.1f}%",
        "message": "REAL voice detected" if verdict == "real" else "FAKE/SPOOFED voice detected",
        "model": detector.name,
        "score": round(score, 3),
        "segments": n_seg,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }