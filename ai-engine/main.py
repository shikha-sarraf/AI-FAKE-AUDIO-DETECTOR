from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import soundfile as sf
import numpy as np
import librosa
import json
import tempfile
import os
from datetime import datetime
from model import AudioDetector

app = FastAPI()

# Allow browser pages to call /logs directly (tighten origin list in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Settings — must match exactly what we used in training
N_MFCC = 40
MAX_LEN = 300
SAMPLE_RATE = 16000
LOG_FILE = "detections.log"

# Load YOUR model instead of AASIST
device = torch.device('cpu')
model = AudioDetector().to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model.eval()
print("Your custom model loaded!")

def extract_mfcc(audio, sr):
    # Convert stereo to mono if needed
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    # Extract MFCC fingerprint
    mfcc = librosa.feature.mfcc(y=audio.astype(float), sr=sr, n_mfcc=N_MFCC)
    # Pad or trim to fixed size
    if mfcc.shape[1] < MAX_LEN:
        pad = MAX_LEN - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode='constant')
    else:
        mfcc = mfcc[:, :MAX_LEN]
    return mfcc

def save_log(filename, score, verdict):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] file={filename} score={score:.4f} verdict={verdict}\n"
    with open(LOG_FILE, "a") as f:
        f.write(log_entry)
    print(log_entry.strip())

@app.get("/hello")
def hello():
    return {"message": "ok", "model": "Custom CNN+Attention (91% accuracy)"}

@app.get("/logs")
def get_logs():
    if not os.path.exists(LOG_FILE):
        return {"logs": []}
    with open(LOG_FILE, "r") as f:
        lines = f.readlines()
    return {"total": len(lines), "logs": [l.strip() for l in lines]}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    # Load and preprocess audio
    audio, sr = sf.read(tmp_path)
    os.unlink(tmp_path)

    # Extract MFCC features
    mfcc = extract_mfcc(audio, sr)

    # Convert to tensor: (40,300) → (1,1,40,300)
    x = torch.FloatTensor(mfcc).unsqueeze(0).unsqueeze(0).to(device)

    # Run your model
    with torch.no_grad():
        output = model(x)
        predicted = output.argmax(1).item()
        confidence = torch.softmax(output, dim=1)[0][predicted].item()

    verdict = "real" if predicted == 0 else "fake"
    save_log(file.filename, confidence, verdict)

    return {
        "verdict": verdict,
        "confidence": f"{confidence*100:.1f}%",
        "message": "REAL voice detected" if verdict == "real" else "FAKE/SPOOFED voice detected",
        "model": "Custom CNN+Attention",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }