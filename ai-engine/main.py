from fastapi import FastAPI, UploadFile, File
import torch
import soundfile as sf
import numpy as np
import sys
import json
import tempfile
import os
from datetime import datetime

sys.path.insert(0, 'aasist')
from models.AASIST import Model

app = FastAPI()

# Load model once at startup
with open('aasist/config/AASIST-L.conf', 'r') as f:
    config = json.load(f)

device = 'cpu'
model = Model(config['model_config']).to(device)
checkpoint = torch.load('aasist/models/weights/AASIST-L.pth', map_location=device)
model.load_state_dict(checkpoint)
model.eval()
print("AASIST model ready!")

LOG_FILE = "detections.log"

def save_log(filename, score, verdict):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] file={filename} score={score:.4f} verdict={verdict}\n"
    with open(LOG_FILE, "a") as f:
        f.write(log_entry)
    print(log_entry.strip())

@app.get("/hello")
def hello():
    return {"message": "ok"}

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
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    audio, sr = sf.read(tmp_path)
    os.unlink(tmp_path)

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    audio = torch.FloatTensor(audio).unsqueeze(0)

    if audio.shape[1] < 64600:
        audio = torch.nn.functional.pad(audio, (0, 64600 - audio.shape[1]))
    else:
        audio = audio[:, :64600]

    with torch.no_grad():
        _, output = model(audio.to(device))
        score = output[0][1].item()

    verdict = "real" if score < 0 else "fake"
    save_log(file.filename, score, verdict)

    return {
        "score": round(score, 4),
        "verdict": verdict,
        "message": "REAL voice detected" if verdict == "real" else "FAKE/SPOOFED voice detected",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }