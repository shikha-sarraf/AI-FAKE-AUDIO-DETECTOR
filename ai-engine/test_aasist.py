import torch
import soundfile as sf
import numpy as np
import sys
sys.path.insert(0, 'aasist')
from models.AASIST import Model
import json

with open('aasist/config/AASIST-L.conf', 'r') as f:
    config = json.load(f)

model_config = config['model_config']

device = 'cpu'
model = Model(model_config).to(device)
checkpoint = torch.load('aasist/models/weights/AASIST-L.pth', map_location=device)
model.load_state_dict(checkpoint)
model.eval()
print("AASIST model loaded!")

audio, sr = sf.read('test.wav')
print(f"Audio shape: {audio.shape}, sr: {sr}")

if len(audio.shape) > 1:
    audio = audio.mean(axis=1)

audio = torch.FloatTensor(audio).unsqueeze(0)

if audio.shape[1] < 64600:
    audio = torch.nn.functional.pad(audio, (0, 64600 - audio.shape[1]))
else:
    audio = audio[:, :64600]

print(f"Audio shape going into model: {audio.shape}")

with torch.no_grad():
    _, output = model(audio.to(device))
    score = output[0][1].item()

print(f"Spoof score: {score:.4f}")
if score < 0:
    print("verdict: REAL voice")
else:
    print("verdict: FAKE/SPOOFED voice")
