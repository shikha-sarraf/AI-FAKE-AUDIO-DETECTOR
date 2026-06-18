import librosa
import numpy as np

audio, sr = librosa.load("test.wav", sr=16000)
print(f"Audio shape: {audio.shape}")
print(f"Sample rate: {sr}")
print(f"Duration: {len(audio)/sr:.2f} seconds")

mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
print(f"MFCC shape: {mfccs.shape}")
print("librosa is working!")
