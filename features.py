import numpy as np
import librosa
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2Model

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
wav2vec.eval()

for name, p in wav2vec.named_parameters():
    if "encoder.layers.10" in name or "encoder.layers.11" in name:
        p.requires_grad = True
    else:
        p.requires_grad = False

def extract_features(y, sr):

    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40), axis=1)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr), axis=1)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    rms = np.mean(librosa.feature.rms(y=y))

    handcrafted = np.concatenate([mfcc, chroma, contrast, [zcr, rms]])

    with torch.no_grad():
        inputs = processor(y, sampling_rate=sr, return_tensors="pt")
        emb = wav2vec(**inputs).last_hidden_state.mean(dim=1).squeeze().numpy()

    return np.concatenate([handcrafted, emb]).astype(np.float32)