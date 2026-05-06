import librosa
import numpy as np
import random

def preprocess_audio(y, sr, duration, augment=False):

    y, _ = librosa.effects.trim(y, top_db=30)

    if augment:
        if random.random() < 0.5:
            noise = np.random.randn(len(y))
            y = y + 0.003 * noise

        if random.random() < 0.5:
            y = librosa.effects.pitch_shift(y, sr=sr, n_steps=random.choice([-1, 1]))

    y = librosa.util.normalize(y)

    length = sr * duration
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    else:
        start = (len(y) - length) // 2
        y = y[start:start + length]

    return y.astype(np.float32)