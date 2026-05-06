import os
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
RAW_DATA = os.path.join(DATA_ROOT, "raw")

SAMPLE_RATE = 16000
SEGMENT_SEC = 3

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "sadness",
    "neutral"
]

NUM_CLASSES = len(EMOTIONS)

BATCH_SIZE = 16
EPOCHS = 120
LR = 5e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"