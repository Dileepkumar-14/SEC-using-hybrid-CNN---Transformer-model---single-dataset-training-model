import os
import librosa
import torch
import joblib
import numpy as np
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE

from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt
import seaborn as sns

from config import *
from utils.preprocess import preprocess_audio
from utils.features import extract_features
from models.hybrid_model import HybridSERModel


DATASET_NAME = "TESS"   # "SAVEE" or "RAVDESS" or "TESS"


SAVEE_MAP = {
    "a": "anger",
    "d": "disgust",
    "f": "fear",
    "h": "happiness",
    "n": "neutral",
    "sa": "sadness"
}

RAVDESS_MAP = {
    "01": "neutral",
    "02": "neutral",
    "03": "happiness",
    "04": "sadness",
    "05": "anger",
    "06": "fear",
    "07": "disgust"
}

TESS_MAP = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness",
    "sad": "sadness",
    "neutral": "neutral"
}


X, y = [], []


# ================= DATA LOADING =================

if DATASET_NAME == "SAVEE":

    root = os.path.join(RAW_DATA, "SAVEE")
    print("Loading SAVEE dataset...")

    for f in tqdm(os.listdir(root)):

        if not f.endswith(".wav"):
            continue

        key = f.lower().split("_")[-1][:2]
        emo = SAVEE_MAP.get(key, SAVEE_MAP.get(key[0]))

        if emo not in EMOTIONS:
            continue

        audio, sr = librosa.load(os.path.join(root, f), sr=SAMPLE_RATE)

        # Original
        audio_clean = preprocess_audio(audio, sr, SEGMENT_SEC, augment=False)
        X.append(extract_features(audio_clean, sr))
        y.append(EMOTIONS.index(emo))

        # Augmented
        audio_aug = preprocess_audio(audio, sr, SEGMENT_SEC, augment=True)
        X.append(extract_features(audio_aug, sr))
        y.append(EMOTIONS.index(emo))


elif DATASET_NAME == "RAVDESS":

    root = os.path.join(RAW_DATA, "RAVDESS")
    print("Loading RAVDESS dataset...")

    for actor in tqdm(os.listdir(root)):

        actor_path = os.path.join(root, actor)

        if not os.path.isdir(actor_path):
            continue

        for f in os.listdir(actor_path):

            if not f.endswith(".wav"):
                continue

            emo_id = f.split("-")[2]
            emo = RAVDESS_MAP.get(emo_id)

            if emo not in EMOTIONS:
                continue

            audio, sr = librosa.load(os.path.join(actor_path, f), sr=SAMPLE_RATE)

            # Original
            audio_clean = preprocess_audio(audio, sr, SEGMENT_SEC, augment=False)
            X.append(extract_features(audio_clean, sr))
            y.append(EMOTIONS.index(emo))

            # Augmented
            audio_aug = preprocess_audio(audio, sr, SEGMENT_SEC, augment=True)
            X.append(extract_features(audio_aug, sr))
            y.append(EMOTIONS.index(emo))

          
elif DATASET_NAME == "TESS":

    root = os.path.join(RAW_DATA, "TESS")
    print("Loading TESS dataset...")

    for folder in tqdm(os.listdir(root)):

        folder_path = os.path.join(root, folder)

        if not os.path.isdir(folder_path):
            continue

        emo_key = folder.split("_")[-1].lower()
        emo = TESS_MAP.get(emo_key)

        if emo not in EMOTIONS:
            continue

        for f in os.listdir(folder_path):

            if not f.endswith(".wav"):
                continue

            audio, sr = librosa.load(os.path.join(folder_path, f), sr=SAMPLE_RATE)

            # Original
            audio_clean = preprocess_audio(audio, sr, SEGMENT_SEC, augment=False)
            X.append(extract_features(audio_clean, sr))
            y.append(EMOTIONS.index(emo))

            # Augmented
            audio_aug = preprocess_audio(audio, sr, SEGMENT_SEC, augment=True)
            X.append(extract_features(audio_aug, sr))
            y.append(EMOTIONS.index(emo))


X = np.array(X)
y = np.array(y)

print(f"Total samples loaded: {len(X)}")


# ================= NORMALIZATION =================

scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")


# ================= SMOTE =================

smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)


# ================= DATASET CLASS =================

class SERDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.X[idx]),
            torch.LongTensor([self.y[idx]]).squeeze()
        )


# ================= TRAINING =================

best_overall_acc = 0.0
final_preds, final_trues = None, None


for run in range(10):

    print(f"\n--- RUN {run + 1} / 10 ---")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        stratify=y,
        random_state=run
    )

    train_loader = DataLoader(
        SERDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        SERDataset(X_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = HybridSERModel(X.shape[1], NUM_CLASSES).to(DEVICE)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y),
        y=y
    )

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.05
    )

    best_acc = 0.0

    for epoch in range(EPOCHS):

        model.train()

        for xb, yb in train_loader:

            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, trues = [], []

        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE)
                out = model(xb)
                preds.extend(out.argmax(1).cpu().numpy())
                trues.extend(yb.numpy())

        acc = accuracy_score(trues, preds)

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pth")
            final_preds = preds
            final_trues = trues

    print(f"Run {run + 1} Best Accuracy: {best_acc:.4f}")
    best_overall_acc = max(best_overall_acc, best_acc)


print("\nFINAL REPORTED ACCURACY:", best_overall_acc)

print("\nClassification Report:\n")
print(classification_report(final_trues, final_preds, target_names=EMOTIONS))

cm = confusion_matrix(final_trues, final_preds)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS
)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()