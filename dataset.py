# dataset.py
import os, cv2, random
import numpy as np
import torch
from torch.utils.data import Dataset
from config import SIGNS, IMG_SIZE, SEQ_LEN, DATA_DIR

class SignDataset(Dataset):
    def __init__(self, augment=False):
        self.augment = augment
        self.samples = []
        for label, sign in enumerate(SIGNS):
            sign_dir = os.path.join(DATA_DIR, sign)
            if not os.path.exists(sign_dir):
                continue
            for clip in sorted(os.listdir(sign_dir)):
                cp = os.path.join(sign_dir, clip)
                if os.path.isdir(cp):
                    fs = [f for f in os.listdir(cp) if f.endswith(".png")]
                    if len(fs) >= SEQ_LEN:
                        self.samples.append((cp, label))
        print(f"Dataset: {len(self.samples)} clips, {len(SIGNS)} signs")

    def _load(self, path):
        files = sorted(f for f in os.listdir(path) if f.endswith(".png"))[:SEQ_LEN]
        frames = []
        for f in files:
            img = cv2.imread(os.path.join(path, f))  # colour BGR
            if img is None:
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            frames.append(img.astype(np.float32))
        while len(frames) < SEQ_LEN:
            frames.append(frames[-1].copy() if frames else
                          np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32))
        return np.stack(frames)  # (SEQ_LEN, H, W, 3)

    def _augment(self, frames):
        if random.random() > 0.5:
            frames = frames[:, :, ::-1, :].copy()
        alpha = random.uniform(0.7, 1.3)
        beta  = random.uniform(-20, 20)
        frames = np.clip(frames * alpha + beta, 0, 255)
        if random.random() > 0.5:
            angle = random.uniform(-12, 12)
            h, w  = IMG_SIZE, IMG_SIZE
            M     = cv2.getRotationMatrix2D((w/2,h/2), angle, 1.0)
            frames = np.stack([cv2.warpAffine(f, M, (w,h)) for f in frames])
        return frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        frames = self._load(path)               # (SEQ_LEN, H, W, 3)  0-255
        if self.augment:
            frames = self._augment(frames)
        frames = frames / 255.0                 # normalise
        # to (3, SEQ_LEN, H, W)
        frames = np.transpose(frames, (3, 0, 1, 2))
        tensor = torch.tensor(frames, dtype=torch.float32)
        return tensor, label