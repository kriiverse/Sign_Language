# model.py
import torch
import torch.nn as nn
from config import NUM_CLASSES, SEQ_LEN

class FrameCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                        # 64->32
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                        # 32->16
            nn.Dropout2d(0.2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4,4)),
            nn.Dropout2d(0.2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*4*4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
        )
    def forward(self, x):
        return self.fc(self.net(x))   # (B, 128)

class SignModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.seq_len = SEQ_LEN
        self.cnn = FrameCNN()
        self.gru = nn.GRU(128, 256, num_layers=2,
                          batch_first=True, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        # x: (B, 3, SEQ_LEN, H, W)
        B = x.shape[0]
        # extract per-frame features
        x = x.permute(0, 2, 1, 3, 4)              # (B, SEQ_LEN, 3, H, W)
        x = x.reshape(B * self.seq_len, 3,
                       x.shape[3], x.shape[4])    # (B*SEQ, 3, H, W)
        feats = self.cnn(x)                        # (B*SEQ, 128)
        feats = feats.reshape(B, self.seq_len, 128)
        out, _ = self.gru(feats)                   # (B, SEQ, 256)
        last   = out[:, -1, :]                     # (B, 256)
        return self.head(last)                     # (B, NUM_CLASSES)

def build_model():
    m = SignModel()
    p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"Model ready — {p:,} parameters")
    return m