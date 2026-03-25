# train.py
# Run: python train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from config import EPOCHS, BATCH_SIZE, LEARNING_RATE, MODEL_PATH
from dataset import SignDataset
from model import build_model

def train():
    ds = SignDataset(augment=True)
    if len(ds) == 0:
        print("Data folder is empty! Run collection first."); return

    n_train = int(len(ds) * 0.8)
    train_set, val_set = random_split(ds, [n_train, len(ds) - n_train])
    
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    device = torch.device("cpu") # Requirement 5.7
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Training Started...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for clips, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(clips.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch} complete.")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()