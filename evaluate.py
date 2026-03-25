# evaluate.py
# Run: python evaluate.py
import torch, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix, classification_report
from config import SIGNS, MODEL_PATH
from dataset import SignDataset
from model import SignModel

def evaluate():
    print("\n=== EVALUATION ===")
    ds = SignDataset(augment=False)
    n  = int(len(ds)*0.8)
    _, val = random_split(ds,[n,len(ds)-n],
                          generator=torch.Generator().manual_seed(42))
    loader = DataLoader(val, batch_size=8, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = SignModel()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()

    preds,truth=[],[]
    with torch.no_grad():
        for clips,labels in loader:
            out = model(clips.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            truth.extend(labels.numpy())

    preds,truth = np.array(preds),np.array(truth)
    print(f"Accuracy: {(preds==truth).mean()*100:.1f}%\n")
    print(classification_report(truth,preds,target_names=SIGNS,zero_division=0))

    cm   = confusion_matrix(truth,preds)
    norm = cm.astype(float)/(cm.sum(1,keepdims=True)+1e-9)
    fig,ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
    fig.colorbar(im,ax=ax)
    ax.set_xticks(range(len(SIGNS))); ax.set_yticks(range(len(SIGNS)))
    ax.set_xticklabels(SIGNS,rotation=30,ha="right")
    ax.set_yticklabels(SIGNS)
    for i in range(len(SIGNS)):
        for j in range(len(SIGNS)):
            if cm[i,j]:
                c = "white" if norm[i,j]>0.5 else "black"
                ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=11,color=c)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {(preds==truth).mean()*100:.1f}% accuracy")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png",dpi=150)
    print("Saved: confusion_matrix.png")

if __name__ == "__main__":
    evaluate()