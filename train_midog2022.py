
# MIDOG2022 

import os, cv2, torch, timm, gc
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

# ------------------ CLEAN GPU ------------------
gc.collect()
torch.cuda.empty_cache()

# ------------------ DEVICE ------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# ------------------ PATHS -------------------
PATCH_FOLDER = "patches"
CSV_FILE = "annotations.csv"

# ---------------- HYPERPARAMS ---------------
BATCH_SIZE = 8            # 🔥 reduced
EPOCHS = 80
LR = 1e-4
NUM_WORKERS = 2

# ---------------- NORMALIZATION -------------
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ---------------- DATASET -------------------
class MIDOGDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(PATCH_FOLDER, row["image"])
        img = cv2.imread(img_path)

        if img is None:
            img = np.zeros((224,224,3), dtype=np.uint8)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2,0,1))

        return torch.tensor(img, dtype=torch.float32), torch.tensor(row["label"], dtype=torch.long)

# ---------------- MODEL ---------------------
class XCIT_Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "xcit_medium_24_p8_224",   # XCiT-M/8
            pretrained=True,
            num_classes=0
        )

        dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Linear(dim, dim//2),
            nn.GELU(),
            nn.Linear(dim//2, 2)
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))

# ---------------- DATA ---------------------
df = pd.read_csv(CSV_FILE).sample(frac=1, random_state=42)
train_df = df.sample(frac=0.8, random_state=42)
val_df = df.drop(train_df.index)

train_loader = DataLoader(
    MIDOGDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader = DataLoader(
    MIDOGDataset(val_df),
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# ---------------- TRAIN ---------------------
model = XCIT_Model().to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

scaler = torch.cuda.amp.GradScaler()   # 🔥 AMP

best_f1 = 0

for epoch in range(EPOCHS):

    model.train()
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        imgs = imgs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():  # 🔥 mixed precision
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    model.eval()
    preds, gt = [], []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast():
                outputs = model(imgs)

            preds.extend(torch.argmax(outputs, 1).cpu().numpy())
            gt.extend(labels.cpu().numpy())

    p = precision_score(gt, preds)
    r = recall_score(gt, preds)
    f = f1_score(gt, preds)

    print(f"Epoch {epoch+1} | Precision:{p:.4f} Recall:{r:.4f} F1:{f:.4f}")

    if f > best_f1:
        best_f1 = f
        torch.save(model.state_dict(), "best_model.pth")

print("\nFINAL BEST F1:", best_f1)
