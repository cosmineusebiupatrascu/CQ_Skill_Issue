import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps
import pandas as pd
import timm
from tqdm import tqdm

class ResizeWithPad:
    def __init__(self, target_size=(224, 224), fill=(128, 128, 128)):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img):
        return ImageOps.pad(
            img,
            self.target_size,
            method=Image.Resampling.BILINEAR,
            color=self.fill
        )

class CaptchaRouterDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(row["label_id"], dtype=torch.long)
        return image, label

def main():

    BATCH_SIZE = 16
    EPOCHS = 15
    LR = 3e-4
    IMG_SIZE = 224
    MODEL_NAME = "mobilenetv3_small_100"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Alege cele 3 clase pe care vrei să le testezi (exact cum apar în CSV)
    SELECTED_CLASSES = [
        "classic character CAPTCHA",
        "distorted-word CAPTCHA",
        "rotation-block",
        '3x3 grid selection',
        'arithmetic-selection',
        '3x3 jigsaw-swap selection'
        
    ]

    train_transform = transforms.Compose([
        ResizeWithPad((IMG_SIZE, IMG_SIZE), fill=(255, 255, 255)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        ResizeWithPad((IMG_SIZE, IMG_SIZE), fill=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = CaptchaRouterDataset("router_train.csv", transform=train_transform)
    val_dataset = CaptchaRouterDataset("router_val.csv", transform=val_transform)

    # Reconstruim dicționarul cu TOATE clasele din CSV înainte de subsampling
    idx_to_label = dict(zip(train_dataset.df["label_id"], train_dataset.df["label"]))
    with open("router_classes.json", "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, indent=2, ensure_ascii=False)
    print("CLASE DISPONIBILE ÎN CSV:")
    for label in sorted(train_dataset.df["label"].unique()):
        print(repr(label))

    print("\nCLASE SELECTATE:")
    for label in SELECTED_CLASSES:
        print(repr(label))

    # 2. Filtrăm doar cele 3 clase alese
    train_dataset.df = train_dataset.df[train_dataset.df["label"].isin(SELECTED_CLASSES)].copy()
    val_dataset.df = val_dataset.df[val_dataset.df["label"].isin(SELECTED_CLASSES)].copy()

    # 3. Remapăm label_id obligatoriu la 0, 1, 2 pentru CrossEntropyLoss
    sorted_selected = sorted(SELECTED_CLASSES)
    new_label_to_idx = {name: idx for idx, name in enumerate(sorted_selected)}
    idx_to_label = {idx: name for idx, name in enumerate(sorted_selected)}

    train_dataset.df["label_id"] = train_dataset.df["label"].map(new_label_to_idx)
    val_dataset.df["label_id"] = val_dataset.df["label"].map(new_label_to_idx)

    # Salvăm noul dicționar cu cele 3 clase
    with open("router_classes.json", "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, indent=2, ensure_ascii=False)

    # 4. Subsampling (500/clasă la train, 100/clasă la val)
    train_dataset.df = (
        train_dataset.df.sample(frac=1, random_state=42)
        .groupby("label_id", as_index=False)
        .head(200)
        .reset_index(drop=True)
    )

    val_dataset.df = (
        val_dataset.df.sample(frac=1, random_state=42)
        .groupby("label_id", as_index=False)
        .head(50)
        .reset_index(drop=True)
    )

    print(f"Clase selectate: {sorted_selected}")

    
   

    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(DEVICE == "cuda"))

    num_classes = len(idx_to_label)
    print(f"Antrenare pe {DEVICE} pentru {num_classes} tipuri de CAPTCHA.")

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoca {epoch:02d}/{EPOCHS:02d}")
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)
            pbar.set_postfix(loss=f"{train_loss/train_total:.4f}", acc=f"{train_correct/train_total:.4f}")

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    outputs = model(images)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        print(f"Epoca {epoch:02d}/{EPOCHS:02d} | Loss: {train_loss/train_total:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "router_easy_labels.pth")

    print(f"\nAntrenare finalizată. Cea mai bună acuratețe pe validare: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
