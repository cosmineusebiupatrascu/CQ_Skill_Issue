import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps
import pandas as pd
import timm
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import os

# Definim clasele pe care vrem să le unim și numele noii clase combinate
CLASSES_TO_MERGE = {
    "geometric-shape recognition",
    "inverted-letter selection",
}
MERGED_CLASS_NAME = "other"


class ResizeWithPad:
    def __init__(self, target_size=(224, 224), fill=(255, 255, 255)):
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
    def __init__(self, csv_path, transform=None, grayscale_classes=None):
        self.df = pd.read_csv(csv_path)

        # Eliminăm imaginile de background ('bg' în numele fișierului) din clasa 'rotation-block'
        is_rotation = self.df["label"] == "rotation-block"
        has_bg_in_name = self.df["image_path"].apply(lambda p: "bg" in Path(p).stem.lower())
        self.df = self.df[~(is_rotation & has_bg_in_name)].reset_index(drop=True)

        self.transform = transform
        self.grayscale_classes = set(grayscale_classes) if grayscale_classes else set()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")

        # Aplicăm grayscale (păstrând 3 canale RGB pentru MobileNetV3) DOAR pe clasele vizate
        if row["label"] in self.grayscale_classes:
            image = ImageOps.grayscale(image).convert("RGB")

        if self.transform:
            image = self.transform(image)
        label = torch.tensor(row["label_id"], dtype=torch.long)
        return image, label




def plot_training_curves(history: dict, save_path: str = "training_metrics.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Grafic 1: Loss
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "s--", label="Val Loss", linewidth=2)
    ax1.set_title("Evoluția Loss-ului pe Epoci")
    ax1.set_xlabel("Epocă")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_xticks(list(epochs))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Grafic 2: Accuracy
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "s--", label="Val Accuracy", linewidth=2)
    ax2.set_title("Evoluția Acurateței pe Epoci")
    ax2.set_xlabel("Epocă")
    ax2.set_ylabel("Acuratețe (%)")
    ax2.set_ylim(0, 105)
    ax2.set_xticks(list(epochs))
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Grafic metrici salvat în: {save_path}")


def plot_confusion_matrix(model, val_loader, class_names: list, device: str, save_path: str = "confusion_matrix.png"):
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)

    model.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu().numpy()
            for t, p in zip(labels.numpy(), preds):
                cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Matrice de Confuzie (Validare)",
        ylabel="Clasă Reală",
        xlabel="Clasă Prezisă",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12, fontweight="bold"
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Matrice de confuzie salvată în: {save_path}")







def main():
    BATCH_SIZE = 16
    EPOCHS = 10
    LR = 3e-4
    IMG_SIZE = 224
    MODEL_NAME = "mobilenetv3_small_100"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Clasele finale (cele 2 unite sub MERGED_CLASS_NAME + restul)
    SELECTED_CLASSES = [
        "classic character CAPTCHA",
        "rotation-block",
        MERGED_CLASS_NAME,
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

    # Specificăm că doar MERGED_CLASS_NAME va fi convertită în grayscale
    train_dataset = CaptchaRouterDataset(
        "router_train.csv",
        transform=train_transform,
        grayscale_classes=[MERGED_CLASS_NAME],
    )
    val_dataset = CaptchaRouterDataset(
        "router_val.csv",
        transform=val_transform,
        grayscale_classes=[MERGED_CLASS_NAME],
    )

    # 1. Unim cele două clase într-una singură înainte de filtrare
    train_dataset.df["label"] = train_dataset.df["label"].replace(
        list(CLASSES_TO_MERGE), MERGED_CLASS_NAME
    )
    val_dataset.df["label"] = val_dataset.df["label"].replace(
        list(CLASSES_TO_MERGE), MERGED_CLASS_NAME
    )

    # 2. Filtrăm doar clasele selectate
    train_dataset.df = train_dataset.df[train_dataset.df["label"].isin(SELECTED_CLASSES)].copy()
    val_dataset.df = val_dataset.df[val_dataset.df["label"].isin(SELECTED_CLASSES)].copy()

    # 3. Remapăm label_id la 0, 1, 2
    sorted_selected = sorted(SELECTED_CLASSES)
    new_label_to_idx = {name: idx for idx, name in enumerate(sorted_selected)}
    idx_to_label = {idx: name for idx, name in enumerate(sorted_selected)}

    train_dataset.df["label_id"] = train_dataset.df["label"].map(new_label_to_idx)
    val_dataset.df["label_id"] = val_dataset.df["label"].map(new_label_to_idx)

    with open("router_classes.json", "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, indent=2, ensure_ascii=False)

    # 4. Subsampling (200/clasă la train, 50/clasă la val)
    # Clasa combinată va avea ~100 exemple din fiecare sub-tip (200 total)
    train_dataset.df = (
        train_dataset.df.sample(frac=1, random_state=42)
        .groupby("label_id", as_index=False)
        .head(50)
        .reset_index(drop=True)
    )

    val_dataset.df = (
        val_dataset.df.sample(frac=1, random_state=42)
        .groupby("label_id", as_index=False)
        .head(10)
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

    # Liste pentru stocarea istoricului metricilor pe fiecare epocă
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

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
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        epoch_train_loss = train_loss / train_total
        epoch_val_loss = val_loss / val_total
        epoch_train_acc = train_correct / train_total
        epoch_val_acc = val_correct / val_total

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)

        print(
            f"Epoca {epoch:02d}/{EPOCHS:02d} | "
            f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | "
            f"Train Acc: {epoch_train_acc:.4f} | Val Acc: {epoch_val_acc:.4f}"
        )

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "router_easy3.pth")

    print(f"\nAntrenare finalizată. Cea mai bună acuratețe pe validare: {best_val_acc:.4f}")

    # --- GENERARE GRAFICE ---
    plot_training_curves(history, save_path="training_metrics.png")

    # Încărcăm cel mai bun model salvat pentru matricea de confuzie
    model.load_state_dict(torch.load("router_easy3.pth", map_location=DEVICE, weights_only=True))
    plot_confusion_matrix(model, val_loader, sorted_selected, DEVICE, save_path="confusion_matrix.png")

if __name__ == "__main__":
    main()


