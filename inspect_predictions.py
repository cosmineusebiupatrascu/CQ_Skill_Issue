# import json
# import torch
# import timm
# import pandas as pd
# from PIL import Image
# from torchvision import transforms
##################################################3
#inferenta pe 3 imgini random din setul de date 
###################################################
# def test_visual_samples(num_samples=3):
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # 1. Încărcăm maparea claselor
#     with open("router_classes.json", "r", encoding="utf-8") as f:
#         idx_to_label = {int(k): v for k, v in json.load(f).items()}

#     # 2. Încărcăm modelul antrenat
#     model = timm.create_model(
#         "mobilenetv3_small_100",
#         pretrained=False,
#         num_classes=len(idx_to_label)
#     )
#     model.load_state_dict(torch.load("router_best.pth", map_location=device, weights_only=True))
#     model.to(device).eval()

#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#     ])

#     # 3. Alegem N imagini din clase diferite din setul de validare
#     val_df = pd.read_csv("router_val.csv")
#     samples = val_df.groupby("label").sample(1).sample(num_samples)

#     print(f"=== Testare pe {num_samples} imagini din setul de validare ===\n")

#     with torch.no_grad():
#         for i, (_, row) in enumerate(samples.iterrows(), 1):
#             img_path = row["image_path"]
#             true_label = row["label"]

#             image = Image.open(img_path).convert("RGB")
#             tensor = transform(image).unsqueeze(0).to(device)

#             logits = model(tensor)
#             probs = torch.softmax(logits, dim=1)[0]
#             top3_probs, top3_ids = torch.topk(probs, k=3)

#             pred_label = idx_to_label[top3_ids[0].item()]
#             status = "CORECT" if pred_label == true_label else "GREȘIT"

#             print(f"[{i}] Status: {status}")
#             print(f"    Fișier (Ctrl+Click să deschizi): {img_path}")
#             print(f"    Etichetă reală: {true_label}")
#             print(f"    Top 3 predicții:")
#             for rank in range(3):
#                 lbl = idx_to_label[top3_ids[rank].item()]
#                 prb = top3_probs[rank].item() * 100
#                 print(f"      {rank+1}. {lbl:<32} ({prb:.2f}%)")
#             print("-" * 65)

# if __name__ == "__main__":
#     test_visual_samples(num_samples=3)
#####################################
#infereanta pe 3 exemple din afara setului de date
####################################
import json
import torch
import timm
from pathlib import Path
from PIL import Image, ImageOps
from torchvision import transforms

# 1. Path-urile către cele 3 imagini ale tale
IMAGE_PATHS = [
    r"D:\FACULTATE\Code_Quest\exemple\img1.jpeg",
    r"D:\FACULTATE\Code_Quest\exemple\img2.jpeg",
    r"D:\FACULTATE\Code_Quest\exemple\img3.jpeg",
    r"D:\FACULTATE\Code_Quest\exemple\img4.jpeg",
    # r"D:\FACULTATE\Code_Quest\exemple\img5.png",
    # r"D:\FACULTATE\Code_Quest\exemple\img6.png",
    # r"D:\FACULTATE\Code_Quest\exemple\img7.png",
    # r"D:\FACULTATE\Code_Quest\exemple\img8.png",
]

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

def run_inference(image_paths):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open("router_classes.json", "r", encoding="utf-8") as f:
        idx_to_label = {int(k): v for k, v in json.load(f).items()}

    num_classes = len(idx_to_label)
    model = timm.create_model(
        "mobilenetv3_small_100",
        pretrained=False,
        num_classes=num_classes
    )
    # 2. Încărcăm noul model antrenat pe toate clasele
    model.load_state_dict(torch.load("router_easy3.pth", map_location=device, weights_only=True))
    model.to(device).eval()

    # 3. Aceeași preprocesare ca la antrenare (ResizeWithPad + alb 255, 255, 255)
    transform = transforms.Compose([
        ResizeWithPad((224, 224), fill=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    k_top = min(3, num_classes)

    with torch.no_grad():
        for i, raw_path in enumerate(image_paths, 1):
            path = Path(raw_path)
            if not path.exists():
                print(f"[{i}] EROARE: Fișierul nu există -> {path}\n")
                continue

            image = Image.open(path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)

            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top_probs, top_ids = torch.topk(probs, k=k_top)

            best_label = idx_to_label[top_ids[0].item()]
            best_conf = top_probs[0].item() * 100

            print(f"[{i}] Fișier: {path.name}")
            print(f"    Tip prezis: {best_label} ({best_conf:.2f}%)")
            print(f"    Top {k_top} variante:")
            for rank in range(k_top):
                lbl = idx_to_label[top_ids[rank].item()]
                prb = top_probs[rank].item() * 100
                print(f"      {rank + 1}. {lbl:<32} {prb:.2f}%")
            print("-" * 60)

if __name__ == "__main__":
    run_inference(IMAGE_PATHS)


    
# import json
# import torch
# import timm
# import pandas as pd
# from PIL import Image
# from torchvision import transforms
# from sklearn.metrics import classification_report, accuracy_score
# from tqdm import tqdm

# def evaluate_unseen(samples_per_class=500):
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     with open("router_classes.json", "r", encoding="utf-8") as f:
#         idx_to_label = {int(k): v for k, v in json.load(f).items()}

#     # 1. Reproducem exact cele 100 de imagini/clasă folosite la validarea din timpul antrenării
#     full_val_df = pd.read_csv("router_val.csv")
#     used_val_df = (
#         full_val_df.sample(frac=1, random_state=42)
#         .groupby("label_id", as_index=False)
#         .head(100)
#     )

#     # 2. Păstrăm DOAR imaginile complet nevăzute (restul din router_val.csv)
#     unseen_df = full_val_df[~full_val_df["image_path"].isin(used_val_df["image_path"])].copy()

#     # Alegem câte `samples_per_class` imagini nevăzute pentru un test rapid (~10 secunde)
#     test_df = (
#         unseen_df.sample(frac=1, random_state=99)
#         .groupby("label_id", as_index=False)
#         .head(samples_per_class)
#         .reset_index(drop=True)
#     )
#     print(f"Testare pe {len(test_df)} imagini complet NEVĂZUTE ({samples_per_class}/clasă)...")

#     # 3. Încărcăm modelul
#     model = timm.create_model(
#         "mobilenetv3_small_100",
#         pretrained=False,
#         num_classes=len(idx_to_label)
#     )
#     model.load_state_dict(torch.load("router_best_3.pth", map_location=device, weights_only=True))
#     model.to(device).eval()

#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#     ])

#     y_true, y_pred = [], []
#     batch_imgs, batch_labels = [], []

#     with torch.no_grad():
#         for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Inferență"):
#             img = Image.open(row["image_path"]).convert("RGB")
#             batch_imgs.append(transform(img))
#             batch_labels.append(row["label_id"])

#             if len(batch_imgs) == 64 or idx == len(test_df) - 1:
#                 tensor = torch.stack(batch_imgs).to(device)
#                 preds = model(tensor).argmax(dim=1).cpu().tolist()
#                 y_pred.extend(preds)
#                 y_true.extend(batch_labels)
#                 batch_imgs, batch_labels = [], []

#     acc = accuracy_score(y_true, y_pred)
#     print(f"\nAcuratețe generală pe imagini nevăzute: {acc * 100:.2f}%\n")

#     target_names = [idx_to_label[i] for i in range(len(idx_to_label))]
#     print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

# if __name__ == "__main__":
#     evaluate_unseen(samples_per_class=500)