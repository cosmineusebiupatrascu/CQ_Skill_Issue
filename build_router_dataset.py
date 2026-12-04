import unicodedata
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASET_ROOT = Path("D:\FACULTATE\Code_Quest\Proiect\dataset")  # Schimbă cu calea ta
VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

def normalize_label(name: str) -> str:
    # Normalizează Unicode și înlocuiește semnul × și cratimele speciale cu echivalente ASCII
    text = unicodedata.normalize("NFKC", name)
    text = text.replace("×", "x").replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-")
    return text.strip()

rows = []
empty_folders = []

for captcha_type_dir in sorted(DATASET_ROOT.iterdir()):
    if not captcha_type_dir.is_dir():
        continue

    raw_name = captcha_type_dir.name
    clean_label = normalize_label(raw_name)

    # Căutare recursivă a tuturor imaginilor din folderul clasei (indiferent de subfoldere)
    img_files = [
        f for f in captcha_type_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in VALID_EXTS
    ]

    if not img_files:
        # Diagnostic: vedem ce extensii există în folderele fără imagini detectate
        all_exts = {f.suffix.lower() for f in captcha_type_dir.rglob("*") if f.is_file()}
        empty_folders.append((raw_name, all_exts))
        continue

    for img_path in img_files:
        rows.append({
            "image_path": str(img_path.resolve()),
            "label": clean_label,
            "raw_folder": raw_name
        })

df = pd.DataFrame(rows)
print(f"Total clase detectate: {df['label'].nunique()}")
print(f"Total imagini găsite: {len(df)}\n")
print("Distribuția pe clase:")
print(df["label"].value_counts().to_string())

if empty_folders:
    print("\nFoldere fără imagini valide (verifică extensiile găsite):")
    for folder_name, exts in empty_folders:
        print(f" - {folder_name}: extensii găsite = {exts}")

# Mapare nume clasă -> ID numeric
classes = sorted(df["label"].unique())
label_to_idx = {name: idx for idx, name in enumerate(classes)}
df["label_id"] = df["label"].map(label_to_idx)

# Împărțire stratificată Train (80%) / Val (20%)
train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["label_id"]
)

# utf-8-sig păstrează diacriticele și caracterele speciale intacte și în Windows/Excel
train_df.to_csv("router_train.csv", index=False, encoding="utf-8-sig")
val_df.to_csv("router_val.csv", index=False, encoding="utf-8-sig")
print("\nFișierele router_train.csv și router_val.csv au fost salvate cu succes.")
