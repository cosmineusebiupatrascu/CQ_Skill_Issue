# from pathlib import Path
# from PIL import Image, ImageOps
# import pandas as pd

# class ResizeWithPad:
#     def __init__(self, target_size=(224, 224), fill=(128, 128, 128)):
#         self.target_size = target_size
#         self.fill = fill

#     def __call__(self, img):
#         return ImageOps.pad(
#             img,
#             self.target_size,
#             method=Image.Resampling.BILINEAR,
#             color=self.fill
#         )

# def preview_images(image_paths=None, target_size=(224, 224)):
#     out_dir = Path("preview_images")
#     out_dir.mkdir(exist_ok=True)
#     transform = ResizeWithPad(target_size=target_size, fill=(255, 255, 255))

#     # Dacă nu dai tu 3 căi, ia automat 3 imagini din clase diferite din CSV
#     if not image_paths:
#         df = pd.read_csv("router_train.csv")
#         samples = df.groupby("label").sample(1, random_state=42).sample(3, random_state=42)
#         items = [(row["label"], Path(row["image_path"])) for _, row in samples.iterrows()]
#     else:
#         items = [(f"custom_{i}", Path(p)) for i, p in enumerate(image_paths, 1)]

#     for i, (label, img_path) in enumerate(items, 1):
#         orig = Image.open(img_path).convert("RGB")
#         processed = transform(orig)

#         # Creăm o imagine comparativă (Original vs. Preprocesat) sau salvăm separat
#         safe_label = label.replace(" ", "_").replace("/", "-")
#         orig_out = out_dir / f"{i}_{safe_label}_1_original.png"
#         proc_out = out_dir / f"{i}_{safe_label}_2_padded_{target_size[0]}x{target_size[1]}.png"

#         orig.save(orig_out)
#         processed.save(proc_out)

#         print(f"[{i}] Clasă: {label}")
#         print(f"    Dimensiune originală:   {orig.size[0]}x{orig.size[1]}")
#         print(f"    Dimensiune preprocesată: {processed.size[0]}x{processed.size[1]}")
#         print(f"    Salvat în: {proc_out.resolve()}\n")

# if __name__ == "__main__":
#     # # Opțiunea A: Alege automat 3 imagini din clase diferite
#     # preview_images()

#     # Opțiunea B: Decomentează și pune cele 3 căi ale tale dacă vrei imagini specifice
#     my_paths = [
#     r"D:\FACULTATE\Code_Quest\exemple\img1.jpeg",
#     r"D:\FACULTATE\Code_Quest\exemple\img2.jpeg",
#     r"D:\FACULTATE\Code_Quest\exemple\img3.jpeg",
#     ]
#     preview_images(image_paths=my_paths)
print("CLASE DISPONIBILE ÎN CSV:")
for label in sorted(router_train.df["label"].unique()):
    print(repr(label))

print("\nCLASE SELECTATE:")
for label in SELECTED_CLASSES:
    print(repr(label))