"""Gambar contoh foto asli dan hasil augmentasinya untuk README."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

df = pd.read_csv("data/pembagian.csv")
fig, ax = plt.subplots(3, 4, figsize=(11, 8))
for i, kelas in enumerate(["fmd", "lsd", "sehat"]):
    foto = df[(df.kelas == kelas) & (df.bagian == "train")].sample(1, random_state=3).file.iloc[0]
    nama = Path(foto).stem
    for j in range(4):
        file = f"{nama}.jpg" if j == 0 else f"{nama}_aug{j}.jpg"
        ax[i, j].imshow(Image.open(f"data/dataset/train/{kelas}/{file}"))
        ax[i, j].set_title(f"{kelas.upper()} - {'asli' if j == 0 else f'augmentasi {j}'}")
        ax[i, j].axis("off")
plt.tight_layout()
plt.savefig("hasil/contoh_augmentasi.png", dpi=80)
