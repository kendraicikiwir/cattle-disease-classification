"""Tahap 3: kecilkan model (float16) dan salin foto contoh dari data test untuk web."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

for nama in ("efficientnet_b0", "resnet50"):
    isi = torch.load(f"models/{nama}.pt", map_location="cpu", weights_only=True)
    isi["bobot"] = {k: v.half() if v.is_floating_point() else v for k, v in isi["bobot"].items()}
    tujuan = Path(f"web/model/{nama}.pt")
    torch.save(isi, tujuan)
    print(tujuan, round(tujuan.stat().st_size / 1e6, 1), "MB")

# contoh diambil acak dari data test, bukan dipilih yang tebakannya benar
df = pd.read_csv("data/pembagian.csv")
for kelas, bagian in df[df.bagian == "test"].groupby("kelas"):
    foto = bagian.sample(1, random_state=1).file.iloc[0]
    Image.open(foto).save(f"web/contoh/{kelas}.jpg", quality=90)
    print(kelas, "<-", foto)
