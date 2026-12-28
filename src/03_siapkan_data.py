"""Tahap 1b: kelompokkan foto mirip, bagi train/val/test, lalu augmentasi data train."""
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

SEED = 42
PORSI = {"test": 0.15, "val": 0.15}   # sisanya train
VERSI_AUG = 3                         # versi tambahan per foto train
TUJUAN = Path("data/dataset")

# batas kemiripan fitur (umum, nomor file berdekatan), dipilih dengan melihat contoh pasangan foto.
# sehat_lsd lebih tinggi karena foto seluruh badan terlihat mirip walaupun sapinya berbeda
BATAS = {"fmd": (0.75, 0.60), "lsd": (0.78, 0.65), "sehat_fmd": (0.78, 0.65), "sehat_lsd": (0.85, 0.70)}


def buat_kelompok(df):
    """Foto yang mirip (kemungkinan sapi yang sama) diberi nomor kelompok yang sama."""
    bit = np.array([[int(b) for b in f"{int(h, 16):064b}"] for h in df.phash], dtype=np.int32)
    jarak = bit @ (1 - bit).T
    jarak = jarak + jarak.T
    fitur = np.load("data/fitur.npy")
    kemiripan = fitur @ fitur.T
    nomor = df.file_asli.map(lambda n: int(re.findall(r"\d+", Path(n).stem)[-1])).to_numpy()
    asal = df.asal.to_numpy(dtype=object)

    induk = list(range(len(df)))

    def cari(i):
        while induk[i] != i:
            i = induk[i]
        return i

    for i in range(len(df)):
        sama_asal = asal == asal[i]
        mirip = jarak[i] <= 12
        dekat = abs(nomor - nomor[i]) <= 3
        umum, berurutan = BATAS[asal[i]]
        mirip |= (kemiripan[i] >= umum) | (dekat & ((kemiripan[i] >= berurutan) | (jarak[i] <= 22)))
        for j in np.where(sama_asal & mirip)[0]:
            a, b = cari(i), cari(int(j))
            if a != b:
                induk[b] = a
    return [cari(i) for i in range(len(df))]


def bagi(df):
    """Bagi per kelompok, terpisah untuk tiap asal supaya proporsi kelas terjaga."""
    acak = random.Random(SEED)
    hasil = pd.Series("train", index=df.index)
    for _, bagian in df.groupby("asal"):
        kelompok = [g.index for _, g in bagian.groupby("kelompok")]
        acak.shuffle(kelompok)
        for nama, porsi in PORSI.items():
            target, terisi = round(len(bagian) * porsi), 0
            sisa = []
            for idx in kelompok:
                if terisi + len(idx) <= target:
                    hasil[idx] = nama
                    terisi += len(idx)
                else:
                    sisa.append(idx)
            kelompok = sisa
    return hasil


def augmentasi(foto, acak):
    if acak.random() < 0.5:
        foto = ImageOps.mirror(foto)
    # zoom: potong 75-100% bagian foto
    s = acak.uniform(0.75, 1.0)
    w, h = int(foto.width * s), int(foto.height * s)
    x, y = acak.randint(0, foto.width - w), acak.randint(0, foto.height - h)
    foto = foto.crop((x, y, x + w, y + h))
    foto = foto.rotate(acak.uniform(-15, 15), Image.BILINEAR, fillcolor=(124, 116, 104))
    foto = ImageEnhance.Brightness(foto).enhance(acak.uniform(0.75, 1.25))
    return ImageEnhance.Contrast(foto).enhance(acak.uniform(0.8, 1.2))


def simpan(baris):
    asli = Path(baris["file"])
    folder = TUJUAN / baris["bagian"] / baris["kelas"]
    shutil.copy(asli, folder / asli.name)
    if baris["bagian"] == "train":
        foto = Image.open(asli).convert("RGB")
        for k in range(1, VERSI_AUG + 1):
            acak = random.Random(f"{SEED}-{asli.stem}-{k}")
            augmentasi(foto, acak).save(folder / f"{asli.stem}_aug{k}.jpg", quality=90)


if __name__ == "__main__":
    df = pd.read_csv("data/daftar_foto.csv")
    df["kelompok"] = buat_kelompok(df)
    df["bagian"] = bagi(df)
    df.to_csv("data/pembagian.csv", index=False)

    ukuran = df.groupby("kelompok").size()
    print("Kelompok:", len(ukuran), "| berisi >1 foto:", int((ukuran > 1).sum()),
          "| terbesar:", ukuran.max())
    assert df.groupby("kelompok").bagian.nunique().max() == 1, "ada kelompok yang bocor"

    if TUJUAN.exists():
        shutil.rmtree(TUJUAN)
    for b in ("train", "val", "test"):
        for k in df.kelas.unique():
            (TUJUAN / b / k).mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(simpan, df.to_dict("records"), chunksize=20))

    asli = pd.crosstab(df.kelas, df.bagian, margins=True)[["train", "val", "test", "All"]]
    print("\nFoto asli:\n", asli.to_string())
    akhir = {b: {k: len(list((TUJUAN / b / k).glob("*.jpg"))) for k in sorted(df.kelas.unique())}
             for b in ("train", "val", "test")}
    akhir = pd.DataFrame(akhir)
    print("\nSetelah augmentasi:\n", akhir.to_string())
    print("Total akhir:", int(akhir.to_numpy().sum()))
