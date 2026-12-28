"""Tahap 1a: baca semua foto dari zip, cek yang rusak, kecilkan, dan hitung hash."""
import hashlib
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, ImageOps

ZIP = Path("data/raw/FMD_LSD.zip")
KELUARAN = Path("data/bersih")
SISI_PENDEK = 320

# dua kelas sehat digabung, tapi asalnya tetap dicatat
FOLDER = {
    "FMD": ("fmd", "fmd"),
    "LSD": ("lsd", "lsd"),
    "HEALTHY FMD": ("sehat", "sehat_fmd"),
    "HEALTHY LSD": ("sehat", "sehat_lsd"),
}


def proses(tugas):
    nama_zip, kelas, asal, nomor = tugas
    baris = {"file_asli": nama_zip, "kelas": kelas, "asal": asal, "rusak": False}
    with zipfile.ZipFile(ZIP) as z:
        isi = z.read(nama_zip)
    try:
        foto = ImageOps.exif_transpose(Image.open(io.BytesIO(isi))).convert("RGB")
    except Exception as e:
        return {**baris, "rusak": True, "error": str(e)}
    baris.update(lebar=foto.width, tinggi=foto.height, sha=hashlib.sha256(isi).hexdigest())
    skala = SISI_PENDEK / min(foto.size)
    if skala < 1:
        foto = foto.resize((round(foto.width * skala), round(foto.height * skala)), Image.LANCZOS)
    tujuan = KELUARAN / kelas / f"{asal}_{nomor:04d}.jpg"
    foto.save(tujuan, quality=92)
    baris.update(file=tujuan.as_posix(), phash=str(imagehash.phash(foto)))
    return baris


if __name__ == "__main__":
    with zipfile.ZipFile(ZIP) as z:
        semua = sorted(n for n in z.namelist() if not n.endswith("/"))
    tugas, hitung = [], {}
    for n in semua:
        kelas, asal = FOLDER[n.split("/")[-2]]
        hitung[asal] = hitung.get(asal, 0) + 1
        tugas.append((n, kelas, asal, hitung[asal]))
        (KELUARAN / kelas).mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=4) as pool:
        df = pd.DataFrame(pool.map(proses, tugas, chunksize=20))
    df.to_csv("data/daftar_foto.csv", index=False)

    print("Jumlah foto :", len(df))
    print("Foto rusak  :", int(df.rusak.sum()))
    print(df.asal.value_counts().to_string())
    print(df[["lebar", "tinggi"]].describe().loc[["min", "50%", "max"]].to_string())
    print("Duplikat persis (sha sama):", int(df.duplicated("sha").sum()))
