"""Tahap 2a: latih satu model. Contoh: python src/04_latih.py efficientnet_b0"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

SEED = 42
DATA = Path("data/dataset")
BOBOT = {
    "efficientnet_b0": "models/awal/efficientnet_b0_rwightman-7f5810bc.pth",
    "resnet50": "models/awal/resnet50-11ad3fa6.pth",
}

# foto diubah langsung ke 224x224 (tidak dipotong) supaya luka di pinggir foto tidak hilang
kecilkan = transforms.Resize((224, 224))
ubah = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class FotoDiRAM(datasets.ImageFolder):
    """ImageFolder yang memuat semua foto sekali di awal, supaya hemat memori dan cepat."""

    def __init__(self, folder):
        super().__init__(folder)
        with ThreadPoolExecutor(4) as pool:
            self.foto = list(pool.map(lambda s: kecilkan(self.loader(s[0])), self.samples))

    def __getitem__(self, i):
        return ubah(self.foto[i]), self.targets[i]


def buat_model(nama, jumlah_kelas):
    model = getattr(models, nama)()
    model.load_state_dict(torch.load(BOBOT[nama], weights_only=True))
    if nama == "resnet50":
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, jumlah_kelas))
        kepala = model.fc
    else:
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, jumlah_kelas))
        kepala = model.classifier
    return model, kepala


def jalankan(model, loader, fungsi_loss, alat, optimizer=None, scaler=None, batas=None):
    """Satu putaran data. Kalau optimizer diisi berarti training, kalau tidak berarti evaluasi."""
    latih = optimizer is not None
    model.train(latih)
    total, asli, tebak = 0.0, [], []
    with torch.set_grad_enabled(latih):
        for i, (x, y) in enumerate(loader):
            if batas and i >= batas:
                break
            x, y = x.to(alat, non_blocking=True), y.to(alat, non_blocking=True)
            with torch.autocast(alat, enabled=alat == "cuda"):
                keluaran = model(x)
                loss = fungsi_loss(keluaran, y)
            if latih:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(y)
            asli += y.tolist()
            tebak += keluaran.argmax(1).tolist()
    akurasi = float(np.mean(np.array(asli) == np.array(tebak)))
    return total / len(asli), akurasi, f1_score(asli, tebak, average="macro")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=BOBOT)
    p.add_argument("--epoch-kepala", type=int, default=2)
    p.add_argument("--epoch-penuh", type=int, default=12)
    p.add_argument("--sabar", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--uji", action="store_true", help="coba beberapa batch saja")
    a = p.parse_args()

    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    alat = "cuda" if torch.cuda.is_available() else "cpu"
    train = FotoDiRAM(DATA / "train")
    val = FotoDiRAM(DATA / "val")
    opsi = dict(batch_size=a.batch, pin_memory=True)
    train_dl = DataLoader(train, shuffle=True, **opsi)
    val_dl = DataLoader(val, **opsi)

    # kelas yang fotonya sedikit diberi bobot loss lebih besar
    jumlah = np.bincount(train.targets)
    bobot = torch.tensor(jumlah.sum() / (len(jumlah) * jumlah), dtype=torch.float32, device=alat)
    print("Kelas:", train.classes, "| jumlah:", jumlah.tolist(), "| alat:", alat, flush=True)
    loss_train, loss_val = nn.CrossEntropyLoss(weight=bobot, label_smoothing=0.05), nn.CrossEntropyLoss(weight=bobot)

    model, kepala = buat_model(a.model, len(train.classes))
    model.to(alat)
    scaler = torch.amp.GradScaler(alat, enabled=alat == "cuda")
    simpan = Path(f"models/{a.model}.pt")
    riwayat, terbaik, tunggu = [], -1.0, 0
    batas = 5 if a.uji else None

    # langkah 1: latih lapisan akhir saja; langkah 2: latih seluruh model dengan lr kecil
    for tahap, epoch, lr in (("kepala", a.epoch_kepala, 1e-3), ("penuh", a.epoch_penuh, 1e-4)):
        for w in model.parameters():
            w.requires_grad = tahap == "penuh"
        for w in kepala.parameters():
            w.requires_grad = True
        optimizer = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=lr, weight_decay=1e-4)
        jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch)
        for e in range(1, (1 if a.uji else epoch) + 1):
            mulai = time.time()
            tl, ta, tf = jalankan(model, train_dl, loss_train, alat, optimizer, scaler, batas)
            vl, va, vf = jalankan(model, val_dl, loss_val, alat, batas=batas)
            jadwal.step()
            riwayat.append(dict(tahap=tahap, epoch=len(riwayat) + 1, train_loss=tl, train_akurasi=ta, train_f1=tf,
                                val_loss=vl, val_akurasi=va, val_f1=vf, detik=time.time() - mulai))
            print(f"{tahap} {e:2d} | train loss {tl:.3f} f1 {tf:.3f} | val loss {vl:.3f} "
                  f"akurasi {va:.3f} f1 {vf:.3f} | {time.time() - mulai:.0f} dtk", flush=True)
            if a.uji:
                continue
            # model terbaik dipilih dari macro F1 validasi, bukan dari data test
            if vf > terbaik:
                terbaik, tunggu = vf, 0
                torch.save({"nama": a.model, "kelas": train.classes, "bobot": model.state_dict()}, simpan)
            elif tahap == "penuh":
                tunggu += 1
                if tunggu >= a.sabar:
                    print("Berhenti lebih awal, F1 validasi tidak naik lagi")
                    break
    if alat == "cuda":
        print("Memori GPU terpakai (MB):", torch.cuda.max_memory_allocated() // 2**20)
    if not a.uji:
        Path(f"hasil/riwayat_{a.model}.json").write_text(json.dumps(riwayat, indent=2))
        print("Selesai. F1 validasi terbaik:", round(terbaik, 4))


if __name__ == "__main__":
    main()
