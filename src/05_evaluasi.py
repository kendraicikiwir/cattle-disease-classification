"""Tahap 2b: uji kedua model di data test, lalu buat tabel, confusion matrix, dan Grad-CAM."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MODEL = ["efficientnet_b0", "resnet50"]
ALAT = "cuda" if torch.cuda.is_available() else "cpu"
ubah = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def muat(nama):
    isi = torch.load(f"models/{nama}.pt", map_location=ALAT, weights_only=True)
    model = getattr(models, nama)()
    lapisan = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048 if nama == "resnet50" else 1280, len(isi["kelas"])))
    if nama == "resnet50":
        model.fc = lapisan
    else:
        model.classifier = lapisan
    model.load_state_dict(isi["bobot"])
    return model.to(ALAT).eval(), isi["kelas"]


@torch.no_grad()
def tebak(model, loader):
    return np.concatenate([model(x.to(ALAT)).softmax(1).cpu().numpy() for x, _ in loader])


def rentang(y, p, fungsi, n=1000):
    """Rentang kepercayaan 95% dengan bootstrap, karena data test hanya 252 foto."""
    acak = np.random.default_rng(42)
    nilai = [fungsi(y[i], p[i]) for i in (acak.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(nilai, [2.5, 97.5])


def gradcam(model, nama, foto):
    lapisan = model.layer4[-1] if nama == "resnet50" else model.features[-1]
    simpan = {}

    def catat(modul, masukan, keluaran):
        keluaran.retain_grad()
        simpan["o"] = keluaran

    kait = lapisan.register_forward_hook(catat)
    keluaran = model(ubah(foto).unsqueeze(0).to(ALAT))
    kelas = int(keluaran.argmax())
    model.zero_grad()
    keluaran[0, kelas].backward()
    kait.remove()
    o = simpan["o"]
    peta = (o.grad.mean((2, 3), keepdim=True) * o).sum(1, keepdim=True).relu()
    peta = nn.functional.interpolate(peta, (224, 224), mode="bilinear")[0, 0].detach().cpu().numpy()
    return peta / (peta.max() + 1e-8), kelas


if __name__ == "__main__":
    data = datasets.ImageFolder("data/dataset/test", ubah)
    loader = DataLoader(data, batch_size=32)
    y = np.array(data.targets)
    f1 = lambda a, b: f1_score(a, b, average="macro")
    asal = pd.read_csv("data/pembagian.csv")
    asal = dict(zip(asal.file.map(lambda f: Path(f).name), asal.asal))
    file = [Path(f) for f, _ in data.samples]

    ringkas, semua, model_siap, daftar_prob = [], {"file": [f.name for f in file], "asli": y}, {}, []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, nama in enumerate(MODEL):
        model, kelas = muat(nama)
        model_siap[nama] = model
        prob = tebak(model, loader)
        daftar_prob.append(prob)
        p = prob.argmax(1)
        semua[nama] = p
        a1, a2 = rentang(y, p, accuracy_score)
        b1, b2 = rentang(y, p, f1)
        ringkas.append({"model": nama, "akurasi": accuracy_score(y, p), "akurasi_95": f"{a1:.3f}-{a2:.3f}",
                        "macro_f1": f1(y, p), "f1_95": f"{b1:.3f}-{b2:.3f}",
                        "parameter_juta": sum(w.numel() for w in model.parameters()) / 1e6})
        laporan = classification_report(y, p, target_names=kelas, digits=3)
        Path(f"hasil/laporan_{nama}.txt").write_text(laporan)
        print(f"\n=== {nama} ===\n{laporan}")
        ConfusionMatrixDisplay.from_predictions(y, p, display_labels=kelas, ax=ax[i], colorbar=False, cmap="Blues")
        ax[i].set_title(nama)
    plt.tight_layout()
    plt.savefig("hasil/confusion_matrix.png", dpi=90)

    # ensemble sederhana: rata-rata peluang kedua model
    p = np.mean(daftar_prob, axis=0).argmax(1)
    semua["gabungan"] = p
    a1, a2 = rentang(y, p, accuracy_score)
    b1, b2 = rentang(y, p, f1)
    ringkas.append({"model": "gabungan", "akurasi": accuracy_score(y, p), "akurasi_95": f"{a1:.3f}-{a2:.3f}",
                    "macro_f1": f1(y, p), "f1_95": f"{b1:.3f}-{b2:.3f}",
                    "parameter_juta": sum(r["parameter_juta"] for r in ringkas)})
    laporan = classification_report(y, p, target_names=data.classes, digits=3)
    Path("hasil/laporan_gabungan.txt").write_text(laporan)
    print(f"\n=== gabungan ===\n{laporan}")

    tabel = pd.DataFrame(ringkas)
    tabel.to_csv("hasil/perbandingan.csv", index=False)
    print("\n", tabel.round(3).to_string(index=False))
    semua = pd.DataFrame(semua)
    semua["asal"] = semua.file.map(asal)
    semua.to_csv("hasil/prediksi_test.csv", index=False)
    print("\nJumlah salah per asal foto:")
    print(pd.DataFrame({m: (semua[m] != semua.asli).groupby(semua.asal).sum() for m in MODEL}).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for nama in MODEL:
        r = pd.read_json(f"hasil/riwayat_{nama}.json")
        ax[0].plot(r.epoch, r.val_f1, marker="o", label=nama)
        ax[1].plot(r.epoch, r.val_loss, marker="o", label=nama)
    ax[0].set(title="Macro F1 validasi", xlabel="epoch"), ax[1].set(title="Loss validasi", xlabel="epoch")
    ax[0].legend(), ax[1].legend()
    plt.tight_layout()
    plt.savefig("hasil/kurva_training.png", dpi=90)

    # Grad-CAM: 2 foto acak per kelas, bagian merah = paling berpengaruh
    acak = np.random.default_rng(7)
    pilih = [int(k) for c in range(3) for k in acak.choice(np.where(y == c)[0], 2, replace=False)]
    fig, ax = plt.subplots(3, 6, figsize=(15, 8))
    for j, k in enumerate(pilih):
        foto = Image.open(file[k]).convert("RGB").resize((224, 224))
        ax[0, j].imshow(foto), ax[0, j].set_title(f"asli: {data.classes[y[k]]}")
        for b, nama in enumerate(MODEL, 1):
            peta, tebakan = gradcam(model_siap[nama], nama, foto)
            ax[b, j].imshow(foto), ax[b, j].imshow(peta, cmap="jet", alpha=0.4)
            ax[b, j].set_title(f"{nama}: {data.classes[tebakan]}", fontsize=9)
    for s in ax.flat:
        s.axis("off")
    plt.tight_layout()
    plt.savefig("hasil/gradcam.png", dpi=80)
