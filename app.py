"""Cattle Disease Classification: skrining PMK dan LSD pada sapi dari foto."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

NAMA_MODEL = {"ResNet50": "resnet50", "EfficientNetB0": "efficientnet_b0"}
INFO = {
    "fmd": ("Penyakit Mulut dan Kuku (PMK)",
            "Pisahkan sapi dari kawanan, batasi keluar masuk kandang, dan segera hubungi dokter hewan. "
            "PMK sangat mudah menular."),
    "lsd": ("Lumpy Skin Disease (LSD)",
            "Pisahkan sapi, kendalikan lalat dan nyamuk di kandang, lalu hubungi dokter hewan."),
    "sehat": ("Tidak terlihat tanda PMK atau LSD",
              "Tetap pantau nafsu makan, suhu tubuh, dan kondisi kulit sapi. Foto saja tidak bisa memastikan sapi sehat."),
}
SINGKAT = {"fmd": "PMK", "lsd": "LSD", "sehat": "Sehat"}

ubah = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.set_page_config(page_title="Cattle Disease Classification", page_icon="🐄", layout="wide")


@st.cache_resource
def muat_model(nama):
    isi = torch.load(f"web/model/{nama}.pt", map_location="cpu", weights_only=True)
    model = getattr(models, nama)()
    fitur = 2048 if nama == "resnet50" else 1280
    lapisan = nn.Sequential(nn.Dropout(0.3), nn.Linear(fitur, len(isi["kelas"])))
    if nama == "resnet50":
        model.fc = lapisan
    else:
        model.classifier = lapisan
    model.load_state_dict(isi["bobot"])
    return model.float().eval(), isi["kelas"]


def prediksi(nama, foto):
    """Mengembalikan peluang tiap kelas dan peta Grad-CAM."""
    model, kelas = muat_model(nama)
    lapisan = model.layer4[-1] if nama == "resnet50" else model.features[-1]
    simpan = {}

    def catat(modul, masukan, keluaran):
        keluaran.retain_grad()
        simpan["fitur"] = keluaran

    kait = lapisan.register_forward_hook(catat)
    try:
        keluaran = model(ubah(foto).unsqueeze(0))
        model.zero_grad()
        keluaran[0, keluaran.argmax()].backward()
    finally:
        kait.remove()
    fitur = simpan["fitur"]
    peta = (fitur.grad.mean((2, 3), keepdim=True) * fitur).sum(1, keepdim=True).relu().detach()
    peta = nn.functional.interpolate(peta, (foto.height, foto.width), mode="bilinear")[0, 0].numpy()
    peluang = dict(zip(kelas, keluaran.softmax(1)[0].tolist()))
    return peluang, peta / (peta.max() + 1e-8)


def tempel_peta(foto, peta):
    warna = matplotlib.colormaps["jet"](peta)[..., :3] * 255
    return Image.fromarray((np.asarray(foto) * 0.6 + warna * 0.4).astype("uint8"))


def halaman_periksa():
    kiri, kanan = st.columns([1, 1.2], gap="large")
    with kiri:
        st.subheader("Foto sapi")
        berkas = st.file_uploader("Unggah foto (JPG, PNG, atau WEBP)", type=["jpg", "jpeg", "png", "webp"])
        contoh = st.pills("Atau coba foto contoh", list(SINGKAT), format_func=SINGKAT.get)
        pilihan = st.radio("Model", [*NAMA_MODEL, "Gabungan keduanya"], horizontal=True)
        sumber = berkas or (f"web/contoh/{contoh}.jpg" if contoh else None)
        if sumber is None:
            st.info("Pilih foto dulu. Usahakan bagian yang dicurigai (mulut, kuku, atau kulit) terlihat jelas.")
            return
        try:
            foto = ImageOps.exif_transpose(Image.open(sumber)).convert("RGB")
        except Exception:
            st.error("Foto tidak bisa dibaca. Coba file lain.")
            return
        foto.thumbnail((900, 900))
        st.image(foto, width="stretch")

    with kanan:
        dipakai = [NAMA_MODEL[pilihan]] if pilihan in NAMA_MODEL else list(NAMA_MODEL.values())
        with st.spinner("Menganalisis foto..."):
            hasil = [prediksi(n, foto) for n in dipakai]
        peluang = {k: float(np.mean([h[0][k] for h in hasil])) for k in hasil[0][0]}
        utama = max(peluang, key=peluang.get)
        judul, saran = INFO[utama]

        st.subheader("Hasil skrining")
        st.markdown(f"### {judul}")
        st.caption(f"Keyakinan model: {peluang[utama]:.0%}")
        for k, v in sorted(peluang.items(), key=lambda t: -t[1]):
            st.progress(v, text=f"{SINGKAT[k]}: {v:.1%}")
        if peluang[utama] < 0.6:
            st.warning("Model kurang yakin. Coba foto yang lebih dekat dan terang.")
        st.markdown(f"**Saran:** {saran}")

        st.markdown("**Bagian yang dilihat model** (merah = paling berpengaruh)")
        for kolom, n, (_, peta) in zip(st.columns(len(hasil)), dipakai, hasil):
            nama = next(k for k, v in NAMA_MODEL.items() if v == n)
            kolom.image(tempel_peta(foto, peta), caption=nama, width="stretch")
        st.caption("Hasil ini hanya skrining awal, bukan diagnosis. Model selalu memilih satu dari tiga kelas, "
                   "termasuk kalau fotonya bukan sapi.")


def halaman_model():
    st.subheader("Perbandingan model di data test (252 foto)")
    if Path("hasil/perbandingan.csv").exists():
        df = pd.read_csv("hasil/perbandingan.csv")
        df["model"] = df.model.map({**{v: k for k, v in NAMA_MODEL.items()}, "gabungan": "Gabungan keduanya"})
        st.dataframe(df.rename(columns={
            "model": "Model", "akurasi": "Akurasi", "akurasi_95": "Rentang 95% akurasi", "macro_f1": "Macro F1",
            "f1_95": "Rentang 95% F1", "parameter_juta": "Parameter (juta)"}).round(3), hide_index=True)
    for file, teks in (("confusion_matrix", "Confusion matrix"), ("kurva_training", "Kurva training"),
                       ("gradcam", "Contoh Grad-CAM dari foto test")):
        if Path(f"hasil/{file}.png").exists():
            st.image(f"hasil/{file}.png", caption=teks)


def halaman_tentang():
    st.subheader("Tentang")
    st.markdown("""
Aplikasi ini mengelompokkan foto sapi menjadi **PMK**, **LSD**, atau **sehat** dengan EfficientNetB0 dan ResNet50.

**Data:** 1.683 foto dari [Mendeley Data](https://data.mendeley.com/datasets/ggpwpscjvm/1) (CC BY 4.0),
menjadi 5.220 gambar setelah data train diaugmentasi.

**Keterbatasan**
- Foto PMK di dataset kebanyakan close-up mulut dan kuku, sedangkan foto sehat banyak yang seluruh badan.
  Model bisa ikut terpengaruh oleh jarak foto.
- Semua foto berasal dari satu dataset, jadi hasil di kandang lain bisa berbeda.
- Model hanya mengenal tiga kelas dan tidak bisa mendeteksi penyakit lain.
""")


st.title("🐄 Cattle Disease Classification")
st.write("Skrining awal penyakit mulut dan kuku (PMK) dan lumpy skin disease (LSD) pada sapi dari foto.")
tab1, tab2, tab3 = st.tabs(["Periksa foto", "Performa model", "Tentang"])
with tab1:
    halaman_periksa()
with tab2:
    halaman_model()
with tab3:
    halaman_tentang()
