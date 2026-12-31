"""Cattle Disease Classification: skrining PMK dan LSD pada sapi dari foto."""
import base64
from pathlib import Path

import altair as alt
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


def pakai_contoh(kelas):
    # ganti key uploader supaya foto unggahan sebelumnya dikosongkan
    st.session_state.contoh = kelas
    st.session_state.nomor += 1


def hapus_contoh():
    st.session_state.contoh = None


def pilih_foto():
    """Kolom kiri: unggah foto atau pakai contoh, lalu pilih model."""
    st.session_state.setdefault("contoh", None)
    st.session_state.setdefault("nomor", 0)

    st.subheader("Pilih foto sapi")
    berkas = st.file_uploader("Unggah foto (JPG, PNG, atau WEBP)", type=["jpg", "jpeg", "png", "webp"],
                              key=f"unggah{st.session_state.nomor}", on_change=hapus_contoh)
    st.write("Atau coba foto contoh:")
    with st.container(horizontal=True, gap="small"):
        for k, nama in SINGKAT.items():
            with st.container(width=92, gap="small"):
                st.image(f"web/contoh/{k}.jpg", width="stretch")
                st.button(nama, key=f"contoh_{k}", on_click=pakai_contoh, args=(k,), width="stretch",
                          type="primary" if st.session_state.contoh == k else "secondary")
    pilihan = st.radio("Model", [*NAMA_MODEL, "Gabungan keduanya"], horizontal=True)

    contoh = st.session_state.contoh
    return berkas or (f"web/contoh/{contoh}.jpg" if contoh else None), pilihan


def kartu_hasil(peluang, utama):
    baris = "".join(
        f'<div class="baris {k}"><span>{SINGKAT[k]}</span>'
        f'<div class="jalur"><div class="isi" style="width:{v:.1%}"></div></div>'
        f'<span class="angka">{v:.1%}</span></div>'
        for k, v in sorted(peluang.items(), key=lambda t: -t[1]))
    st.markdown(f'<div class="hasil {utama}"><h3>{INFO[utama][0]}</h3>'
                f'<p>Keyakinan model: {peluang[utama]:.0%}</p>{baris}</div>', unsafe_allow_html=True)


def halaman_periksa():
    kiri, kanan = st.columns([1, 1.5], gap="large")
    with kiri:
        sumber, pilihan = pilih_foto()

    with kanan:
        st.subheader("Hasil skrining")
        if sumber is None:
            with st.container(border=True):
                st.markdown("""
Belum ada foto. Supaya hasilnya lebih baik:

- Foto bagian yang dicurigai dari dekat: mulut, kuku, atau kulit.
- Pastikan foto terang dan tidak buram.
- Satu foto untuk satu sapi.
""")
            return
        try:
            foto = ImageOps.exif_transpose(Image.open(sumber)).convert("RGB")
        except Exception:
            st.error("Foto tidak bisa dibaca. Coba file lain.")
            return
        foto.thumbnail((900, 900))

        dipakai = [NAMA_MODEL[pilihan]] if pilihan in NAMA_MODEL else list(NAMA_MODEL.values())
        with st.spinner("Menganalisis foto..."):
            hasil = [prediksi(n, foto) for n in dipakai]
        peluang = {k: float(np.mean([h[0][k] for h in hasil])) for k in hasil[0][0]}
        utama = max(peluang, key=peluang.get)

        kartu_hasil(peluang, utama)
        if peluang[utama] < 0.6:
            st.warning("Model kurang yakin. Coba foto yang lebih dekat dan terang.")
        st.markdown(f"**Saran:** {INFO[utama][1]}")

        st.markdown("**Bagian yang dilihat model** (merah = paling berpengaruh)")
        kolom = st.columns(len(hasil) + 1)
        kolom[0].image(foto, caption="Foto asli", width="stretch")
        for kol, n, (_, peta) in zip(kolom[1:], dipakai, hasil):
            nama = next(k for k, v in NAMA_MODEL.items() if v == n)
            kol.image(tempel_peta(foto, peta), caption=nama, width="stretch")
        st.caption("Hasil ini hanya skrining awal, bukan diagnosis. Model selalu memilih satu dari tiga kelas, "
                   "termasuk kalau fotonya bukan sapi.")


def gambar_matriks(tebakan, m, nama):
    label = list(SINGKAT.values())
    df = pd.crosstab(tebakan.asli, tebakan[m]).stack().reset_index(name="jumlah")
    df["Asli"], df["Tebakan"] = df.asli.map(dict(enumerate(label))), df[m].map(dict(enumerate(label)))
    dasar = alt.Chart(df, title=nama, height=260).encode(
        x=alt.X("Tebakan:N", sort=label, axis=alt.Axis(labelAngle=0)), y=alt.Y("Asli:N", sort=label))
    kotak = dasar.mark_rect(cornerRadius=6).encode(
        color=alt.Color("jumlah:Q", scale=alt.Scale(range=["#1B3527", "#8FD3A0"]), legend=None))
    angka = dasar.mark_text(fontSize=18, fontWeight="bold").encode(
        text="jumlah:Q", color=alt.condition("datum.jumlah > 100", alt.value("#10231A"), alt.value("#EAF2EA")))
    return kotak + angka


def halaman_model():
    nama_model = {**{v: k for k, v in NAMA_MODEL.items()}, "gabungan": "Gabungan keduanya"}
    tebakan = pd.read_csv("hasil/prediksi_test.csv")
    df = pd.read_csv("hasil/perbandingan.csv")

    st.subheader("Hasil ResNet50 di 252 foto test")
    resnet = df[df.model == "resnet50"].iloc[0]
    pmk = tebakan[tebakan.asli == 0]
    with st.container(horizontal=True):
        st.metric("Akurasi", f"{resnet.akurasi:.1%}", border=True)
        st.metric("Macro F1", f"{resnet.macro_f1:.3f}", border=True)
        st.metric("PMK yang dikenali", f"{(pmk.resnet50 == 0).sum()} dari {len(pmk)}", border=True)

    st.subheader("Foto yang ditebak benar per kelas")
    tabel = {}
    for m, nama in nama_model.items():
        benar = (tebakan[m] == tebakan.asli).groupby(tebakan.asli).agg(["sum", "count"])
        tabel[nama] = [f"{b} dari {n}" for b, n in benar.values]
    st.table(pd.DataFrame(tabel, index=list(SINGKAT.values())))
    st.write("Akurasi kedua model sama. ResNet50 dipakai sebagai pilihan awal karena lebih sedikit melewatkan PMK, "
             "tapi selisihnya kecil.")

    st.subheader("Angka lengkap")
    df["model"] = df.model.map(nama_model)
    st.dataframe(df.rename(columns={
        "model": "Model", "akurasi": "Akurasi", "akurasi_95": "Rentang 95% akurasi", "macro_f1": "Macro F1",
        "f1_95": "Rentang 95% F1", "parameter_juta": "Parameter (juta)"}).round(3), hide_index=True)

    st.subheader("Confusion matrix")
    st.write("Baris adalah kelas asli, kolom adalah tebakan model.")
    for kolom, (nama, m) in zip(st.columns(2), NAMA_MODEL.items()):
        kolom.altair_chart(gambar_matriks(tebakan, m, nama), width="stretch")

    st.subheader("Kurva training")
    riwayat = pd.concat([pd.read_json(f"hasil/riwayat_{m}.json").assign(Model=nama) for nama, m in NAMA_MODEL.items()])
    for kolom, isi, judul in zip(st.columns(2), ("val_f1", "val_loss"), ("Macro F1 validasi", "Loss validasi")):
        kolom.altair_chart(alt.Chart(riwayat, title=judul, height=280).mark_line(point=True).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y(f"{isi}:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color("Model:N", sort=list(NAMA_MODEL), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", "epoch", alt.Tooltip(isi, format=".3f")]), width="stretch")

    with st.expander("Contoh Grad-CAM dari foto test"):
        st.image("hasil/gradcam.png", caption="Baris atas foto asli, lalu EfficientNetB0 dan ResNet50 (fmd = PMK)")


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


gaya = Path("web/gaya.css").read_text(encoding="utf-8")
foto_kepala = base64.b64encode(Path("web/contoh/sehat.jpg").read_bytes()).decode()
st.markdown(f"<style>{gaya}</style>", unsafe_allow_html=True)
st.markdown(f"""<div class="kepala"><div class="kepala-teks"><h1>Cattle Disease Classification</h1>
<p>Skrining awal penyakit mulut dan kuku (PMK) dan lumpy skin disease (LSD) pada sapi dari foto.</p></div>
<div class="kepala-foto" style="background-image:url(data:image/jpeg;base64,{foto_kepala})"></div></div>""",
            unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Periksa foto", "Performa model", "Tentang"])
with tab1:
    halaman_periksa()
with tab2:
    halaman_model()
with tab3:
    halaman_tentang()
