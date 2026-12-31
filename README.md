# Cattle Disease Classification

Web-Based Classification of Foot-and-Mouth Disease (FMD) and Lumpy Skin Disease (LSD) in Cattle Using EfficientNetB0 and ResNet50.

Proyek Ujian Akhir Praktikum Pembelajaran Mesin

**Demo langsung:** https://cattle-disease-classification.streamlit.app/

**Notebook:** [klasifikasi_penyakit_sapi.ipynb](notebook/klasifikasi_penyakit_sapi.ipynb) ([buka di Colab](https://colab.research.google.com/github/kendraicikiwir/cattle-disease-classification/blob/main/notebook/klasifikasi_penyakit_sapi.ipynb)), berisi alur data, training, dan evaluasi. Training aslinya dijalankan di laptop lewat `src/04_latih.py`.

## Deskripsi proyek

Penyakit mulut dan kuku (PMK) dan lumpy skin disease (LSD) mudah menyebar antar sapi. Peternak sering baru sadar setelah gejalanya parah, padahal dokter hewan tidak selalu dekat. Proyek ini membuat aplikasi web untuk skrining awal: pengguna mengunggah foto sapi, lalu model memperkirakan apakah foto itu menunjukkan **PMK**, **LSD**, atau **sehat**.

Hasilnya bukan diagnosis dan tidak menggantikan pemeriksaan dokter hewan.

## Dataset

[A Field-Oriented Benchmark Dataset for FMD–LSD Differential Diagnosis in Beef Cattle Under Unconstrained Farm Conditions](https://data.mendeley.com/datasets/ggpwpscjvm/1) (Paul & Biswas, 2026, Mendeley Data, DOI 10.17632/ggpwpscjvm.1, lisensi CC BY 4.0). Dua kelas sehat di dataset asli digabung menjadi satu. Foto di `web/contoh` dan `hasil` berasal dari dataset ini dan sudah dikecilkan.

| Kelas | Foto asli | Train | Train + augmentasi | Validasi | Test |
|---|---|---|---|---|---|
| PMK (fmd) | 247 | 173 | 692 | 37 | 37 |
| LSD | 476 | 334 | 1.336 | 71 | 71 |
| Sehat | 960 | 672 | 2.688 | 144 | 144 |
| **Total** | **1.683** | **1.179** | **4.716** | **252** | **252** |

Total akhir 5.220 gambar. Augmentasi (flip, zoom, rotasi, kecerahan, kontras) hanya untuk data train.

![Contoh augmentasi](hasil/contoh_augmentasi.png)

### Mencegah kebocoran data

Banyak foto di dataset adalah jepretan berulang dari sapi yang sama. Pada percobaan pertama, foto dikelompokkan dengan perceptual hash saja, dan ternyata sebagian sapi masih muncul di train dan test sekaligus. Pengelompokan lalu ditambah kemiripan fitur ResNet50 (ImageNet), sehingga foto yang mirip selalu berada di bagian yang sama. Kedua model dilatih ulang, dan semua angka di bawah memakai pembagian yang sudah diperbaiki.

## Model

Keduanya memakai bobot awal ImageNet dan dilatih dengan cara yang sama:

- **EfficientNetB0**: 4,0 juta parameter, ringan.
- **ResNet50**: 23,5 juta parameter, lebih besar.

Lapisan akhir dilatih 2 epoch (lr 1e-3), lalu seluruh model maksimal 12 epoch (lr 1e-4, AdamW, cosine schedule, early stopping). Karena jumlah foto tiap kelas tidak seimbang, loss diberi bobot per kelas. Model yang disimpan adalah yang macro F1 validasinya tertinggi.

## Hasil dan analisis

Diukur pada 252 foto test yang tidak diaugmentasi.

| Model | Akurasi | Macro F1 | Rentang 95% F1 | Recall PMK | Recall LSD | Recall sehat |
|---|---|---|---|---|---|---|
| EfficientNetB0 | 0,972 | 0,953 | 0,910-0,984 | 0,811 | 1,000 | 1,000 |
| **ResNet50** | 0,972 | **0,959** | 0,925-0,986 | **0,919** | 0,958 | 0,993 |
| Gabungan (rata-rata peluang) | 0,972 | 0,953 | 0,913-0,985 | 0,838 | 0,986 | 1,000 |

![Confusion matrix](hasil/confusion_matrix.png)
![Kurva training](hasil/kurva_training.png)

- Akurasi keduanya sama dan rentang F1-nya saling tumpang tindih, jadi **tidak ada model yang terbukti lebih baik secara keseluruhan**.
- Perbedaannya ada pada jenis kesalahan. EfficientNetB0 melewatkan 7 dari 37 foto PMK, ResNet50 hanya 3. Untuk penyakit yang cepat menular, melewatkan PMK lebih berbahaya, dan F1 validasi ResNet50 juga lebih tinggi (0,958 dibanding 0,931), sehingga ResNet50 dijadikan pilihan bawaan di web.
- EfficientNetB0 enam kali lebih kecil, jadi tetap menarik untuk perangkat terbatas.
- Menggabungkan kedua model tidak menaikkan hasil.
- F1 train mendekati 1,00 sedangkan validasi berhenti di 0,93-0,96, tanda ada sedikit overfitting.

### Keterbatasan

- Tiga foto yang salah ditebak kedua model semuanya sapi PMK yang difoto dari jauh, dan ditebak sehat. Foto PMK di dataset memang kebanyakan close-up mulut dan kuku, sedangkan foto sehat banyak yang seluruh badan, jadi model kemungkinan ikut terpengaruh jarak foto.
- Di Grad-CAM, perhatian model sering tepat di mulut dan kuku, tetapi pada sebagian foto LSD jatuh di luar benjolan.
- Data test berasal dari dataset yang sama. Hasil di kandang lain bisa lebih rendah.
- Foto PMK di data test hanya 37, jadi angka recall-nya masih kasar.

![Grad-CAM](hasil/gradcam.png)

## Instalasi dan menjalankan aplikasi

Butuh Python 3.10 atau lebih baru.

```bash
git clone https://github.com/kendraicikiwir/cattle-disease-classification.git
cd cattle-disease-classification
pip install -r requirements.txt
streamlit run app.py
```

### Mengulang training

1. Unduh dataset, ambil `FMD_LSD.zip`, simpan di `data/raw/`.
2. Unduh bobot awal [EfficientNetB0](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth) dan [ResNet50](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) ke `models/awal/`.
3. Pasang PyTorch versi GPU kalau ada, lalu jalankan:

```bash
pip install -r requirements.txt -r requirements-train.txt
python src/01_cek_data.py
python src/02_fitur.py
python src/03_siapkan_data.py
python src/03b_contoh_augmentasi.py
python src/04_latih.py efficientnet_b0
python src/04_latih.py resnet50
python src/05_evaluasi.py
python src/06_siapkan_web.py
```

## Struktur

```
app.py          aplikasi Streamlit
src/            kode data, training, dan evaluasi
notebook/       ringkasan data, training, dan evaluasi
web/            model untuk web (float16), foto contoh, dan gaya tampilan
hasil/          tabel, grafik, log training, dan daftar pembagian foto
```

Sebagian kode dan dokumentasi dibuat dengan bantuan Claude (AI).
