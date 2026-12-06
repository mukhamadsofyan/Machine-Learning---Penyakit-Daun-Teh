# Teh Scope

**Diagnosis visual kondisi daun teh berbasis computer vision.** Unggah satu foto daun, atau banyak foto sekaligus, dan dapatkan klasifikasi penyakit atau hama beserta tingkat keyakinan dan peta Grad-CAM yang menjelaskan bagian daun yang dilihat model.

[![Buka aplikasi](https://img.shields.io/badge/Demo-daunteh--ai.streamlit.app-4FD0A4?style=for-the-badge&logo=streamlit&logoColor=white)](https://daunteh-ai.streamlit.app/)
[![Model di Hugging Face](https://img.shields.io/badge/Model-Hugging%20Face-CFA55B?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/SoftMottionn/ComputerVision-Teh)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)

**Demo langsung:** <https://daunteh-ai.streamlit.app/>

---

## Ringkasan

Pemeriksaan kondisi daun teh di lapangan bergantung pada penilaian visual yang memakan waktu dan berbeda antar pemeriksa. Teh Scope menyediakan pembacaan awal yang cepat dan konsisten dari satu foto, dengan keluaran yang dapat diperiksa: setiap hasil disertai confidence, aturan keputusan yang eksplisit, dan visualisasi Grad-CAM.

Aplikasi ini dirancang sebagai **alat bantu penelitian dan penyaringan awal**. Hasilnya bukan pengganti penilaian ahli tanaman atau penyuluh.

## Fitur

| Fitur | Keterangan |
|---|---|
| Analisis satu foto | Unggah berkas atau ambil dari kamera. Hasil dalam beberapa detik. |
| Analisis batch | Hingga 60 foto sekaligus, unduh hasil sebagai CSV dan Grad-CAM sebagai ZIP. |
| Grad-CAM | Overlay, heatmap, atau tampilan berdampingan, dengan pengaturan warna dan opasitas. |
| Keputusan transparan | Tiga status (diterima, belum yakin, ditolak) dengan ambang yang dapat diatur dan disimulasikan. |
| Penolakan non-teh | Foto yang bukan daun teh ditolak, bukan dipaksa masuk ke salah satu kelas. |
| Uji konsistensi | Prediksi dijalankan ulang pada foto yang di-flip dan diputar untuk melihat kestabilan. |
| Pemeriksaan kualitas foto | Peringatan otomatis untuk resolusi rendah, foto buram, dan pencahayaan buruk. |
| Visual penjelas | Profil radar kelas, peta fokus 3×3, dan pusat perhatian model. |
| Riwayat dan ekspor | Riwayat sesi, laporan HTML per foto, hasil JSON, dan gambar Grad-CAM. |
| Panduan kondisi | Ciri, kondisi pendukung, dan langkah umum untuk tiap kelas. |

## Kelas yang dikenali

Model mengklasifikasikan tujuh kelas:

| Kode | Kondisi |
|---|---|
| `algal_spot` | Bercak alga |
| `brown_blight` | Hawar cokelat |
| `gray_blight` | Hawar abu-abu |
| `healthy` | Sehat |
| `helopeltis` | Serangan Helopeltis |
| `red_spot` | Bercak merah |
| `non_tea` | Bukan daun teh |

## Cara keputusan dibuat

```
prediksi tertinggi = non_tea          ->  Ditolak (bukan daun teh)
confidence < ambang                   ->  Belum yakin (foto ulang)
selain itu                            ->  Prediksi diterima
```

Ambang bawaan dibekukan dari data validasi saat pelatihan dan tersimpan di `model_config.json`. Pengguna dapat menggesernya di aplikasi untuk eksplorasi; hasil penelitian sebaiknya memakai nilai bawaan.

## Hasil evaluasi

Angka berikut berasal dari evaluasi tahap awal (v1, ResNet50) dengan dua sumber data terpisah. Dalam dataset berarti data uji dari sumber yang sama dengan data latih (Kaggle). Lintas dataset berarti data dari sumber yang tidak dipakai saat pelatihan (Mendeley).

| Skenario | Hasil |
|---|---|
| Akurasi dalam dataset | 96,1% |
| Akurasi lintas dataset | 80,1% |
| Akurasi pada foto yang diterima (coverage 79,9%) | 91,4% |
| Foto non-teh berhasil ditolak | 99,1% |

Catatan: akurasi turun jelas ketika model bertemu dataset lain, dan foto lapangan dapat berbeda lagi. Versi lanjutan (v2, v3) dilatih dengan tambahan sebagian data Mendeley dan Real-Life, sehingga angkanya tidak boleh dibaca sebagai bukti generalisasi lintas dataset. Perbandingan v1, v2, v3 tersedia di tab **Hasil** aplikasi dan pada berkas evaluasi di repositori model.

## Memulai

### Prasyarat

- Python 3.10 sampai 3.12
- Koneksi internet pada saat pertama dijalankan (untuk mengunduh model)

### Instalasi

```bash
git clone <url-repositori-ini>
cd <nama-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Menjalankan

```bash
streamlit run app.py
```

Saat pertama dijalankan, aplikasi mengunduh bobot model dari Hugging Face dan menyimpannya di cache, sehingga peluncuran berikutnya cepat.

### Memakai model lokal

Letakkan folder hasil ekspor notebook (`model.pth` dan `model_config.json`) di samping `app.py`:

```
.
├── app.py
├── inference.py
├── requirements.txt
└── deploy_v3/
    ├── model.pth
    └── model_config.json
```

Aplikasi memilih `deploy_v3`, lalu `deploy_v2` dan `deploy`. Bila ada lebih dari satu, model dapat dipilih di sidebar.

### Konfigurasi

Dibaca dari variabel lingkungan atau `st.secrets` (`.streamlit/secrets.toml`, atau menu Secrets di Streamlit Cloud).

| Variabel | Bawaan | Fungsi |
|---|---|---|
| `TEA_MODEL_SOURCE` | `auto` | `auto`: lokal bila ada, selain itu Hugging Face. `hf`: selalu Hugging Face. `local`: hanya lokal. |
| `TEA_HF_REPO` | `SoftMottionn/ComputerVision-Teh` | Repositori model di Hugging Face. |
| `TEA_HF_SUBFOLDER` | `deploy_v3` | Folder di dalam repositori yang berisi `model.pth` dan `model_config.json`. |
| `HF_TOKEN` | kosong | Token akses, hanya bila repositori model bersifat private. |
| `TEA_MODEL_DIR` | kosong | Paksa folder model lokal tertentu. |

## Memakai model tanpa antarmuka

`inference.py` dapat dipakai langsung dari kode atau terminal.

```python
from inference import TeaLeafPredictor

predictor = TeaLeafPredictor("deploy_v3")
hasil = predictor.predict("daun.jpg", with_gradcam=True)
print(hasil["status"], hasil["label"], f"{hasil['confidence']:.1%}")
```

```bash
python inference.py foto1.jpg foto2.jpg --model-dir deploy_v3 --gradcam
```

Keluaran `predict` berisi `status`, `label`, `confidence`, `probabilities` per kelas, dan `gradcam_overlay` (bila diminta).

## Struktur proyek

```
.
├── app.py                 Aplikasi Streamlit
├── inference.py           Pemuatan model, prediksi, dan Grad-CAM
├── requirements.txt       Dependensi (PyTorch build CPU)
├── .streamlit/
│   └── config.toml        Tema aplikasi
└── .gitignore             Model dan data besar tidak disimpan di Git
```

Bobot model dan artefak pelatihan disimpan di Hugging Face, bukan di repositori ini, karena ukurannya besar.

## Deploy

Aplikasi berjalan di Streamlit Community Cloud pada <https://daunteh-ai.streamlit.app/>.

1. Hubungkan repositori GitHub ini di Streamlit Cloud dan pilih `app.py` sebagai berkas utama.
2. Pilih Python 3.10 sampai 3.12.
3. Bila repositori model private, tambahkan `HF_TOKEN` di menu Secrets.
4. Muat pertama setelah deploy membutuhkan waktu lebih lama karena model diunduh.

## Privasi

Foto diproses di memori selama sesi berjalan dan tidak ditulis ke disk oleh aplikasi. Riwayat hanya tersimpan di sesi peramban pengguna.

## Keterbatasan

- Hasil bersifat indikatif dan perlu dikonfirmasi oleh penyuluh atau ahli tanaman.
- Performa dapat menurun pada foto dengan latar kompleks, cahaya ekstrem, atau jenis penyakit di luar tujuh kelas.
- Grad-CAM menunjukkan area yang berpengaruh pada keputusan model. Itu bukan bukti bahwa area tersebut merupakan lesi.
- Ambang keputusan dipilih dari data validasi yang sumbernya sama dengan data latih, sehingga cenderung longgar untuk data dari sumber baru.

## Lisensi

Dirilis di bawah lisensi MIT. Lihat berkas `LICENSE`.

## Hak cipta

© 2026 Nama Anda / Tim Penelitian. Hak cipta dilindungi.