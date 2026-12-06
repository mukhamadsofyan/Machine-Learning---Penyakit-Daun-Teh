"""
Teh Scope — klasifikasi kondisi daun teh (Streamlit), tampilan premium. Satu file.

Struktur folder:

    Tubes-Tea/
      Ml-Tea/
        app.py          
        inference.py
        deploy_v3/            
          model.pth
          model_config.json
        .streamlit/config.toml   

Jalankan:

    pip install "streamlit>=1.40" torch torchvision numpy pandas pillow huggingface_hub
    cd Tubes-Tea/Ml-Tea
    streamlit run app.py

Sumber model (TEA_MODEL_SOURCE):
  auto (bawaan) : pakai folder lokal deploy_v3/deploy_v2/deploy bila ada; kalau tidak ada, unduh dari Hugging Face.
  hf            : selalu Hugging Face (repo TEA_HF_REPO, folder TEA_HF_SUBFOLDER, token HF_TOKEN bila private).
  local         : hanya lokal.
Setelan dibaca dari variabel lingkungan atau st.secrets (.streamlit/secrets.toml / Secrets di Streamlit Cloud).
Hasil hanya alat bantu penelitian; bukan pengganti penilaian ahli tanaman.
"""
from __future__ import annotations

import base64
import hashlib
import html
import inspect
import io
import json
import math
import os
import sys
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

st.set_page_config(page_title="Teh Scope", page_icon="🍃", layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR, BASE_DIR / "Ml-Tea", BASE_DIR.parent / "Ml-Tea"]
PROJECT_DIR = next((d for d in SEARCH_DIRS if (d / "inference.py").exists()), BASE_DIR)
sys.path.insert(0, str(PROJECT_DIR))

from inference import TeaLeafPredictor  # noqa: E402



def find_model_dirs() -> dict[str, Path]:
    """Cari folder model lokal (model.pth + model_config.json). v3 diprioritaskan."""
    roots = [PROJECT_DIR, PROJECT_DIR.parent, PROJECT_DIR / "tea_leaf_project", PROJECT_DIR.parent / "tea_leaf_project",
             Path.cwd(), Path.cwd() / "tea_leaf_project"]
    cands: list[Path] = [Path(os.environ["TEA_MODEL_DIR"]).expanduser()] if os.environ.get("TEA_MODEL_DIR") else []
    for r in roots:
        if r.is_dir():
            cands += sorted(r.glob("deploy*"), key=lambda p: p.name, reverse=True)  # deploy_v3 > deploy_v2 > deploy
    found: dict[str, Path] = {}
    for c in cands:
        if (c / "model.pth").exists() and (c / "model_config.json").exists():
            found.setdefault(str(c.resolve()), c.resolve())
    return found


def _cfg(name: str, default: str = "") -> str:
    """Baca konfigurasi dari variabel lingkungan, lalu st.secrets (mis. Streamlit Community Cloud)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # noqa: BLE001  (tidak ada secrets.toml)
        return default


@st.cache_resource(show_spinner=False)
def download_from_hf(repo: str, subfolder: str, token: str) -> str:
    """Unduh model dari Hugging Face (satu kali; berikutnya dari cache). Mengembalikan folder yang berisi model.pth."""
    from huggingface_hub import hf_hub_download

    tok = token or None
    sub = subfolder.strip("/")
    pre = f"{sub}/" if sub else ""
    cfg_path = hf_hub_download(repo_id=repo, filename=f"{pre}model_config.json", token=tok)
    hf_hub_download(repo_id=repo, filename=f"{pre}model.pth", token=tok)
    for extra in ("outputs/experiment_summary_mean_std.csv", "outputs/v1_v2_v3_evaluation.csv"):  # opsional, untuk tab Model/Hasil
        try:
            hf_hub_download(repo_id=repo, filename=extra, token=tok)
        except Exception:  # noqa: BLE001
            pass
    return str(Path(cfg_path).parent)


HF_REPO = _cfg("TEA_HF_REPO", "SoftMottionn/ComputerVision-Teh")
HF_SUBFOLDER = _cfg("TEA_HF_SUBFOLDER", "deploy_v3")   # folder di dalam repo HF yang berisi model.pth + model_config.json
HF_TOKEN = _cfg("HF_TOKEN", "")                         # hanya perlu bila repo HF private
MODEL_SOURCE = _cfg("TEA_MODEL_SOURCE", "auto").lower()  # auto = lokal bila ada, selain itu HF | hf = selalu HF | local = hanya lokal
MAX_UPLOAD_MB = 10
MAX_BATCH = 60
MAX_HISTORY = 150
ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
# Streamlit baru memakai width="stretch"; versi lama memakai use_container_width.
FULL = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}

# =============================================================== konten
COPYRIGHT_HOLDER = "Mukhamad Sofyan - Rizqullah Zuhayr Alfito Khan - Luqmanul Hakim / Universitas Muhammadiyah Malang"   
COPYRIGHT_NOTE = "Alat bantu penelitian; bukan pengganti penilaian ahli tanaman."
LABELS = {
    "algal_spot": "Bercak alga",
    "brown_blight": "Hawar cokelat",
    "gray_blight": "Hawar abu-abu",
    "healthy": "Sehat",
    "helopeltis": "Serangan Helopeltis",
    "red_spot": "Bercak merah",
    "non_tea": "Bukan daun teh",
}

# warna disetel untuk latar gelap
STATUS = {
    "accepted": {"color": "#4FD0A4", "mark": "✓", "title": "Prediksi diterima", "text": "Keyakinan model di atas ambang. Tetap periksa langsung di kebun."},
    "uncertain": {"color": "#E8B04A", "mark": "?", "title": "Belum yakin", "text": "Keyakinan di bawah ambang. Foto ulang lebih dekat dengan cahaya merata."},
    "rejected_non_tea": {"color": "#E5634F", "mark": "✕", "title": "Ditolak", "text": "Citra diprediksi bukan daun teh. Pastikan daun memenuhi bingkai."},
}

KNOWLEDGE = {
    "healthy": {
        "name": "Daun sehat",
        "cause": "Tidak ada gangguan terdeteksi.",
        "signs": ["Warna hijau merata, permukaan halus", "Tidak ada bercak, cincin, atau bagian mengering"],
        "conditions": ["Nutrisi, air, dan naungan seimbang"],
        "actions": ["Lanjutkan pemantauan rutin", "Jaga sanitasi kebun dan jadwal pemetikan"],
    },
    "algal_spot": {
        "name": "Bercak alga (algal leaf spot)",
        "cause": "Alga parasit Cephaleuros sp.",
        "signs": ["Bercak bulat kecil dengan tepi jelas", "Warna hijau keabu-abuan hingga oranye-karat", "Permukaan bercak agak kasar seperti beludru"],
        "conditions": ["Kelembaban tinggi dan naungan terlalu rapat", "Drainase buruk atau tanaman kurang hara"],
        "actions": ["Perbaiki drainase dan sirkulasi udara", "Kurangi naungan berlebih lewat pemangkasan", "Pemupukan seimbang, termasuk kalium", "Pakai fungisida hanya bila perlu, sesuai anjuran penyuluh dan label produk"],
    },
    "brown_blight": {
        "name": "Hawar cokelat (brown blight)",
        "cause": "Jamur Colletotrichum sp.",
        "signs": ["Bercak cokelat tidak beraturan, sering dari tepi atau ujung daun", "Kadang membentuk pola cincin", "Lebih sering pada daun tua atau daun yang terluka"],
        "conditions": ["Kelembaban tinggi", "Luka akibat petik atau serangga, tanaman stres"],
        "actions": ["Jaga kebersihan kebun dan buang sisa daun terserang", "Hindari luka saat memetik", "Nutrisi seimbang agar tanaman tidak stres", "Konsultasikan pengendalian kimia dengan penyuluh"],
    },
    "gray_blight": {
        "name": "Hawar abu-abu (gray blight)",
        "cause": "Jamur Pestalotiopsis sp.",
        "signs": ["Bercak abu-abu hingga keputihan berpinggir cokelat", "Cincin konsentris dengan titik hitam kecil di tengah", "Umumnya pada daun tua atau area luka"],
        "conditions": ["Kelembaban tinggi, curah hujan sering", "Luka mekanis akibat pemetikan atau alat"],
        "actions": ["Sanitasi: kumpulkan dan singkirkan daun terserang", "Kurangi luka pada tanaman", "Perbaiki sirkulasi udara", "Konsultasikan fungisida dengan penyuluh bila serangan meluas"],
    },
    "helopeltis": {
        "name": "Serangan Helopeltis (kepik pengisap pucuk)",
        "cause": "Serangga Helopeltis spp.",
        "signs": ["Bercak cekung kecil cokelat atau hitam pada tunas, tangkai, dan daun muda", "Daun muda mengerut atau melengkung", "Pertumbuhan pucuk terhambat"],
        "conditions": ["Pucuk muda banyak, kelembaban tinggi", "Naungan rapat"],
        "actions": ["Pantau pucuk secara berkala", "Petik teratur sesuai putaran petik", "Kelola naungan", "Manfaatkan musuh alami; pakai insektisida selektif hanya sesuai anjuran"],
    },
    "red_spot": {
        "name": "Bercak merah (red spot)",
        "cause": "Beragam; label ini dapat mencakup lebih dari satu penyebab.",
        "signs": ["Bercak kemerahan hingga cokelat kemerahan pada helai daun"],
        "conditions": ["Perlu pengamatan lapangan untuk memastikan penyebab"],
        "actions": ["Pantau apakah bercak menyebar", "Jaga sanitasi kebun", "Minta pemeriksaan ahli patologi tanaman untuk memastikan penyebabnya"],
    },
    "non_tea": {
        "name": "Bukan daun teh",
        "cause": "Citra tidak menyerupai daun teh.",
        "signs": ["Objek lain, daun tanaman lain, atau latar yang dominan"],
        "conditions": [],
        "actions": ["Foto satu daun teh dari dekat", "Pakai latar polos dan cahaya merata", "Hindari banyak objek dalam satu bingkai"],
    },
}

PHOTO_TIPS = [
    ("01", "Satu daun", "Isi bingkai dengan satu daun, bagian bercak terlihat jelas."),
    ("02", "Cahaya merata", "Pakai cahaya alami; hindari bayangan keras dan blitz."),
    ("03", "Fokus tajam", "Pegang stabil agar tidak buram; fokuskan pada bercak."),
    ("04", "Latar polos", "Tangan atau kertas putih membantu model."),
]

LEAF_SVG = (
    '<svg viewBox="0 0 400 400" fill="none" stroke="currentColor" stroke-width="1.2" aria-hidden="true">'
    '<path d="M200 380C90 330 40 210 70 90c10-35 30-55 60-70 45 20 130 30 190 110 40 60 30 190-120 250Z" opacity=".9"/>'
    '<path d="M200 380C190 290 170 190 128 60" />'
    '<path d="M186 320c-30-8-60-30-84-62M176 262c-26-6-52-22-72-48M165 205c-22-4-44-18-60-38M154 150c-16-4-32-14-44-28M193 330c28-6 62-26 90-66M184 268c26-6 54-24 76-52M173 208c22-4 46-20 64-44M162 150c18-4 36-14 50-30" opacity=".55"/>'
    '</svg>'
)

# Arah desain: lembar spesimen herbarium di ruang gelap. Hijau lakuer, kuningan, serif editorial,
# satu momen gerak (garis pindai di hero).
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Instrument+Sans:wght@400;500;600;700&display=swap');
:root{
  --bg:#050D0A; --bg2:#091612; --panel:rgba(255,255,255,.028); --panel2:rgba(255,255,255,.055);
  --line:rgba(226,220,200,.09); --line2:rgba(226,220,200,.17);
  --ink:#F1ECDD; --mute:#98ABA2; --jade:#4FD0A4; --jade2:#2C9A76; --gold:#CFA55B; --warn:#E8B04A; --bad:#E5634F;
  --r-lg:26px; --r-md:16px; --r-sm:11px;
}

/* ---------- tipografi */
.stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-icons):not(svg *){ font-family:'Instrument Sans', system-ui, sans-serif; }
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded{ font-family:'Material Symbols Rounded' !important; letter-spacing:normal !important; }
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp .serif,.stApp .kpi .v,.stApp .verdict .t,.stApp .brand .nm,.stApp .tip .n,.stApp .viz-title,.stApp .step .n,.stApp .fgrid div{
  font-family:'Newsreader', Georgia, serif !important; letter-spacing:-.015em; color:var(--ink); }
.stApp svg text{ font-family:'Instrument Sans', sans-serif; }
[data-testid="stColumn"]{ min-width:0; }
.stApp [data-testid="stMarkdownContainer"] p{ margin-bottom:.4rem; line-height:1.6; }
h4{ font-weight:500 !important; font-size:1.35rem !important; }

/* ---------- latar: kedalaman + butiran halus */
.stApp{
  color:var(--ink);
  background:
    radial-gradient(1100px 620px at 88% -12%, rgba(79,208,164,.17), transparent 62%),
    radial-gradient(800px 600px at -8% 30%, rgba(207,165,91,.075), transparent 62%),
    radial-gradient(900px 500px at 50% 120%, rgba(44,154,118,.10), transparent 65%),
    var(--bg);
  background-attachment:fixed;
}
.stApp::before{
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.5; mix-blend-mode:overlay;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .07 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
}
.block-container, [data-testid="stMainBlockContainer"]{ position:relative; z-index:1; padding-top:1.2rem; padding-bottom:4rem;
  max-width:100% !important; padding-left:clamp(1rem,3.2vw,3.5rem) !important; padding-right:clamp(1rem,3.2vw,3.5rem) !important; }
footer, #MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"]{ visibility:hidden; height:0; }
header[data-testid="stHeader"]{ background:transparent; }
::selection{ background:var(--jade); color:#04100C; }
::-webkit-scrollbar{ width:10px; height:10px; } ::-webkit-scrollbar-thumb{ background:rgba(226,220,200,.14); border-radius:99px; }
:focus-visible{ outline:2px solid var(--jade) !important; outline-offset:2px; }
hr{ border-color:var(--line) !important; }

/* ---------- sidebar */
[data-testid="stSidebar"]{ background:linear-gradient(180deg,#071410 0%,#050D0A 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container{ padding-top:1rem; }
.brand{ display:flex; align-items:center; gap:10px; margin-bottom:6px; }
.brand .logo{ width:34px; height:34px; border-radius:11px; display:grid; place-items:center; color:#04100C; font-size:18px;
  background:linear-gradient(140deg,var(--jade),#B7D98B 60%,var(--gold));
  box-shadow:0 8px 24px -8px rgba(79,208,164,.6), inset 0 1px 0 rgba(255,255,255,.5); }
.brand .nm{ font-size:1.4rem; font-weight:600; }
.eyebrow{ font-size:.82rem; letter-spacing:.01em; color:var(--gold); font-weight:600; display:inline-flex; align-items:center; gap:10px; }
.eyebrow::before{ content:""; width:22px; height:1px; background:var(--gold); opacity:.7; }
.tip{ display:flex; gap:12px; padding:9px 0; border-bottom:1px dashed var(--line); }
.tip:last-child{ border:0; }
.tip .n{ font-style:italic; color:var(--gold); font-size:.95rem; min-width:22px; }
.tip b{ display:block; font-size:.9rem; } .tip span{ font-size:.82rem; color:var(--mute); line-height:1.4; }

/* ---------- hero: satu momen gerak (garis pindai sekali jalan) */
.hero{ position:relative; overflow:hidden; border-radius:32px; padding:58px 60px; margin-bottom:22px;
  border:1px solid var(--line2);
  background:
    radial-gradient(640px 320px at 92% 0%, rgba(79,208,164,.30), transparent 65%),
    radial-gradient(420px 260px at 0% 100%, rgba(207,165,91,.10), transparent 70%),
    linear-gradient(140deg,#0D241C 0%,#091812 55%,#06100C 100%);
  box-shadow:0 40px 80px -40px rgba(0,0,0,.8), inset 0 1px 0 rgba(255,255,255,.07); }
.hero::before{ content:""; position:absolute; inset:0; z-index:0; pointer-events:none;
  background:repeating-linear-gradient(90deg, rgba(226,220,200,.035) 0 1px, transparent 1px 64px); }
.hero::after{ content:""; position:absolute; top:0; bottom:0; width:2px; left:-4%; z-index:2; pointer-events:none;
  background:linear-gradient(180deg,transparent,var(--jade),transparent); box-shadow:0 0 40px 10px rgba(79,208,164,.28); opacity:0; }
.hero > *{ position:relative; z-index:1; }
.hero .leaf{ position:absolute; z-index:0; right:-30px; top:-50px; width:460px; color:var(--jade); opacity:.26; transform:rotate(12deg); pointer-events:none; }
.hero h1{ font-size:clamp(2.5rem,5.2vw,4.3rem); line-height:1.02; margin:10px 0 14px 0; padding:0; font-weight:500; letter-spacing:-.03em; }
.hero h1 em{ font-style:italic; color:inherit; font-weight:400; }
.hero p{ position:relative; margin:0; max-width:540px; color:#BCCBC3; font-size:1.05rem; line-height:1.65; }
.chips{ display:flex; gap:8px; flex-wrap:wrap; margin-top:26px; position:relative; }
.chip{ border:1px solid var(--line2); background:rgba(255,255,255,.035); backdrop-filter:blur(6px); color:var(--mute);
  border-radius:999px; padding:6px 14px; font-size:.8rem; }
.chip b{ color:var(--gold); font-weight:600; margin-left:4px; }

/* ---------- visualisasi tambahan */
.viz{ border:1px solid var(--line); background:linear-gradient(160deg,rgba(255,255,255,.05),rgba(255,255,255,.015)); border-radius:var(--r-lg);
  padding:20px 22px; height:100%; box-shadow:0 18px 40px -28px rgba(0,0,0,.9); }
@media (min-width:1100px){ .viz{ min-height:404px; } }
.viz-title{ font-size:1.1rem; font-weight:500; margin:0 0 2px 0; }
.viz-sub{ font-size:.8rem; color:var(--mute); margin-bottom:10px; line-height:1.4; }
.viz svg{ width:100%; height:auto; display:block; max-height:300px; }
.fgrid{ display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
.fgrid div{ height:92px; border-radius:10px; display:flex; flex-direction:column; align-items:center; justify-content:center;
  border:1px solid var(--line); font-size:1.15rem; font-weight:500; font-variant-numeric:tabular-nums; }
.fgrid div small{ font-family:'Instrument Sans',sans-serif; font-size:.62rem; color:var(--mute); font-weight:500; letter-spacing:.04em; }
.meter{ margin-top:14px; }
.meter .row{ display:flex; justify-content:space-between; align-items:baseline; font-size:.82rem; color:#CBD7D0; }
.meter .row b{ font-family:'Newsreader',serif; font-size:1.05rem; font-weight:500; color:var(--ink); }
.meter .bar{ height:7px; border-radius:7px; background:rgba(255,255,255,.07); margin-top:7px; overflow:hidden; }
.meter .bar i{ display:block; height:100%; border-radius:7px; background:linear-gradient(90deg,var(--jade),var(--gold)); }
.steps{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:16px; }
.step{ border:1px solid var(--line); background:linear-gradient(160deg,rgba(255,255,255,.05),rgba(255,255,255,.015)); border-radius:var(--r-lg); padding:20px 22px; }
.step .n{ color:var(--gold); font-size:1.8rem; line-height:1; font-style:italic; }
.step b{ display:block; margin:10px 0 4px; } .step span{ font-size:.85rem; color:var(--mute); line-height:1.5; }
.legend-dots{ display:flex; flex-wrap:wrap; gap:6px 14px; margin-top:12px; font-size:.82rem; color:var(--mute); }
.legend-dots i{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
@media (max-width:760px){ .steps{ grid-template-columns:1fr; } }

/* ---------- kartu & KPI */
.card{ border:1px solid var(--line); background:linear-gradient(160deg,rgba(255,255,255,.05),rgba(255,255,255,.015)); border-radius:var(--r-lg);
  padding:22px 24px; backdrop-filter:blur(8px); box-shadow:0 18px 40px -28px rgba(0,0,0,.9); }
.card h4{ margin:0 0 8px 0 !important; }
.card.empty{ text-align:center; padding:46px 24px; border:1px dashed var(--line2);
  background:radial-gradient(500px 200px at 50% 0%,rgba(79,208,164,.08),transparent 70%),var(--panel); }
.card.empty .ic{ width:64px; margin:0 auto 14px; color:var(--jade); opacity:.8; }
.card.empty p{ color:var(--mute); max-width:520px; margin:6px auto 0; line-height:1.6; }
.kpi{ position:relative; min-width:0; border:1px solid var(--line); border-radius:var(--r-md); padding:18px 20px 16px 22px; height:100%;
  background:linear-gradient(160deg,rgba(255,255,255,.05),rgba(255,255,255,.015)); box-shadow:0 18px 40px -28px rgba(0,0,0,.9); }
.kpi::before{ content:""; position:absolute; left:0; top:18px; bottom:18px; width:2px; border-radius:2px; background:linear-gradient(var(--gold),transparent); }
.kpi .v{ font-size:clamp(1.25rem,2.2vw,1.8rem); font-weight:500; line-height:1.15; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
.kpi .l{ font-size:.78rem; color:var(--mute); margin-top:6px; letter-spacing:.01em; line-height:1.35; }

/* ---------- verdict: label spesimen dengan sudut siku */
.verdict{ display:flex; gap:24px; align-items:center; justify-content:space-between; border-radius:var(--r-lg); padding:30px 36px;
  border:1px solid var(--line2); margin:6px 0 16px 0; flex-wrap:wrap; position:relative; overflow:hidden;
  box-shadow:0 30px 60px -36px rgba(0,0,0,.9), inset 0 1px 0 rgba(255,255,255,.06); }
.verdict::before,.verdict::after{ content:""; position:absolute; width:18px; height:18px; border:1.5px solid var(--gold); opacity:.8; pointer-events:none; }
.verdict::before{ top:12px; left:12px; border-right:0; border-bottom:0; border-top-left-radius:6px; }
.verdict::after{ bottom:12px; right:12px; border-left:0; border-top:0; border-bottom-right-radius:6px; }
.verdict .left{ display:flex; gap:20px; align-items:center; }
.verdict .mark{ width:56px; height:56px; border-radius:50%; display:grid; place-items:center; color:#04100C; font-weight:800;
  font-size:1.5rem; flex:none; box-shadow:0 0 0 7px rgba(255,255,255,.04), 0 0 0 14px rgba(255,255,255,.02), 0 14px 34px -8px currentColor; }
.verdict .k{ font-size:.85rem; letter-spacing:.02em; opacity:.9; font-weight:600; }
.verdict .t{ font-weight:500; font-size:2.25rem; line-height:1.1; margin-top:2px; }
.verdict .s{ color:#BCCBC3; max-width:480px; margin-top:6px; line-height:1.5; }
.verdict svg{ width:200px; height:auto; display:block; }

/* ---------- bar probabilitas */
.bars{ display:flex; flex-direction:column; gap:12px; }
.bar .row{ display:flex; justify-content:space-between; font-size:.92rem; color:var(--mute); }
.bar .row .p{ font-variant-numeric:tabular-nums; }
.bar .track{ position:relative; height:10px; border-radius:99px; background:rgba(255,255,255,.06); margin-top:6px; box-shadow:inset 0 1px 2px rgba(0,0,0,.5); }
.bar .fill{ height:100%; border-radius:99px; background:linear-gradient(90deg,rgba(226,220,200,.18),rgba(226,220,200,.34)); }
.bar.top .fill{ background:linear-gradient(90deg,var(--jade2),var(--jade) 70%,#B9F0D8); box-shadow:0 0 18px rgba(79,208,164,.5); }
.bar.top .row{ color:var(--ink); font-weight:700; }
.bars .thr{ position:absolute; top:-4px; bottom:-4px; width:2px; background:var(--gold); border-radius:2px; box-shadow:0 0 8px var(--gold); }

.note{ display:flex; gap:12px; align-items:flex-start; padding:11px 14px; border-radius:var(--r-sm); font-size:.9rem; margin-bottom:8px;
  border:1px solid var(--line); background:rgba(255,255,255,.03); color:#CBD7D0; line-height:1.45; }
.note .d{ width:8px; height:8px; border-radius:50%; margin-top:7px; flex:none; }
.note.ok .d{ background:var(--jade); box-shadow:0 0 8px var(--jade); }
.note.warn .d{ background:var(--warn); box-shadow:0 0 8px var(--warn); }
.note.bad .d{ background:var(--bad); box-shadow:0 0 8px var(--bad); }
.small{ font-size:.85rem; color:var(--mute); }
.legend{ margin-top:10px; font-size:.78rem; color:var(--mute); display:flex; align-items:center; gap:8px; }
.legend i{ width:14px; height:2px; background:var(--gold); display:inline-block; }
.section-h{ display:flex; align-items:baseline; justify-content:space-between; margin:18px 0 8px; }
.section-h .eyebrow{ margin-bottom:2px; }

/* ---------- tab: navigasi garis bawah, selebar konten */
.stTabs [role="tablist"]{ display:flex; width:100%; gap:0; padding:0; background:transparent !important; border:0 !important;
  border-bottom:1px solid var(--line2) !important; border-radius:0; overflow-x:auto; scrollbar-width:none; }
.stTabs [role="tablist"]::-webkit-scrollbar{ display:none; }
.stTabs [data-baseweb="tab-list"] > :not([role="tab"]){ display:none !important; }
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none !important; width:0 !important; height:0 !important; opacity:0 !important; }
.stTabs [role="tab"]{ position:relative; flex:1 1 0; min-width:max-content; height:56px; padding:0 22px; margin:0; border-radius:14px 14px 0 0;
  background:transparent !important; border:0 !important; justify-content:center; transition:background .25s; }
.stTabs [role="tab"] p, .stTabs [role="tab"] div, .stTabs [role="tab"] span{
  color:var(--mute) !important; font-weight:600; font-size:.97rem; letter-spacing:.01em; margin:0; transition:color .25s; }
.stTabs [role="tab"]:hover{ background:rgba(255,255,255,.035) !important; }
.stTabs [role="tab"]:hover p{ color:var(--ink) !important; }
.stTabs [role="tab"]::after{ content:""; position:absolute; left:18%; right:18%; bottom:-1px; height:3px; border-radius:3px 3px 0 0;
  background:linear-gradient(90deg,var(--jade),var(--gold)); transform:scaleX(0); transition:transform .3s cubic-bezier(.2,.8,.2,1); }
.stTabs [role="tab"][aria-selected="true"]{ background:linear-gradient(180deg,rgba(79,208,164,.10),rgba(79,208,164,0)) !important; }
.stTabs [role="tab"][aria-selected="true"]::after{ transform:scaleX(1); box-shadow:0 0 18px rgba(79,208,164,.55); }
.stTabs [role="tab"][aria-selected="true"] p, .stTabs [role="tab"][aria-selected="true"] div,
.stTabs [role="tab"][aria-selected="true"] span{ color:var(--ink) !important; }
.stTabs [data-baseweb="tab-panel"]{ padding-top:22px; }
@media (max-width:760px){ .stTabs [role="tab"]{ flex:0 0 auto; padding:0 16px; height:50px; } }

/* ---------- footer */
.site-footer{ margin-top:64px; padding:30px 0 10px; border-top:1px solid var(--line2); display:grid; grid-template-columns:1.4fr 1fr 1fr; gap:28px; align-items:start; }
.site-footer .fb{ display:flex; align-items:center; gap:12px; }
.site-footer .fb .logo{ width:34px; height:34px; border-radius:11px; display:grid; place-items:center; font-size:17px; color:#04100C;
  background:linear-gradient(140deg,var(--jade),#B7D98B 60%,var(--gold)); }
.site-footer .fb b{ font-family:'Newsreader',serif; font-size:1.25rem; font-weight:600; color:var(--ink); }
.site-footer p{ color:var(--mute); font-size:.84rem; line-height:1.7; margin:10px 0 0; max-width:42ch; }
.site-footer h6{ margin:0 0 10px; font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; color:var(--gold); font-weight:600; }
.site-footer li{ margin:0 !important; padding:0 !important; }
.site-footer ul{ list-style:none !important; margin:0 !important; padding:0 !important; display:grid; gap:7px; font-size:.86rem; color:#B9C8C0; }
.footer-bottom{ margin-top:22px; padding:16px 0 4px; border-top:1px solid var(--line); display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
  font-size:.78rem; color:var(--mute); }
@media (max-width:900px){ .site-footer{ grid-template-columns:1fr; gap:20px; margin-top:44px; } }

/* ---------- widget */
div.stButton > button, div.stDownloadButton > button{ border-radius:var(--r-sm); font-weight:600; border:1px solid var(--line2);
  background:var(--panel2); color:var(--ink); padding:.55rem 1.1rem; transition:all .18s ease; }
div.stButton > button:hover, div.stDownloadButton > button:hover{ border-color:var(--gold); color:var(--gold); box-shadow:0 10px 24px -14px var(--gold); }
div.stButton > button[kind="primary"]{ background:linear-gradient(140deg,var(--jade),var(--jade2)); border:0; color:#04100C; box-shadow:0 12px 28px -12px var(--jade); }
div.stButton > button[kind="primary"]:hover{ color:#04100C; filter:brightness(1.1); }
div.stDownloadButton > button{ background:linear-gradient(160deg,rgba(207,165,91,.14),rgba(207,165,91,.04)); border-color:rgba(207,165,91,.4); }
[data-testid="stFileUploaderDropzone"]{ border-radius:var(--r-lg); border:1.5px dashed rgba(79,208,164,.55); padding:34px; transition:background .25s,border-color .25s;
  background:radial-gradient(500px 160px at 50% 0%,rgba(79,208,164,.10),transparent 70%),rgba(79,208,164,.035); }
[data-testid="stFileUploaderDropzone"]:hover{ border-color:var(--jade); background:radial-gradient(500px 160px at 50% 0%,rgba(79,208,164,.18),transparent 70%),rgba(79,208,164,.06); }
[data-testid="stExpander"]{ border:1px solid var(--line) !important; border-radius:var(--r-md) !important; overflow:hidden;
  background:linear-gradient(160deg,rgba(255,255,255,.04),rgba(255,255,255,.012)); }
[data-testid="stExpander"] summary{ font-weight:600; }
[data-testid="stImage"] img{ border-radius:20px; border:1px solid var(--line); box-shadow:0 24px 50px -30px #000; }
[data-testid="stDataFrame"]{ border:1px solid var(--line); border-radius:14px; overflow:hidden; }
[data-testid="stVerticalBlockBorderWrapper"]{ border-radius:20px; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div{ background:rgba(255,255,255,.04) !important; border-radius:var(--r-sm) !important; border-color:var(--line2) !important; }
[data-baseweb="slider"] [role="slider"]{ background:var(--jade) !important; box-shadow:0 0 0 5px rgba(79,208,164,.2); }
div[role="radiogroup"] label{ background:rgba(255,255,255,.03); border:1px solid var(--line); border-radius:999px; padding:4px 16px; transition:border-color .2s; }
div[role="radiogroup"] label:hover{ border-color:var(--jade); }
[data-testid="stCaptionContainer"]{ color:var(--mute); }

/* ---------- tabel hasil */
.rt{ width:100%; border-collapse:collapse; font-size:.92rem; }
.rt th{ text-align:left; color:var(--gold); font-weight:600; padding:.65rem .7rem; border-bottom:1px solid var(--line2); }
.rt td{ padding:.7rem; border-bottom:1px solid var(--line); color:#CBD7D0; vertical-align:top; line-height:1.45; }
.tg{ border-radius:999px; padding:.15rem .7rem; font-size:.78rem; font-weight:600; white-space:nowrap; }
.tg.ok{ background:rgba(79,208,164,.16); color:#7FE3BE; } .tg.no{ background:rgba(232,176,74,.16); color:#EDC26F; }
/* ---------- gerak: hanya hero, dan hanya bila pengguna mengizinkan */
@media (prefers-reduced-motion: no-preference){
  .hero::after{ animation:scan 2.8s .3s cubic-bezier(.5,0,.2,1) 1 forwards; }
  @keyframes scan{ 0%{ left:-4%; opacity:0; } 12%{ opacity:1; } 88%{ opacity:1; } 100%{ left:104%; opacity:0; } }
  .bar .fill{ transition:width .7s cubic-bezier(.2,.7,.2,1); }
}
@media (max-width:900px){ .hero{ padding:36px 26px; border-radius:24px; } .hero .leaf{ width:280px; right:-70px; opacity:.16; } }
@media (max-width:760px){ .hero h1{ font-size:2.4rem; } .verdict{ padding:24px 22px; } .verdict .t{ font-size:1.6rem; } .verdict svg{ width:150px; } .stTabs [data-baseweb="tab"]{ padding:0 16px; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================ utilitas
def esc(x) -> str:
    return html.escape(str(x))


def show_image(img, caption=None) -> None:
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


def show_df(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def data_uri(img: Image.Image | np.ndarray, fmt: str = "PNG", max_side: int | None = None) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    if max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format=fmt, **({"quality": 82} if fmt == "JPEG" else {}))
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def file_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


def load_display(data: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def validate_image(data: bytes) -> str | None:
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return f"Ukuran file melebihi {MAX_UPLOAD_MB} MB."
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return "File bukan citra yang valid. Pilih JPG, PNG, WEBP, atau BMP."
    return None


def softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max())
    return e / e.sum()


# ======================================================= model & analisis
@st.cache_resource(show_spinner="Memuat model…")
def load_predictor(model_dir: str) -> TeaLeafPredictor:
    return TeaLeafPredictor(Path(model_dir))


@st.cache_resource
def get_lock() -> threading.Lock:
    # Grad-CAM memasang hook pada model bersama, jadi inferensi diserialkan.
    return threading.Lock()


@st.cache_data(show_spinner=False, max_entries=24)
def analyze(data: bytes, model_dir: str) -> dict:
    """Prediksi + peta Grad-CAM mentah (agar opasitas/colormap bisa diatur di UI)."""
    p, t0 = load_predictor(model_dir), time.perf_counter()
    with get_lock():
        try:
            pil = p._load_image(data).resize((p.image_size, p.image_size))
            tensor = p.transform(pil).unsqueeze(0).to(p.device)
            cam, logits = p._gradcam(tensor)
            probs = softmax(logits.detach().cpu().numpy()[0].astype(np.float64))
            out = {"probs": probs.tolist(), "cam": np.asarray(cam, dtype=np.float32), "base": np.asarray(pil), "fixed": None}
        except Exception:  # cadangan: pakai API publik inference.py
            res = p.predict(data, with_gradcam=True)
            pil = p._load_image(data).resize((p.image_size, p.image_size))
            out = {"probs": [res["probabilities"][n] for n in p.class_names], "cam": None,
                   "base": np.asarray(pil), "fixed": res.get("gradcam_overlay")}
    out["ms"] = (time.perf_counter() - t0) * 1000
    return out


@st.cache_data(show_spinner=False, max_entries=300)
def fast_probs(data: bytes, model_dir: str) -> list[float]:
    p = load_predictor(model_dir)
    with get_lock():
        res = p.predict(data, with_gradcam=False)
    return [res["probabilities"][n] for n in p.class_names]


def decide(probs, threshold: float) -> dict:
    p = P
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs)
    i, j = int(order[0]), int(order[1])
    conf = float(probs[i])
    if i == p.non_tea_index:
        status = "rejected_non_tea"
    elif conf < threshold:
        status = "uncertain"
    else:
        status = "accepted"
    entropy = float(-(probs * np.log(probs + 1e-12)).sum() / math.log(len(probs)))
    return {"status": status, "idx": i, "label": p.class_names[i], "conf": conf,
            "second": p.class_names[j], "margin": conf - float(probs[j]), "entropy": entropy}


# ----------------------------------------------------------- Grad-CAM
def _jet(x):
    return np.stack([np.clip(1.5 - np.abs(4 * x - 3), 0, 1), np.clip(1.5 - np.abs(4 * x - 2), 0, 1),
                     np.clip(1.5 - np.abs(4 * x - 1), 0, 1)], -1)


def _hot(x):
    return np.stack([np.clip(3 * x, 0, 1), np.clip(3 * x - 1, 0, 1), np.clip(3 * x - 2, 0, 1)], -1)


def _teal(x):
    return np.stack([np.clip(2 * x - .2, 0, 1), np.clip(.35 + .65 * x, 0, 1), np.clip(.9 - .8 * x, 0, 1)], -1)


COLORMAPS = {"Jet": _jet, "Hot": _hot, "Teal–kuning": _teal}


def render_cam(base: np.ndarray, cam: np.ndarray, alpha: float, cutoff: float, cmap: str) -> tuple[np.ndarray, np.ndarray]:
    heat = COLORMAPS[cmap](cam)
    weight = alpha * (cam >= cutoff)[..., None]
    overlay = (1 - weight) * (base / 255.0) + weight * heat
    return (np.clip(overlay, 0, 1) * 255).astype(np.uint8), (np.clip(heat, 0, 1) * 255).astype(np.uint8)


def attention_stats(cam: np.ndarray) -> dict:
    n = cam.shape[0]
    m = int(n * 0.15)
    edge = np.ones_like(cam, dtype=bool)
    edge[m:n - m, m:n - m] = False
    total = float(cam.sum()) + 1e-8
    ys, xs = np.mgrid[0:n, 0:n]
    return {"edge_share": float(cam[edge].sum() / total), "focus_area": float((cam > 0.6).mean()),
            "cx": float((cam * xs).sum() / total / n), "cy": float((cam * ys).sum() / total / n)}


# ------------------------------------------------------ kualitas foto
def image_quality(img: Image.Image) -> list[tuple[str, str]]:
    notes: list[tuple[str, str]] = []
    w, h = img.size
    small = img.copy()
    small.thumbnail((512, 512))
    g = np.asarray(small.convert("L"), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    sharp, bright, contrast = float(lap.var()), float(g.mean()), float(g.std())
    rgb = np.asarray(small, dtype=np.float32)
    green = float(((rgb[..., 1] > rgb[..., 0] * 1.05) & (rgb[..., 1] > rgb[..., 2] * 1.05)).mean())

    notes.append(("bad", f"Resolusi rendah ({w}×{h}). Disarankan sisi terpendek ≥ 224 px.") if min(w, h) < 224
                 else ("ok", f"Resolusi memadai ({w}×{h})."))
    notes.append(("warn", f"Foto tampak buram (indeks ketajaman {sharp:.0f}). Fokuskan ulang.") if sharp < 40
                 else ("ok", f"Ketajaman baik (indeks {sharp:.0f})."))
    if bright < 45:
        notes.append(("warn", "Foto terlalu gelap. Tambah cahaya."))
    elif bright > 215:
        notes.append(("warn", "Foto terlalu terang atau silau."))
    else:
        notes.append(("ok", f"Pencahayaan cukup (rata-rata {bright:.0f}/255)."))
    if contrast < 25:
        notes.append(("warn", "Kontras rendah; bercak mungkin sulit dibedakan."))
    if green < 0.08:
        notes.append(("warn", f"Hanya {green * 100:.0f}% piksel kehijauan. Pastikan daun memenuhi bingkai."))
    return notes


# --------------------------------------------------- komponen tampilan
def gauge_svg(conf: float, thr: float, color: str) -> str:
    r, cx, cy = 70, 100, 92
    length = math.pi * r
    off = length * (1 - max(0.0, min(conf, 1.0)))
    ang = math.pi * thr
    x0, y0 = cx - (r - 11) * math.cos(ang), cy - (r - 11) * math.sin(ang)
    x1, y1 = cx - (r + 11) * math.cos(ang), cy - (r + 11) * math.sin(ang)
    arc = f"M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}"
    return (
        f'<svg viewBox="0 0 200 118" role="img" aria-label="Confidence {conf * 100:.0f} persen, ambang {thr * 100:.0f} persen">'
        f'<path d="{arc}" fill="none" stroke="rgba(255,255,255,.09)" stroke-width="12" stroke-linecap="round"/>'
        f'<path d="{arc}" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round" '
        f'stroke-dasharray="{length:.1f}" stroke-dashoffset="{off:.1f}" style="filter:drop-shadow(0 0 6px {color}88)"/>'
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#CFA55B" stroke-width="3" stroke-linecap="round"/>'
        f'<text x="{cx}" y="{cy - 10}" text-anchor="middle" font-size="34" font-weight="500" fill="#F1ECDD" '
        f'style="font-family:Newsreader,Georgia,serif">{conf * 100:.0f}%</text>'
        f'<text x="{cx}" y="{cy + 10}" text-anchor="middle" font-size="10" fill="#98ABA2" letter-spacing="1">'
        f'Ambang {thr * 100:.0f}%</text></svg>'
    )


def verdict_html(d: dict, thr: float) -> str:
    meta = STATUS[d["status"]]
    c = meta["color"]
    label = LABELS.get(d["label"], d["label"])
    title = meta["title"] if d["status"] == "rejected_non_tea" else label
    kicker = meta["title"]
    if d["status"] == "uncertain":
        title = f"Terdekat: {label}"
    return (
        f'<div class="verdict" style="background:radial-gradient(500px 200px at 0% 0%,{c}30,transparent 70%),rgba(255,255,255,.03);border-color:{c}55">'
        f'<div class="left"><div class="mark" style="background:{c};color:#04100C">{meta["mark"]}</div>'
        f'<div><div class="k" style="color:{c}">{esc(kicker)}</div><div class="t">{esc(title)}</div>'
        f'<div class="s">{esc(meta["text"])}</div></div></div>'
        f'{gauge_svg(d["conf"], thr, c)}</div>'
    )


def bars_html(probs, thr: float) -> str:
    names = P.class_names
    order = np.argsort(-np.asarray(probs))
    rows = []
    for rank, i in enumerate(order):
        pct = probs[i] * 100
        marker = f'<div class="thr" style="left:{thr * 100:.1f}%"></div>' if rank == 0 else ""
        rows.append(
            f'<div class="bar {"top" if rank == 0 else ""}"><div class="row"><span>{esc(LABELS.get(names[i], names[i]))}</span>'
            f'<span class="p">{pct:.1f}%</span></div><div class="track"><div class="fill" style="width:{pct:.1f}%"></div>{marker}</div></div>'
        )
    return '<div class="bars">' + "".join(rows) + '</div><div class="legend"><i></i>Ambang keputusan</div>'


SHORT = {"algal_spot": "Alga", "brown_blight": "H. cokelat", "gray_blight": "H. abu", "healthy": "Sehat",
         "helopeltis": "Helopeltis", "red_spot": "B. merah", "non_tea": "Non-teh"}
PALETTE = ["#4FD0A4", "#CFA55B", "#6FA8DC", "#E5634F", "#B58CE0", "#E39A5B", "#8A9A92"]


def radar_svg(probs, names, top_idx: int) -> str:
    n, cx, cy, R = len(names), 170, 150, 96
    ang = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
    pt = lambda a, r: (cx + r * math.cos(a), cy + r * math.sin(a))  # noqa: E731
    rings = "".join(
        '<polygon points="' + " ".join(f"{pt(a, R * f)[0]:.1f},{pt(a, R * f)[1]:.1f}" for a in ang) +
        f'" fill="none" stroke="rgba(237,232,218,{.16 if f == 1 else .08})" stroke-width="1"/>' for f in (.25, .5, .75, 1))
    spokes = "".join(f'<line x1="{cx}" y1="{cy}" x2="{pt(a, R)[0]:.1f}" y2="{pt(a, R)[1]:.1f}" stroke="rgba(237,232,218,.08)"/>' for a in ang)
    poly = " ".join(f"{pt(a, R * max(0.02, float(probs[i])))[0]:.1f},{pt(a, R * max(0.02, float(probs[i])))[1]:.1f}" for i, a in enumerate(ang))
    dots = "".join(
        f'<circle cx="{pt(a, R * max(0.02, float(probs[i])))[0]:.1f}" cy="{pt(a, R * max(0.02, float(probs[i])))[1]:.1f}" '
        f'r="{5 if i == top_idx else 3}" fill="{"#CFA55B" if i == top_idx else "#4FD0A4"}"/>' for i, a in enumerate(ang))
    labels = ""
    for i, a in enumerate(ang):
        x, y = pt(a, R + 18)
        c = math.cos(a)
        anchor = "middle" if abs(c) < .25 else ("start" if c > 0 else "end")
        hi = i == top_idx
        labels += (f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" font-size="11" '
                   f'fill="{"#F1ECDD" if hi else "#98ABA2"}" font-weight="{700 if hi else 500}">'
                   f'{esc(SHORT.get(names[i], names[i]))}</text>')
    return (f'<svg viewBox="0 0 340 300" role="img" aria-label="Radar probabilitas kelas">{rings}{spokes}'
            f'<polygon points="{poly}" fill="rgba(79,208,164,.28)" stroke="#4FD0A4" stroke-width="2" stroke-linejoin="round"/>{dots}{labels}</svg>')


def focus_grid_html(cam: np.ndarray) -> str:
    n = cam.shape[0]
    t = n // 3
    cells = np.array([[cam[r * t:(r + 1) * t, c * t:(c + 1) * t].sum() for c in range(3)] for r in range(3)])
    share = cells / (cells.sum() + 1e-8)
    mx = share.max() + 1e-8
    names = [["kiri atas", "atas", "kanan atas"], ["kiri", "tengah", "kanan"], ["kiri bawah", "bawah", "kanan bawah"]]
    out = ""
    for r in range(3):
        for c in range(3):
            a = .08 + .62 * share[r, c] / mx
            out += (f'<div style="background:rgba(79,208,164,{a:.2f});border-color:rgba(79,208,164,{min(1, a + .2):.2f})">'
                    f'{share[r, c] * 100:.0f}%<small>{names[r][c]}</small></div>')
    return f'<div class="fgrid">{out}</div>'


def attention_card_html(cam: np.ndarray) -> str:
    """Ringkasan perhatian: posisi pusat perhatian pada bingkai foto + dua meter."""
    st_ = attention_stats(cam)
    cx, cy = 10 + 180 * st_["cx"], 10 + 120 * st_["cy"]
    grid = "".join(f'<line x1="{10 + 60 * k}" y1="10" x2="{10 + 60 * k}" y2="130" stroke="rgba(237,232,218,.07)"/>' for k in (1, 2))
    grid += "".join(f'<line x1="10" y1="{10 + 40 * k}" x2="190" y2="{10 + 40 * k}" stroke="rgba(237,232,218,.07)"/>' for k in (1, 2))
    svg = (f'<svg viewBox="0 0 200 140" role="img" aria-label="Pusat perhatian model" style="max-height:150px">'
           f'<rect x="10" y="10" width="180" height="120" rx="10" fill="rgba(255,255,255,.025)" stroke="rgba(237,232,218,.16)"/>{grid}'
           f'<line x1="{cx:.1f}" y1="10" x2="{cx:.1f}" y2="130" stroke="rgba(207,165,91,.35)" stroke-dasharray="3 3"/>'
           f'<line x1="10" y1="{cy:.1f}" x2="190" y2="{cy:.1f}" stroke="rgba(207,165,91,.35)" stroke-dasharray="3 3"/>'
           f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="14" fill="rgba(79,208,164,.18)"/><circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#CFA55B"/></svg>')

    def meter(label: str, v: float) -> str:
        return (f'<div class="meter"><div class="row"><span>{label}</span><b>{v * 100:.0f}%</b></div>'
                f'<div class="bar"><i style="width:{max(2, min(100, v * 100)):.0f}%"></i></div></div>')

    return svg + meter("Area aktivasi tinggi", st_["focus_area"]) + meter("Porsi perhatian di tepi bingkai", st_["edge_share"])


def donut_svg(parts: list[tuple[float, str]], big: str, small: str) -> str:
    r, circ, total = 44, 2 * math.pi * 44, sum(v for v, _ in parts) or 1
    segs, off = "", 0.0
    for v, col in parts:
        ln = circ * v / total
        if ln > 0:
            segs += (f'<circle cx="60" cy="60" r="{r}" fill="none" stroke="{col}" stroke-width="13" '
                     f'stroke-dasharray="{max(ln - 2, 0.1):.1f} {circ:.1f}" stroke-dashoffset="{-off:.1f}" transform="rotate(-90 60 60)"/>')
        off += ln
    return (f'<svg viewBox="0 0 120 120" style="max-width:190px;margin:0 auto" role="img">'
            f'<circle cx="60" cy="60" r="{r}" fill="none" stroke="rgba(255,255,255,.06)" stroke-width="13"/>{segs}'
            f'<text x="60" y="62" text-anchor="middle" font-size="22" font-weight="500" fill="#F1ECDD" style="font-family:Newsreader,Georgia,serif">{esc(big)}</text>'
            f'<text x="60" y="76" text-anchor="middle" font-size="7" fill="#98ABA2" letter-spacing=".6">{esc(small)}</text></svg>')


def viz_card(title: str, sub: str, body: str) -> str:
    return f'<div class="viz"><div class="viz-title">{esc(title)}</div><div class="viz-sub">{esc(sub)}</div>{body}</div>'


def kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div></div>'


def section(eyebrow: str, title: str) -> None:
    st.markdown(f'<div class="section-h"><div><div class="eyebrow">{esc(eyebrow)}</div><h4 style="margin:0">{esc(title)}</h4></div></div>',
                unsafe_allow_html=True)


def empty_card(title: str, text: str) -> None:
    st.markdown(f'<div class="card empty"><div class="ic">{LEAF_SVG}</div><h4>{esc(title)}</h4><p>{esc(text)}</p></div>',
                unsafe_allow_html=True)


def knowledge_panel(label: str) -> None:
    k = KNOWLEDGE.get(label)
    if not k:
        return
    st.markdown(f"**{k['name']}**")
    st.caption(f"Penyebab: {k['cause']}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ciri pada daun**")
        st.markdown("\n".join(f"- {s}" for s in k["signs"]))
        if k["conditions"]:
            st.markdown("**Kondisi pendukung**")
            st.markdown("\n".join(f"- {s}" for s in k["conditions"]))
    with c2:
        st.markdown("**Langkah umum**")
        st.markdown("\n".join(f"- {s}" for s in k["actions"]))
    st.caption("Ringkasan umum untuk orientasi, bukan rekomendasi pengendalian. Konfirmasi dengan penyuluh atau ahli perkebunan.")


def log_history(name: str, h: str, data: bytes | None, probs, d: dict, thr: float, thumb: str | None = None) -> None:
    """Satu foto = satu entri; menggeser ambang hanya memperbarui status entri yang sama."""
    hist = st.session_state.setdefault("history", [])
    for e in hist:
        if e["hash"] == h:
            e.update(label=d["label"], status=d["status"], conf=d["conf"], threshold=thr)
            return
    names = P.class_names
    hist.insert(0, {
        "hash": h, "time": datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "file": name,
        "label": d["label"], "status": d["status"], "conf": d["conf"], "threshold": thr,
        "thumb": thumb or data_uri(load_display(data), "JPEG", 96), "probs": {n: float(probs[i]) for i, n in enumerate(names)},
    })
    del hist[MAX_HISTORY:]


def build_report(name: str, d: dict, probs, thr: float, orig_uri: str, cam_uri: str | None, quality, model: str) -> str:
    names = P.class_names
    meta = STATUS[d["status"]]
    rows = "".join(
        f"<tr><td>{esc(LABELS.get(names[i], names[i]))}</td><td style='text-align:right'>{probs[i] * 100:.1f}%</td></tr>"
        for i in np.argsort(-np.asarray(probs)))
    notes = "".join(f"<li>{esc(t)}</li>" for _, t in quality)
    k = KNOWLEDGE.get(d["label"], {})
    acts = "".join(f"<li>{esc(a)}</li>" for a in k.get("actions", []))
    cam_block = f"<div><h3>Grad-CAM</h3><img src='{cam_uri}'></div>" if cam_uri else ""
    return f"""<!doctype html><html lang="id"><meta charset="utf-8"><title>Laporan {esc(name)}</title>
<style>body{{font-family:Georgia,'Times New Roman',serif;max-width:860px;margin:40px auto;padding:0 24px;color:#10241F;line-height:1.55}}
h1{{margin:0;font-weight:600}} h3{{font-family:system-ui,sans-serif;font-size:.8rem;letter-spacing:.14em;text-transform:uppercase;color:#8A6D1F}}
.badge{{display:inline-block;padding:6px 16px;border-radius:99px;color:#fff;background:{meta['color']};font:600 .9rem system-ui}}
.imgs{{display:flex;gap:18px;flex-wrap:wrap}} img{{width:320px;border-radius:14px}} table{{border-collapse:collapse;width:340px;font-family:system-ui}}
td{{border-bottom:1px solid #ddd;padding:6px 0}} small{{color:#666}}</style>
<h1>Laporan analisis daun teh</h1><p><small>{datetime.now().strftime('%d/%m/%Y %H:%M')} · {esc(name)} · model {esc(model)}</small></p>
<p><span class="badge">{esc(meta['title'])}</span> &nbsp;<b>{esc(LABELS.get(d['label'], d['label']))}</b> — confidence {d['conf'] * 100:.1f}% (ambang {thr * 100:.0f}%)</p>
<div class="imgs"><div><h3>Foto</h3><img src="{orig_uri}"></div>{cam_block}</div>
<h3>Probabilitas</h3><table>{rows}</table>
<h3>Kualitas foto</h3><ul>{notes}</ul>
{"<h3>Langkah umum</h3><ul>" + acts + "</ul>" if acts else ""}
<p><small>Alat bantu penelitian; bukan pengganti penilaian ahli tanaman.</small></p></html>"""



# ================================================== hasil penelitian
RES = {"models": [{"n": "MobileNetV2", "A": 81.7, "B": 65.5, "C": 64.9}, {"n": "EfficientNet-B0", "A": 92.8, "B": 79.1, "C": 78.8},
                  {"n": "ResNet50", "A": 96.1, "B": 80.1, "C": 79.3}],
       "D": {"thr": 0.6, "cov": 79.9, "sel": 91.4, "non_rec": 99.1, "non_prec": 40.6, "false_rej": 8.4},
       "curve": [[.30, .860, .869], [.40, .849, .878], [.50, .829, .895], [.60, .799, .914], [.70, .758, .933],
                 [.80, .712, .949], [.90, .643, .970], [.95, .573, .976]]}
_rj = PROJECT_DIR / "results.json"
if _rj.exists():
    try:
        RES = json.loads(_rj.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass


def grouped_bars_svg(models) -> str:
    cols, W, base = ["#4FD0A4", "#CFA55B", "#6FA8DC"], 640, 210
    out = f'<svg viewBox="0 0 {W} 250" role="img" aria-label="Akurasi per skenario">'
    for g in (25, 50, 75, 100):
        y = base - g * 1.7
        out += f'<line x1="34" x2="{W}" y1="{y}" y2="{y}" stroke="rgba(237,232,218,.08)"/><text x="2" y="{y + 4}" font-size="10" fill="#98ABA2">{g}</text>'
    gw = (W - 50) / len(models)
    for i, m in enumerate(models):
        x0 = 50 + i * gw + (gw - 132) / 2
        for j, k in enumerate("ABC"):
            h = m[k] * 1.7
            out += (f'<rect x="{x0 + j * 46:.1f}" y="{base - h:.1f}" width="38" height="{h:.1f}" rx="6" fill="{cols[j]}"/>'
                    f'<text x="{x0 + j * 46 + 19:.1f}" y="{base - h - 6:.1f}" text-anchor="middle" font-size="11" fill="#F1ECDD" font-weight="600">{m[k]:.0f}</text>')
        out += f'<text x="{50 + i * gw + gw / 2:.1f}" y="234" text-anchor="middle" font-size="12" fill="#98ABA2">{esc(m["n"])}</text>'
    leg = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in zip(cols, ["A: dalam dataset (Kaggle)", "B: lintas dataset (Mendeley)", "C: augmentasi kuat (Mendeley)"]))
    return out + f'</svg><div class="legend-dots">{leg}</div>'


def curve_svg(curve, thr: float) -> str:
    X = lambda c: 40 + (c - 0.55) / 0.35 * 580  # noqa: E731
    Y = lambda a: 210 - (a - 0.86) / 0.12 * 190  # noqa: E731
    pts = " ".join(f"{X(c):.1f},{Y(a):.1f}" for _, c, a in curve)
    dots = "".join(f'<circle cx="{X(c):.1f}" cy="{Y(a):.1f}" r="3.5" fill="#4FD0A4"/>' for _, c, a in curve)
    t, c, a = min(curve, key=lambda r: abs(r[0] - thr))
    grid = "".join(f'<line x1="40" x2="620" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="rgba(237,232,218,.08)"/><text x="2" y="{Y(v) + 4:.1f}" font-size="10" fill="#98ABA2">{v * 100:.0f}</text>' for v in (.88, .92, .96))
    return (f'<svg viewBox="0 0 640 250" role="img" aria-label="Coverage dan selective accuracy">{grid}'
            f'<polyline points="{pts}" fill="none" stroke="#4FD0A4" stroke-width="3" stroke-linejoin="round"/>{dots}'
            f'<circle cx="{X(c):.1f}" cy="{Y(a):.1f}" r="9" fill="none" stroke="#CFA55B" stroke-width="2.5"/>'
            f'<text x="{X(c):.1f}" y="{Y(a) - 14:.1f}" text-anchor="middle" font-size="11" fill="#CFA55B" font-weight="600">τ = {t:.2f}</text>'
            f'<text x="330" y="240" text-anchor="middle" font-size="11" fill="#98ABA2">Coverage: proporsi foto yang diterima (%)  →  lebih banyak</text></svg>')

# ================================================================= sidebar
MODEL_DIRS = find_model_dirs() if MODEL_SOURCE != "hf" else {}
if not MODEL_DIRS and MODEL_SOURCE != "local":
    try:
        with st.spinner(f"Mengunduh model dari Hugging Face ({HF_REPO}/{HF_SUBFOLDER})… pertama kali bisa beberapa menit"):
            _d = Path(download_from_hf(HF_REPO, HF_SUBFOLDER, HF_TOKEN))
        MODEL_DIRS = {str(_d): _d}
    except Exception as exc:  # noqa: BLE001
        st.error(f"Model gagal diunduh dari Hugging Face `{HF_REPO}` (folder `{HF_SUBFOLDER}`): {exc}\n\n"
                 "Periksa nama repo dan folder, dan set `HF_TOKEN` bila repo private.")
        st.stop()
if not MODEL_DIRS:
    st.error("Model lokal tidak ditemukan. Salin folder **deploy_v3** ke samping `app.py`, atau set `TEA_MODEL_SOURCE=hf` untuk memakai Hugging Face.")
    st.stop()
if st.session_state.get("model_key") not in MODEL_DIRS:
    st.session_state["model_key"] = next(iter(MODEL_DIRS))
MKEY: str = st.session_state["model_key"]
MODEL_DIR = MODEL_DIRS[MKEY]


def _model_label(key: str) -> str:
    try:
        name = json.loads((MODEL_DIRS[key] / "model_config.json").read_text(encoding="utf-8")).get("model_name", "?")
    except Exception:  # noqa: BLE001
        name = "?"
    return f"{MODEL_DIRS[key].name} · {name}"


try:
    P = predictor = load_predictor(MKEY)
except Exception as exc:  # noqa: BLE001
    st.error(f"Model gagal dimuat dari {MODEL_DIR}: {exc}")
    st.stop()

cfg = predictor.config
NAMES = predictor.class_names
VERSION = MODEL_DIR.name.replace("deploy", "").strip("_") or "v1"


def _reset_thr() -> None:
    st.session_state["thr"] = float(predictor.threshold)


def _on_model_change() -> None:
    st.session_state["thr"] = float(load_predictor(st.session_state["model_key"]).threshold)


if st.session_state.get("thr_for") != MKEY:      # ganti model -> ambang kembali ke bawaan model itu
    st.session_state["thr"] = float(predictor.threshold)
    st.session_state["thr_for"] = MKEY

with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🍃</div><div class="nm">Teh Scope</div></div>'
                '<div class="small">Diagnosis visual daun teh</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="eyebrow">Pengaturan</div>', unsafe_allow_html=True)
    if len(MODEL_DIRS) > 1:
        st.selectbox("Model", list(MODEL_DIRS), key="model_key", format_func=_model_label, on_change=_on_model_change,
                     help="Folder deploy yang ditemukan di samping app.py atau di tea_leaf_project/.")
    else:
        st.caption(f"Model: **{_model_label(MKEY)}** · {'Hugging Face' if 'snapshots' in str(MODEL_DIR) else 'lokal'}")
    thr = st.slider("Ambang keputusan", 0.30, 0.99, step=0.01, key="thr",
                    help="Kelas teh dengan confidence di bawah ambang dilabeli 'belum yakin'. Nilai bawaan dibekukan dari validation di notebook.")
    if abs(thr - predictor.threshold) > 1e-9:
        st.caption(f"Bawaan model: {predictor.threshold:.2f}. Mengubah ambang hanya untuk eksplorasi; hasil penelitian memakai nilai bawaan.")
        st.button("Kembalikan ke bawaan", on_click=_reset_thr)
    use_cam = st.toggle("Hitung Grad-CAM", value=True)
    use_tta = st.toggle("Uji konsistensi (flip & rotasi)", value=False, help="Menjalankan model pada beberapa variasi foto untuk melihat kestabilan prediksi.")
    st.divider()
    st.markdown('<div class="eyebrow">Tips foto</div>', unsafe_allow_html=True)
    st.markdown("".join(f'<div class="tip"><div class="n">{n}</div><div><b>{esc(t)}</b><span>{esc(s)}</span></div></div>'
                        for n, t, s in PHOTO_TIPS), unsafe_allow_html=True)
    st.divider()
    st.caption(cfg.get("note") or "Alat bantu penelitian; bukan pengganti penilaian ahli tanaman.")

if str(cfg.get("run_mode", "")).lower() == "quick":
    st.warning("Model ini berasal dari mode quick di notebook dan hanya untuk uji pipeline. Jangan dipakai untuk hasil penelitian.")

HERO_HTML = (
    f"""<div class="hero"><div class="leaf">{LEAF_SVG}</div>
<div class="eyebrow">Penelitian Computer Vision · Machine Learning</div>
<h1>Baca kondisi daun teh<br>dari <em>satu foto</em>.</h1>
<p>Deteksi penyakit, hama, atau daun non-teh dari satu foto maupun banyak foto sekaligus, dalam hitungan detik. Setiap hasil disertai peta Grad-CAM dan tingkat keyakinan yang transparan.</p>
<div class="chips"><span class="chip">Model<b>{esc(VERSION)} · {esc(predictor.model_name)}</b></span>
<span class="chip">Kelas<b>{len(NAMES)}</b></span><span class="chip">Input<b>{predictor.image_size}px</b></span>
<span class="chip">Ambang<b>{predictor.threshold:.2f}</b></span></div></div>""")

# ================================================================== hero
st.markdown(HERO_HTML, unsafe_allow_html=True)

tab_one, tab_batch, tab_hist, tab_res, tab_guide, tab_model = st.tabs(["Analisis", "Batch", "Riwayat", "Hasil", "Panduan", "Model"])

# ============================================================ tab analisis
with tab_one:
    src = st.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True, label_visibility="collapsed")
    up = (st.file_uploader("Seret foto daun ke sini atau pilih file", type=ALLOWED_TYPES, key="single_up")
          if src == "Unggah file" else st.camera_input("Ambil foto daun"))

    if up is None:
        st.write("")
        empty_card("Mulai dengan foto daun",
                   "Unggah foto atau ambil dari kamera. Hasil muncul beberapa detik kemudian, lengkap dengan Grad-CAM. "
                   "Untuk banyak foto sekaligus, buka tab Batch.")
        st.markdown(
            '<div class="steps">'
            '<div class="step"><div class="n">1</div><b>Unggah foto</b><span>JPG, PNG, WEBP, atau BMP hingga 10 MB. Bisa juga langsung dari kamera.</span></div>'
            '<div class="step"><div class="n">2</div><b>Model membaca</b><span>Klasifikasi 7 kelas, lengkap dengan confidence dan ambang keputusan.</span></div>'
            '<div class="step"><div class="n">3</div><b>Pahami alasannya</b><span>Grad-CAM, profil radar, dan peta fokus menunjukkan bagian daun yang dilihat model.</span></div>'
            '</div>', unsafe_allow_html=True)
    else:
        data = up.getvalue()
        err = validate_image(data)
        if err:
            st.error(err)
        else:
            h = file_hash(data)
            name = getattr(up, "name", None) or "foto-kamera.jpg"
            try:
                with st.spinner("Menganalisis…"):
                    res = analyze(data, MKEY)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediksi gagal: {exc}")
                st.stop()

            probs, base, cam = res["probs"], res["base"], res["cam"]
            d = decide(probs, thr)
            disp = load_display(data)
            quality = image_quality(disp)
            log_history(name, h, data, probs, d, thr)

            st.markdown(verdict_html(d, thr), unsafe_allow_html=True)
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(kpi(f"{d['conf'] * 100:.1f}%", f"Confidence · {LABELS.get(d['label'], d['label'])}"), unsafe_allow_html=True)
            k2.markdown(kpi(f"{d['margin'] * 100:.1f} poin", f"Selisih ke {LABELS.get(d['second'], d['second']).lower()}"), unsafe_allow_html=True)
            k3.markdown(kpi(f"{d['entropy']:.2f}", "Ketidakpastian (0 pasti, 1 acak)"), unsafe_allow_html=True)
            k4.markdown(kpi(f"{res['ms']:.0f} ms", "Waktu analisis"), unsafe_allow_html=True)
            st.write("")

            left, right = st.columns([1.15, 1], gap="large")

            with left:
                section("Visual", "Foto dan Grad-CAM")
                overlay_arr = heat_arr = None

                def tile(img, caption):
                    """Gambar tunggal dengan lebar sama seperti satu petak 'Berdampingan' (setengah kolom), di tengah."""
                    _, mid, _ = st.columns([1, 2, 1])
                    with mid:
                        show_image(img, caption)

                if use_cam:
                    if cam is not None:
                        c1, c2, c3 = st.columns(3)
                        view = c1.selectbox("Tampilan", ["Overlay", "Berdampingan", "Heatmap", "Foto asli"], key="cam_view")
                        cmap = c2.selectbox("Warna", list(COLORMAPS), key="cam_cmap")
                        alpha = c3.slider("Opasitas", 0.1, 0.9, 0.45, 0.05, key="cam_alpha")
                        cutoff = st.slider("Sembunyikan aktivasi rendah", 0.0, 0.8, 0.0, 0.05, key="cam_cut",
                                           help="Hanya area dengan aktivasi di atas nilai ini yang diwarnai.")
                        overlay_arr, heat_arr = render_cam(base, cam, alpha, cutoff, cmap)
                        if view == "Overlay":
                            tile(overlay_arr, "Grad-CAM pada foto")
                        elif view == "Heatmap":
                            tile(heat_arr, "Heatmap saja")
                        elif view == "Foto asli":
                            tile(base, "Foto asli")
                        else:
                            ta, tb = st.columns(2)
                            with ta:
                                show_image(base, "Foto")
                            with tb:
                                show_image(overlay_arr, "Grad-CAM")
                    else:
                        overlay_arr = res["fixed"]
                        ta, tb = st.columns(2)
                        with ta:
                            show_image(base, "Foto")
                        with tb:
                            if overlay_arr is not None:
                                show_image(overlay_arr, "Grad-CAM")
                else:
                    tile(base, "Foto asli")

                if use_cam and cam is not None:
                    s = attention_stats(cam)
                    if s["edge_share"] > 0.65:
                        st.markdown("<div class='note warn'><span class='d'></span><span>Perhatian model cenderung ke tepi bingkai. Periksa apakah latar memengaruhi hasil.</span></div>", unsafe_allow_html=True)
                    else:
                        st.markdown("<div class='note ok'><span class='d'></span><span>Perhatian model terpusat di bagian tengah foto.</span></div>", unsafe_allow_html=True)
                    st.caption("Indikator awal; penilaian fokus lesi vs latar tetap oleh manusia.")

            with right:
                section("Model", "Probabilitas kelas")
                st.markdown(f'<div class="card">{bars_html(probs, thr)}</div>', unsafe_allow_html=True)
                section("Foto", "Kualitas foto")
                st.markdown("".join(f"<div class='note {lv}'><span class='d'></span><span>{esc(tx)}</span></div>" for lv, tx in quality),
                            unsafe_allow_html=True)

            st.write("")
            if cam is not None:
                v1, v2, v3 = st.columns(3, gap="large")
            else:
                v1, v2 = st.columns(2, gap="large")
                v3 = None
            with v1:
                st.markdown(viz_card("Profil kelas", "Semakin jauh titik dari pusat, semakin tinggi probabilitasnya.",
                                     radar_svg(probs, NAMES, d["idx"])), unsafe_allow_html=True)
            with v2:
                if cam is not None:
                    st.markdown(viz_card("Peta fokus 3×3", "Porsi perhatian Grad-CAM tiap area foto. Lebih pekat = lebih diperhatikan.",
                                         focus_grid_html(cam)), unsafe_allow_html=True)
                else:
                    st.markdown(viz_card("Peta fokus", "Tidak tersedia pada mode Grad-CAM tetap.", ""), unsafe_allow_html=True)
            if v3 is not None:
                with v3:
                    st.markdown(viz_card("Pusat perhatian", "Titik emas = pusat aktivasi Grad-CAM pada bingkai foto.",
                                         attention_card_html(cam)), unsafe_allow_html=True)
            st.write("")
            a1, a2 = st.columns(2, gap="large")
            with a1:
                with st.expander("Simulasi ambang keputusan"):
                    rows = []
                    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                        dd = decide(probs, t)
                        rows.append({"Ambang": f"{t:.2f}", "Status": STATUS[dd["status"]]["title"]})
                    show_df(pd.DataFrame(rows))
                    st.caption("Menunjukkan bagaimana status foto ini berubah bila ambang digeser.")
            with a2:
                with st.expander("Uji konsistensi", expanded=use_tta):
                    if not use_tta:
                        st.caption("Aktifkan 'Uji konsistensi' di sidebar untuk menjalankan model pada foto yang di-flip dan diputar.")
                    else:
                        variants = {"Asli": disp, "Flip horizontal": ImageOps.mirror(disp), "Flip vertikal": ImageOps.flip(disp),
                                    "Putar 90°": disp.rotate(90, expand=True)}
                        vrows, labels = [], []
                        for vn, im in variants.items():
                            buf = io.BytesIO()
                            im.save(buf, format="PNG")
                            pv = fast_probs(buf.getvalue(), MKEY)
                            dv = decide(pv, thr)
                            labels.append(dv["label"])
                            vrows.append({"Variasi": vn, "Prediksi": LABELS.get(dv["label"], dv["label"]), "Confidence": f"{dv['conf'] * 100:.1f}%"})
                        show_df(pd.DataFrame(vrows))
                        agree = labels.count(d["label"]) / len(labels)
                        (st.success if agree == 1 else st.warning)(f"Kesepakatan {agree * 100:.0f}% ({labels.count(d['label'])}/{len(labels)} variasi sama). "
                                                                   + ("Prediksi stabil." if agree == 1 else "Prediksi berubah pada sebagian variasi; hati-hati."))

            with st.expander(f"Tentang kondisi ini: {KNOWLEDGE[d['label']]['name']}", expanded=d["status"] == "accepted"):
                knowledge_panel(d["label"])

            section("Ekspor", "Simpan hasil")
            result_json = {"file": name, "status": d["status"], "label": d["label"], "confidence": d["conf"], "threshold": thr,
                           "probabilities": {n: float(probs[i]) for i, n in enumerate(NAMES)}, "model": predictor.model_name,
                           "analysed_at": datetime.now().isoformat(timespec="seconds")}
            cam_uri = data_uri(overlay_arr, max_side=320) if overlay_arr is not None else None
            report = build_report(name, d, probs, thr, data_uri(disp, "JPEG", 320), cam_uri, quality, predictor.model_name)
            b1, b2, b3 = st.columns(3)
            b1.download_button("Laporan HTML", report.encode("utf-8"), f"laporan_{h}.html", "text/html", **FULL)
            b2.download_button("Hasil JSON", json.dumps(result_json, indent=2, ensure_ascii=False), f"hasil_{h}.json", "application/json", **FULL)
            if overlay_arr is not None:
                b3.download_button("Gambar Grad-CAM", png_bytes(np.asarray(overlay_arr)), f"gradcam_{h}.png", "image/png", **FULL)

# ============================================================== tab batch
with tab_batch:
    section("Massal", "Analisis banyak foto")
    files = st.file_uploader(f"Pilih hingga {MAX_BATCH} foto", type=ALLOWED_TYPES, accept_multiple_files=True, key="batch_up")
    bc1, bc2 = st.columns([1, 2])
    batch_cam = bc1.toggle("Sertakan Grad-CAM (lebih lambat)", value=False)
    run = bc2.button(f"Proses {len(files)} foto" if files else "Proses foto", type="primary", disabled=not files)

    if run and files:
        if len(files) > MAX_BATCH:
            st.warning(f"Hanya {MAX_BATCH} foto pertama yang diproses.")
        bar, out, zbuf = st.progress(0.0, text="Memulai…"), [], io.BytesIO()
        zf = zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) if batch_cam else None
        todo = files[:MAX_BATCH]
        for n, f in enumerate(todo, 1):
            raw = f.getvalue()
            bar.progress(n / len(todo), text=f"Memproses {n}/{len(todo)}: {f.name}")
            err = validate_image(raw)
            if err:
                out.append({"file": f.name, "error": err})
                continue
            if batch_cam:
                r = analyze(raw, MKEY)
                pr = r["probs"]
                ov = render_cam(r["base"], r["cam"], 0.45, 0.0, "Jet")[0] if r["cam"] is not None else r["fixed"]
                if zf is not None and ov is not None:
                    zf.writestr(f"gradcam_{Path(f.name).stem}.png", png_bytes(np.asarray(ov)))
            else:
                pr = fast_probs(raw, MKEY)
            # hanya thumbnail yang disimpan di session_state (bukan file mentah) agar memori tidak membengkak
            out.append({"file": f.name, "probs": pr, "thumb": data_uri(load_display(raw), "JPEG", 80), "hash": file_hash(raw)})
        if zf is not None:
            zf.close()
        bar.empty()
        st.session_state["batch"] = out
        st.session_state["batch_zip"] = zbuf.getvalue() if batch_cam else None
        for e in out:
            if "probs" in e:
                log_history(e["file"], e["hash"], None, e["probs"], decide(e["probs"], thr), thr, thumb=e["thumb"])

    batch = st.session_state.get("batch")
    if not batch:
        empty_card("Belum ada hasil batch", "Hasil akan tampil di sini. Ambang di sidebar bisa diubah setelah pemrosesan tanpa menghitung ulang.")
    else:
        rows, errors = [], []
        for e in batch:
            if "error" in e:
                errors.append(e)
                continue
            dd = decide(e["probs"], thr)
            row = {"Foto": e["thumb"], "File": e["file"], "Status": STATUS[dd["status"]]["title"], "status_key": dd["status"],
                   "Prediksi": LABELS.get(dd["label"], dd["label"]), "label_key": dd["label"], "Confidence": dd["conf"]}
            row.update({f"p_{n}": float(e["probs"][i]) for i, n in enumerate(NAMES)})
            rows.append(row)
        df = pd.DataFrame(rows)
        if errors:
            st.warning("Dilewati: " + "; ".join(f"{e['file']} ({e['error']})" for e in errors))
        if not df.empty:
            m = st.columns(5)
            m[0].markdown(kpi(str(len(df)), "Foto diproses"), unsafe_allow_html=True)
            m[1].markdown(kpi(str((df.status_key == "accepted").sum()), "Diterima"), unsafe_allow_html=True)
            m[2].markdown(kpi(str((df.status_key == "uncertain").sum()), "Belum yakin"), unsafe_allow_html=True)
            m[3].markdown(kpi(str((df.status_key == "rejected_non_tea").sum()), "Ditolak"), unsafe_allow_html=True)
            m[4].markdown(kpi(f"{df.Confidence.mean() * 100:.1f}%", "Rata-rata confidence"), unsafe_allow_html=True)
            st.write("")

            cc1, cc2 = st.columns([1, 1.4], gap="large")
            with cc1:
                section("Distribusi", "Ringkasan batch")
                sc = [(int((df.status_key == k).sum()), STATUS[k]["color"]) for k in ("accepted", "uncertain", "rejected_non_tea")]
                legend = "".join(f'<span><i style="background:{STATUS[k]["color"]}"></i>{STATUS[k]["title"]} {int((df.status_key == k).sum())}</span>'
                                 for k in ("accepted", "uncertain", "rejected_non_tea"))
                st.markdown(viz_card("Status keputusan", "Proporsi foto menurut ambang saat ini.",
                                     donut_svg(sc, f"{(df.status_key == 'accepted').mean() * 100:.0f}%", "Diterima") +
                                     f'<div class="legend-dots" style="justify-content:center">{legend}</div>'), unsafe_allow_html=True)
                st.write("")
                dist = df.groupby("Prediksi").size().rename("Jumlah").sort_values(ascending=False)
                st.bar_chart(dist, color="#4FD0A4")
            with cc2:
                section("Detail", "Daftar hasil")
                flt = st.multiselect("Filter status", ["Prediksi diterima", "Belum yakin", "Ditolak"],
                                     default=["Prediksi diterima", "Belum yakin", "Ditolak"], key="batch_filter")
                view = df[df.Status.isin(flt)][["Foto", "File", "Status", "Prediksi", "Confidence"]]
                show_df(view, column_config={
                    "Foto": st.column_config.ImageColumn("Foto", width="small"),
                    "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="percent"),
                })

            csv = df.drop(columns=["Foto", "status_key", "label_key"]).assign(Ambang=thr).to_csv(index=False).encode("utf-8")
            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button("Unduh CSV", csv, "hasil_batch.csv", "text/csv", **FULL)
            if st.session_state.get("batch_zip"):
                d2.download_button("Unduh Grad-CAM (ZIP)", st.session_state["batch_zip"], "gradcam_batch.zip", "application/zip", **FULL)
        if st.button("Bersihkan hasil batch"):
            st.session_state.pop("batch", None)
            st.session_state.pop("batch_zip", None)
            st.rerun()

# ============================================================= tab riwayat
with tab_hist:
    hist = st.session_state.get("history", [])
    section("Sesi ini", "Riwayat analisis")
    if not hist:
        empty_card("Belum ada analisis", "Foto yang Anda analisis di tab Analisis atau Batch tercatat di sini selama sesi berjalan.")
    else:
        hdf = pd.DataFrame([{"Foto": e["thumb"], "Waktu": e["time"], "File": e["file"], "Status": STATUS[e["status"]]["title"],
                             "Prediksi": LABELS.get(e["label"], e["label"]), "Confidence": e["conf"], "Ambang": e["threshold"]} for e in hist])
        h1, h2, h3, h4 = st.columns(4)
        h1.markdown(kpi(str(len(hdf)), "Total analisis"), unsafe_allow_html=True)
        h2.markdown(kpi(str((hdf.Status == "Prediksi diterima").sum()), "Diterima"), unsafe_allow_html=True)
        h3.markdown(kpi(f"{hdf.Confidence.mean() * 100:.1f}%", "Rata-rata confidence"), unsafe_allow_html=True)
        h4.markdown(kpi(str(hdf.Prediksi.mode().iloc[0]), "Prediksi terbanyak"), unsafe_allow_html=True)
        st.write("")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Jumlah per prediksi**")
            st.bar_chart(hdf.groupby("Prediksi").size().rename("Jumlah"), color="#4FD0A4")
        with g2:
            st.markdown("**Confidence dari waktu ke waktu**")
            st.line_chart(hdf.iloc[::-1].reset_index(drop=True)["Confidence"], color="#CFA55B")
        show_df(hdf, column_config={
            "Foto": st.column_config.ImageColumn("Foto", width="small"),
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="percent"),
        })
        e1, e2, e3, _ = st.columns([1, 1, 1, 2])
        e1.download_button("Unduh CSV", hdf.drop(columns=["Foto"]).to_csv(index=False).encode("utf-8"), "riwayat.csv", "text/csv", **FULL)
        e2.download_button("Unduh JSON", json.dumps([{k: v for k, v in e.items() if k != "thumb"} for e in hist], indent=2, ensure_ascii=False),
                           "riwayat.json", "application/json", **FULL)
        if e3.button("Hapus riwayat", **FULL):
            st.session_state["history"] = []
            st.rerun()

# ============================================================== tab hasil
with tab_res:
    D, best = RES["D"], max(RES["models"], key=lambda m: m["A"])
    section("Evaluasi", "Seberapa baik modelnya?")
    st.caption("Angka dari evaluasi notebook pada data uji. Dalam dataset = Kaggle, lintas dataset = Mendeley (tidak dipakai saat training).")
    r1, r2, r3, r4 = st.columns(4)
    r1.markdown(kpi(f"{best['A']:.1f}%", f"Akurasi dalam dataset · {best['n']}"), unsafe_allow_html=True)
    r2.markdown(kpi(f"{best['B']:.1f}%", f"Akurasi lintas dataset · {best['n']}"), unsafe_allow_html=True)
    r3.markdown(kpi(f"{D['sel']:.1f}%", f"Akurasi pada foto yang diterima (coverage {D['cov']:.0f}%)"), unsafe_allow_html=True)
    r4.markdown(kpi(f"{D['non_rec']:.1f}%", "Foto non-teh berhasil ditolak"), unsafe_allow_html=True)
    st.write("")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown(viz_card("Akurasi per skenario", "Tiga arsitektur pada tiga kondisi uji (%).", grouped_bars_svg(RES["models"])), unsafe_allow_html=True)
    with g2:
        st.markdown(viz_card("Coverage dan akurasi", "Semakin tinggi ambang, semakin sedikit foto diterima tetapi semakin akurat. Lingkaran emas = ambang model.",
                             curve_svg(RES["curve"], float(predictor.threshold))), unsafe_allow_html=True)
    section("Verifikasi", "Apa yang terbukti dan apa yang tidak")
    rows = [("Model akurat pada dataset yang sama dengan data latih", f"{best['A']:.1f}% pada data uji Kaggle", True),
            ("Model sama baiknya pada dataset lain", f"turun {best['A'] - best['B']:.1f} poin pada Mendeley", False),
            ("Augmentasi kuat menutup penurunan itu", f"{best['C'] - best['B']:+.1f} poin pada {best['n']}", False),
            ("Model dapat menolak foto non-daun-teh", f"{D['non_rec']:.1f}% ditolak, namun {D['false_rej']:.1f}% daun teh ikut salah ditolak", True)]
    body = "".join(f'<tr><td>{esc(a)}</td><td>{esc(b)}</td><td><span class="tg {"ok" if ok else "no"}">{"Didukung" if ok else "Tidak terbukti"}</span></td></tr>' for a, b, ok in rows)
    st.markdown(f'<div class="card"><table class="rt"><tr><th>Klaim</th><th>Bukti</th><th>Status</th></tr>{body}</table></div>', unsafe_allow_html=True)
    st.markdown("<div class='note warn' style='margin-top:12px'><span class='d'></span><span>Akurasi turun jelas saat model bertemu dataset lain, dan foto lapangan bisa berbeda lagi. "
                "Ambang dipilih dari data validasi yang satu sumber dengan data latih, sehingga cenderung longgar untuk data baru.</span></div>", unsafe_allow_html=True)

# ============================================================== tab panduan
with tab_guide:
    section("Referensi", "Panduan kondisi daun")
    st.caption("Ringkasan umum untuk memahami tiap kelas. Bukan pengganti pemeriksaan lapangan atau saran penyuluh.")
    pick = st.selectbox("Pilih kondisi", [n for n in NAMES], format_func=lambda n: LABELS.get(n, n))
    with st.container(border=True):
        knowledge_panel(pick)

    section("Logika", "Cara model memutuskan")
    t = predictor.threshold
    st.markdown(
        f"""<div class="card">
<div class="note ok"><span class="d"></span><span><b>Diterima.</b> Kelas teh tertinggi dengan confidence ≥ {t:.2f}.</span></div>
<div class="note warn"><span class="d"></span><span><b>Belum yakin.</b> Kelas teh tertinggi, tetapi confidence &lt; {t:.2f}. Foto ulang.</span></div>
<div class="note bad" style="margin:0"><span class="d"></span><span><b>Ditolak.</b> Prediksi tertinggi adalah bukan daun teh.</span></div></div>""",
        unsafe_allow_html=True)

# =============================================================== tab model
with tab_model:
    section("Teknis", "Informasi model")
    try:
        n_params = sum(p.numel() for p in predictor.model.parameters())
    except Exception:  # noqa: BLE001
        n_params = None
    mm = st.columns(4)
    mm[0].markdown(kpi(predictor.model_name, "Arsitektur"), unsafe_allow_html=True)
    mm[1].markdown(kpi(f"{n_params / 1e6:.1f} jt" if n_params else "—", "Parameter"), unsafe_allow_html=True)
    f1 = cfg.get("validation_macro_f1_7")
    mm[2].markdown(kpi(f"{float(f1):.3f}" if f1 is not None else "—", "Macro-F1 validation (7 kelas)"), unsafe_allow_html=True)
    mm[3].markdown(kpi(f"{predictor.threshold:.2f}", "Ambang bawaan"), unsafe_allow_html=True)
    st.write("")

    i1, i2 = st.columns(2, gap="large")
    with i1:
        st.markdown("**Kelas**")
        show_df(pd.DataFrame({"Indeks": range(len(NAMES)), "Kode": NAMES, "Nama": [LABELS.get(n, n) for n in NAMES]}))
    with i2:
        st.markdown("**Konfigurasi**")
        show_df(pd.DataFrame([
            ("Ukuran input", f"{predictor.image_size} × {predictor.image_size}"),
            ("Normalisasi (mean)", str(cfg.get("mean"))), ("Normalisasi (std)", str(cfg.get("std"))),
            ("Mode run", str(cfg.get("run_mode", "—"))), ("Torch / torchvision", f"{cfg.get('torch_version', '—')} / {cfg.get('torchvision_version', '—')}"),
            ("Folder model", str(MODEL_DIR)),
        ], columns=["Parameter", "Nilai"]))

    files_info = [{"File": p.name, "Ukuran (MB)": round(p.stat().st_size / 1024 ** 2, 2)} for p in sorted(MODEL_DIR.iterdir()) if p.is_file()]
    with st.expander("Isi folder deploy"):
        show_df(pd.DataFrame(files_info))

    exp_paths = [MODEL_DIR.parent / "outputs" / "experiment_summary_mean_std.csv",
                 PROJECT_DIR / "tea_leaf_project" / "outputs" / "experiment_summary_mean_std.csv"]
    exp = next((p for p in exp_paths if p.exists()), None)
    if exp is not None:
        with st.expander("Ringkasan hasil eksperimen (dari notebook)"):
            try:
                edf = pd.read_csv(exp)
                keep = [c for c in ["scenario", "model", "split", "n", "accuracy_mean", "accuracy_std", "f1_macro_tea_mean", "auc_macro_tea_mean"] if c in edf.columns]
                show_df(edf[keep].round(4))
            except Exception as exc:  # noqa: BLE001
                st.caption(f"Tidak dapat membaca ringkasan eksperimen: {exc}")
    st.caption("Alat bantu penelitian; bukan pengganti penilaian ahli tanaman.")


# ================================================================== footer
st.markdown(
    f"""<div class="site-footer">
<div><div class="fb"><div class="logo">🍃</div><b>Teh Scope</b></div>
<p>Diagnosis visual daun teh berbasis computer vision, lengkap dengan Grad-CAM dan tingkat keyakinan yang transparan.</p></div>
<div><h6>Sistem</h6><ul><li>Model {esc(VERSION)} · {esc(predictor.model_name)}</li><li>{len(NAMES)} kelas · input {predictor.image_size}px</li><li>Ambang bawaan {predictor.threshold:.2f}</li></ul></div>
<div><h6>Catatan</h6><ul><li>Hasil bersifat indikatif</li><li>Konfirmasi dengan penyuluh atau ahli tanaman</li><li>Foto hanya diproses di memori selama sesi</li></ul></div>
</div>
<div class="footer-bottom"><span>© {datetime.now().year} {esc(COPYRIGHT_HOLDER)}. Hak cipta dilindungi.</span><span>{esc(COPYRIGHT_NOTE)}</span></div>""",
    unsafe_allow_html=True,
)