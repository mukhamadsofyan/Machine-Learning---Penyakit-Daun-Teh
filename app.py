"""
Teh Scope — klasifikasi kondisi daun teh (Streamlit). Satu file, tampilan situs web modern.

Struktur folder:

    Tubes-Tea/
      Ml-Tea/
        app.py
        inference.py
        deploy_v3/                 (model.pth + model_config.json)
        assets/hero.jpg            (OPSIONAL: foto latar hero; jpg/png/webp)
        .streamlit/config.toml

Jalankan:

    pip install "streamlit>=1.40" torch torchvision numpy pandas pillow huggingface_hub
    cd Tubes-Tea/Ml-Tea
    streamlit run app.py

Halaman: Beranda, Uji Coba (Analisis, Batch, Riwayat), Tentang (Hasil, Panduan, Model), Kontak.

Sumber model (TEA_MODEL_SOURCE): auto (bawaan) | hf | local.
Setelan dibaca dari variabel lingkungan atau st.secrets: TEA_HF_REPO, TEA_HF_SUBFOLDER, HF_TOKEN,
TEA_MODEL_SOURCE, TEA_CONTACT_EMAIL, TEA_CONTACT_GITHUB.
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
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

st.set_page_config(page_title="Teh Scope — Deteksi Penyakit Daun Teh", page_icon="🍃", layout="wide", initial_sidebar_state="collapsed")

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
            cands += sorted(r.glob("deploy*"), key=lambda p: p.name, reverse=True)
    found: dict[str, Path] = {}
    for c in cands:
        if (c / "model.pth").exists() and (c / "model_config.json").exists():
            found.setdefault(str(c.resolve()), c.resolve())
    return found


def _cfg(name: str, default: str = "") -> str:
    """Baca konfigurasi dari variabel lingkungan, lalu st.secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # noqa: BLE001
        return default


@st.cache_resource(show_spinner=False)
def download_from_hf(repo: str, subfolder: str, token: str) -> str:
    """Unduh model dari Hugging Face (sekali; berikutnya dari cache)."""
    from huggingface_hub import hf_hub_download

    tok = token or None
    sub = subfolder.strip("/")
    pre = f"{sub}/" if sub else ""
    cfg_path = hf_hub_download(repo_id=repo, filename=f"{pre}model_config.json", token=tok)
    hf_hub_download(repo_id=repo, filename=f"{pre}model.pth", token=tok)
    for extra in ("outputs/experiment_summary_mean_std.csv", "outputs/v1_v2_v3_evaluation.csv"):
        try:
            hf_hub_download(repo_id=repo, filename=extra, token=tok)
        except Exception:  # noqa: BLE001
            pass
    return str(Path(cfg_path).parent)


HF_REPO = _cfg("TEA_HF_REPO", "SoftMottionn/ComputerVision-Teh")
HF_SUBFOLDER = _cfg("TEA_HF_SUBFOLDER", "deploy_v3")
HF_TOKEN = _cfg("HF_TOKEN", "")
MODEL_SOURCE = _cfg("TEA_MODEL_SOURCE", "auto").lower()
CONTACT_EMAIL = _cfg("TEA_CONTACT_EMAIL", "sofyan35142@webmail.umm.ac.id")
CONTACT_GITHUB = _cfg("TEA_CONTACT_GITHUB", "")
MAX_UPLOAD_MB = 10
MAX_BATCH = 60
MAX_HISTORY = 150
ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
FULL = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}
S = st.session_state

# =============================================================== konten
COPYRIGHT_HOLDER = "Mukhamad Sofyan - Rizqullah Zuhayr Alfito Khan - Luqmanul Hakim / Universitas Muhammadiyah Malang"
COPYRIGHT_NOTE = "Alat bantu penelitian; bukan pengganti penilaian ahli tanaman."
TEAM = [("Mukhamad Sofyan", "MS"), ("Rizqullah Zuhayr Alfito Khan", "RZ"), ("Luqmanul Hakim", "LH")]
PAGES = [("beranda", "Beranda"), ("uji", "Uji Coba"), ("tentang", "Tentang"), ("kontak", "Kontak")]
LABELS = {
    "algal_spot": "Bercak alga", "brown_blight": "Hawar cokelat", "gray_blight": "Hawar abu-abu", "healthy": "Sehat",
    "helopeltis": "Serangan Helopeltis", "red_spot": "Bercak merah", "non_tea": "Bukan daun teh",
}
CLASS_COLOR = {"algal_spot": "#6FA8DC", "brown_blight": "#C98B4B", "gray_blight": "#9AA7A0", "healthy": "#22C55E",
               "helopeltis": "#B58CE0", "red_spot": "#F0634F", "non_tea": "#7A8A82"}

ACC, GOLD, INK, MUTE = "#22C55E", "#F5C451", "#F3F7F4", "#9DB0A4"
STATUS = {
    "accepted": {"color": "#22C55E", "mark": "✓", "title": "Prediksi diterima", "text": "Keyakinan model di atas ambang. Tetap periksa langsung di kebun."},
    "uncertain": {"color": "#F5B342", "mark": "?", "title": "Belum yakin", "text": "Keyakinan di bawah ambang. Foto ulang lebih dekat dengan cahaya merata."},
    "rejected_non_tea": {"color": "#F0634F", "mark": "✕", "title": "Ditolak", "text": "Citra diprediksi bukan daun teh. Pastikan daun memenuhi bingkai."},
}

KNOWLEDGE = {
    "healthy": {"name": "Daun sehat", "cause": "Tidak ada gangguan terdeteksi.",
                "signs": ["Warna hijau merata, permukaan halus", "Tidak ada bercak, cincin, atau bagian mengering"],
                "conditions": ["Nutrisi, air, dan naungan seimbang"],
                "actions": ["Lanjutkan pemantauan rutin", "Jaga sanitasi kebun dan jadwal pemetikan"]},
    "algal_spot": {"name": "Bercak alga (algal leaf spot)", "cause": "Alga parasit Cephaleuros sp.",
                   "signs": ["Bercak bulat kecil dengan tepi jelas", "Warna hijau keabu-abuan hingga oranye-karat", "Permukaan bercak agak kasar seperti beludru"],
                   "conditions": ["Kelembaban tinggi dan naungan terlalu rapat", "Drainase buruk atau tanaman kurang hara"],
                   "actions": ["Perbaiki drainase dan sirkulasi udara", "Kurangi naungan berlebih lewat pemangkasan", "Pemupukan seimbang, termasuk kalium",
                               "Pakai fungisida hanya bila perlu, sesuai anjuran penyuluh dan label produk"]},
    "brown_blight": {"name": "Hawar cokelat (brown blight)", "cause": "Jamur Colletotrichum sp.",
                     "signs": ["Bercak cokelat tidak beraturan, sering dari tepi atau ujung daun", "Kadang membentuk pola cincin", "Lebih sering pada daun tua atau daun yang terluka"],
                     "conditions": ["Kelembaban tinggi", "Luka akibat petik atau serangga, tanaman stres"],
                     "actions": ["Jaga kebersihan kebun dan buang sisa daun terserang", "Hindari luka saat memetik", "Nutrisi seimbang agar tanaman tidak stres",
                                 "Konsultasikan pengendalian kimia dengan penyuluh"]},
    "gray_blight": {"name": "Hawar abu-abu (gray blight)", "cause": "Jamur Pestalotiopsis sp.",
                    "signs": ["Bercak abu-abu hingga keputihan berpinggir cokelat", "Cincin konsentris dengan titik hitam kecil di tengah", "Umumnya pada daun tua atau area luka"],
                    "conditions": ["Kelembaban tinggi, curah hujan sering", "Luka mekanis akibat pemetikan atau alat"],
                    "actions": ["Sanitasi: kumpulkan dan singkirkan daun terserang", "Kurangi luka pada tanaman", "Perbaiki sirkulasi udara",
                                "Konsultasikan fungisida dengan penyuluh bila serangan meluas"]},
    "helopeltis": {"name": "Serangan Helopeltis (kepik pengisap pucuk)", "cause": "Serangga Helopeltis spp.",
                   "signs": ["Bercak cekung kecil cokelat atau hitam pada tunas, tangkai, dan daun muda", "Daun muda mengerut atau melengkung", "Pertumbuhan pucuk terhambat"],
                   "conditions": ["Pucuk muda banyak, kelembaban tinggi", "Naungan rapat"],
                   "actions": ["Pantau pucuk secara berkala", "Petik teratur sesuai putaran petik", "Kelola naungan",
                               "Manfaatkan musuh alami; pakai insektisida selektif hanya sesuai anjuran"]},
    "red_spot": {"name": "Bercak merah (red spot)", "cause": "Beragam; label ini dapat mencakup lebih dari satu penyebab.",
                 "signs": ["Bercak kemerahan hingga cokelat kemerahan pada helai daun"],
                 "conditions": ["Perlu pengamatan lapangan untuk memastikan penyebab"],
                 "actions": ["Pantau apakah bercak menyebar", "Jaga sanitasi kebun", "Minta pemeriksaan ahli patologi tanaman untuk memastikan penyebabnya"]},
    "non_tea": {"name": "Bukan daun teh", "cause": "Citra tidak menyerupai daun teh.",
                "signs": ["Objek lain, daun tanaman lain, atau latar yang dominan"], "conditions": [],
                "actions": ["Foto satu daun teh dari dekat", "Pakai latar polos dan cahaya merata", "Hindari banyak objek dalam satu bingkai"]},
}

PHOTO_TIPS = [
    ("01", "Satu daun", "Isi bingkai dengan satu daun, bagian bercak terlihat jelas."),
    ("02", "Cahaya merata", "Pakai cahaya alami; hindari bayangan keras dan blitz."),
    ("03", "Fokus tajam", "Pegang stabil agar tidak buram; fokuskan pada bercak."),
    ("04", "Latar polos", "Tangan atau kertas putih membantu model."),
]

LEAF_SVG = (
    '<svg viewBox="0 0 400 400" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">'
    '<path d="M200 380C90 330 40 210 70 90c10-35 30-55 60-70 45 20 130 30 190 110 40 60 30 190-120 250Z"/>'
    '<path d="M200 380C190 290 170 190 128 60"/>'
    '<path d="M186 320c-30-8-60-30-84-62M176 262c-26-6-52-22-72-48M165 205c-22-4-44-18-60-38M154 150c-16-4-32-14-44-28M193 330c28-6 62-26 90-66M184 268c26-6 54-24 76-52M173 208c22-4 46-20 64-44M162 150c18-4 36-14 50-30" opacity=".6"/>'
    '</svg>'
)

_ICON = {
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3"/>',
    "flame": '<path d="M12 2s6 4 6 10a6 6 0 0 1-12 0c0-2.5 1.2-4 2.5-5 .2 2 1 3 2 3.2C10 7.5 11 5 12 2z"/>',
    "gauge": '<path d="M4 17a8 8 0 1 1 16 0"/><path d="m12 17 4-5"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5 9-5z"/><path d="m3 13 9 5 9-5"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="1.6"/><path d="m21 15-5-5L5 21"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    "mail": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m3 7 9 6 9-6"/>',
    "link": '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3A4 4 0 0 0 11 18.7l1-1"/>',
    "building": '<path d="M4 21V5l8-3 8 3v16M9 21v-5h6v5M9 9h.01M15 9h.01M9 13h.01M15 13h.01"/>',
}


def icon(name: str) -> str:
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{_ICON[name]}</svg>'


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{ --bg:#0B2418; --panel:rgba(255,255,255,.06); --panel2:rgba(255,255,255,.09);
  --line:rgba(255,255,255,.08); --line2:rgba(255,255,255,.15);
  --ink:#F3F7F4; --mute:#9DB0A4; --jade:#22C55E; --jade2:#16A34A; --mint:#86EFAC; --gold:#F5C451; --warn:#F5B342; --bad:#F0634F;
  --r-lg:24px; --r-md:16px; --r-sm:11px; }

/* ---------- dasar */
.stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-icons):not(svg *){ font-family:'Plus Jakarta Sans', system-ui, sans-serif; }
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded{ font-family:'Material Symbols Rounded' !important; letter-spacing:normal !important; }
.stApp svg text{ font-family:'Plus Jakarta Sans', sans-serif; }
.stApp h1,.stApp h2,.stApp h3,.stApp h4{ color:var(--ink); letter-spacing:-.02em; font-weight:700; }
h4{ font-size:1.25rem !important; }
.stApp{ color:var(--ink); background:
  radial-gradient(900px 520px at 85% -8%, rgba(34,197,94,.16), transparent 62%),
  radial-gradient(800px 600px at -5% 35%, rgba(132,204,22,.13), transparent 60%), radial-gradient(900px 700px at 60% 110%, rgba(16,185,129,.18), transparent 60%), linear-gradient(180deg,#0E2E1E,#0B2418 50%,#0F2F1F); background-attachment:fixed; }
.block-container,[data-testid="stMainBlockContainer"]{ max-width:1240px !important; margin:0 auto; padding:1rem clamp(1rem,3vw,2rem) 3rem !important; }
footer,#MainMenu,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{ display:none !important; }
header[data-testid="stHeader"]{ background:transparent; height:0; }
[data-testid="stColumn"]{ min-width:0; }
.stApp [data-testid="stMarkdownContainer"] p{ line-height:1.65; margin-bottom:.4rem; }
::selection{ background:var(--jade); color:#04120A; }
::-webkit-scrollbar{ width:10px; height:10px; } ::-webkit-scrollbar-thumb{ background:rgba(255,255,255,.14); border-radius:99px; }
:focus-visible{ outline:2px solid var(--jade) !important; outline-offset:2px; }
hr{ border-color:var(--line) !important; }
.small{ font-size:.85rem; color:var(--mute); }

/* ---------- navbar */
[data-testid="stLayoutWrapper"]:has(> .st-key-navbar), [data-testid="stElementContainer"]:has(> .st-key-navbar), .st-key-navbar{ position:sticky; top:.6rem; z-index:1000; }
[data-testid="stMainBlockContainer"], [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]{ overflow:visible !important; }
.st-key-navbar{ padding:8px 12px 8px 18px; border:1px solid var(--line2); border-radius:18px; margin-bottom:22px;
  background:rgba(12,40,26,.82); backdrop-filter:blur(16px); box-shadow:0 24px 60px -34px #000; }
.st-key-navbar [data-testid="stHorizontalBlock"]{ flex-wrap:nowrap !important; align-items:center; gap:.2rem; }
.st-key-navbar [data-testid="stColumn"]{ min-width:0 !important; display:flex; flex-direction:column; justify-content:center; }
.st-key-navbar [data-testid="stMarkdown"], .st-key-navbar [data-testid="stMarkdownContainer"], .st-key-navbar [data-testid="stElementContainer"]{ margin:0 !important; }
.st-key-navbar .brand{ margin:0; min-height:44px; }
.st-key-navbar button{ background:transparent !important; border:0 !important; box-shadow:none !important; color:var(--mute) !important;
  font-weight:600; padding:.4rem .9rem; border-radius:10px; min-height:44px; display:flex; align-items:center; justify-content:center; }
.st-key-navbar button p{ color:inherit !important; font-size:.92rem; white-space:nowrap; }
.st-key-navbar button:hover{ color:var(--ink) !important; background:rgba(255,255,255,.06) !important; }
[class*="st-key-nav-on-"] button{ color:var(--jade) !important; background:rgba(34,197,94,.13) !important; }
.brand{ display:flex; align-items:center; gap:10px; }
.brand .logo{ width:34px; height:34px; border-radius:10px; display:grid; place-items:center; font-size:17px; color:#04120A;
  background:#FFFFFF; box-shadow:0 8px 22px -8px rgba(255,255,255,.35); }
.brand .nm{ font-size:1.2rem; font-weight:800; letter-spacing:-.02em; color:var(--ink); white-space:nowrap; }
.brand .nm b{ color:var(--jade); font-weight:800; }
@media (max-width:700px){ .brand .nm{ display:none; } .st-key-navbar button{ padding:.35rem .5rem; } }

/* ---------- tombol & input */
div.stButton > button, div.stDownloadButton > button, div.stLinkButton > a{ border-radius:999px; font-weight:700; border:1px solid var(--line2);
  background:var(--panel2); color:var(--ink); padding:.6rem 1.4rem; transition:all .18s ease; }
div.stButton > button:hover, div.stDownloadButton > button:hover, div.stLinkButton > a:hover{ border-color:var(--jade); color:var(--mint); }
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"], div.stFormSubmitButton > button{ background:linear-gradient(140deg,#34D673,#16A34A); border:0; color:#04120A;
  box-shadow:0 14px 30px -12px rgba(34,197,94,.75); }
div.stButton > button[kind="primary"]:hover{ color:#04120A; filter:brightness(1.08); transform:translateY(-1px); }
div.stButton > button[kind="primary"] p{ color:#04120A !important; }
div.stDownloadButton > button{ background:rgba(34,197,94,.1); border-color:rgba(34,197,94,.35); }
[data-testid="stFileUploaderDropzone"]{ border-radius:var(--r-lg); border:1.5px dashed rgba(34,197,94,.55); padding:34px; transition:all .25s;
  background:radial-gradient(500px 160px at 50% 0%,rgba(34,197,94,.12),transparent 70%),rgba(34,197,94,.03); }
[data-testid="stFileUploaderDropzone"]:hover{ border-color:var(--jade); background:radial-gradient(500px 160px at 50% 0%,rgba(34,197,94,.2),transparent 70%),rgba(34,197,94,.06); }
[data-testid="stExpander"]{ border:1px solid var(--line) !important; border-radius:var(--r-md) !important; overflow:hidden; background:var(--panel); }
[data-testid="stExpander"] summary{ font-weight:600; }
[data-testid="stImage"] img{ border-radius:18px; border:1px solid var(--line); box-shadow:0 24px 50px -30px #000; }
[data-testid="stDataFrame"]{ border:1px solid var(--line); border-radius:14px; overflow:hidden; }
[data-baseweb="select"] > div,[data-baseweb="input"] > div,[data-baseweb="textarea"]{ background:rgba(255,255,255,.04) !important; border-radius:var(--r-sm) !important; border-color:var(--line2) !important; }
[data-baseweb="slider"] [role="slider"]{ background:var(--jade) !important; box-shadow:0 0 0 5px rgba(34,197,94,.22); }
div[role="radiogroup"] label{ background:var(--panel); border:1px solid var(--line); border-radius:999px; padding:4px 16px; }
div[role="radiogroup"] label:hover{ border-color:var(--jade); }
[data-testid="stCaptionContainer"]{ color:var(--mute); }

/* ---------- sub-tab: pil */
.stTabs [role="tablist"]{ display:flex; gap:4px; padding:5px; width:fit-content; max-width:100%; background:var(--panel) !important;
  border:1px solid var(--line2) !important; border-radius:999px; overflow-x:auto; scrollbar-width:none; }
.stTabs [role="tablist"]::-webkit-scrollbar{ display:none; }
.stTabs [data-baseweb="tab-list"] > :not([role="tab"]){ display:none !important; }
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"],.stTabs .react-aria-SelectionIndicator{ display:none !important; }
.stTabs [role="tab"]{ height:40px; padding:0 22px; margin:0; border-radius:999px; background:transparent !important; border:0 !important; transition:background .2s; }
.stTabs [role="tab"] p{ color:var(--mute) !important; font-weight:700; font-size:.92rem; margin:0; }
.stTabs [role="tab"]:hover{ background:rgba(255,255,255,.06) !important; }
.stTabs [role="tab"][aria-selected="true"]{ background:var(--jade) !important; }
.stTabs [role="tab"][aria-selected="true"] p{ color:#04120A !important; }
.stTabs [data-baseweb="tab-panel"]{ padding-top:22px; }

/* ---------- hero */
.st-key-hero{ position:relative; overflow:hidden; border-radius:32px; padding:60px 56px; margin-bottom:34px; border:1px solid var(--line2);
  background:radial-gradient(620px 340px at 90% 0%,rgba(34,197,94,.30),transparent 65%),
  radial-gradient(420px 260px at 0% 100%,rgba(34,197,94,.10),transparent 70%), linear-gradient(120deg,#0C2A1B 0%,#12402A 60%,#1B5436 100%);
  box-shadow:0 40px 90px -50px rgba(0,0,0,.9), inset 0 1px 0 rgba(255,255,255,.07); }
.st-key-hero > *{ position:relative; z-index:1; }
.pill{ display:inline-flex; gap:8px; align-items:center; border:1px solid rgba(34,197,94,.4); background:rgba(34,197,94,.1); color:var(--mint);
  border-radius:999px; padding:6px 14px; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
.pill i{ width:7px; height:7px; border-radius:50%; background:var(--jade); box-shadow:0 0 10px var(--jade); }
.h1big{ font-size:clamp(2.3rem,4.8vw,3.9rem); line-height:1.06; font-weight:800; margin:20px 0 16px; letter-spacing:-.035em; }
.h1big em{ font-style:normal; color:var(--jade); }
.lead{ color:#B5C6BC; max-width:540px; line-height:1.7; font-size:1.05rem; margin-bottom:30px; }
.hero-stats{ display:flex; gap:34px; margin-top:26px; flex-wrap:wrap; }
.hero-stats b{ font-size:1.7rem; font-weight:800; display:block; line-height:1.1; }
.hero-stats span{ font-size:.78rem; color:var(--mute); }

.mock{ position:relative; min-height:380px; display:grid; place-items:center; }
.mock-card{ width:min(100%,340px); border-radius:24px; padding:14px; border:1px solid var(--line2);
  background:linear-gradient(160deg,rgba(255,255,255,.09),rgba(255,255,255,.03)); backdrop-filter:blur(10px); box-shadow:0 40px 80px -30px #000; }
.mock-img{ position:relative; aspect-ratio:4/3; border-radius:16px; overflow:hidden; color:#3FBF72;
  background:radial-gradient(circle at 40% 40%,#14442B,#08180F 75%); display:grid; place-items:center; }
.mock-img svg{ width:78%; opacity:.9; }
.mock-img .heat{ position:absolute; left:34%; top:26%; width:46%; height:50%; border-radius:50%; mix-blend-mode:screen;
  background:radial-gradient(circle,rgba(255,80,40,.85),rgba(255,200,40,.45) 45%,transparent 70%); filter:blur(4px); }
.mock-lbl{ display:flex; justify-content:space-between; align-items:baseline; margin:14px 4px 6px; }
.mock-lbl b{ font-size:1.15rem; font-weight:800; } .mock-lbl span{ color:var(--jade); font-weight:800; }
.mock-bar{ height:8px; border-radius:99px; background:rgba(255,255,255,.08); overflow:hidden; margin:0 4px 6px; }
.mock-bar i{ display:block; height:100%; width:94%; border-radius:99px; background:linear-gradient(90deg,#16A34A,#4ADE80); }
.mock-sub{ color:var(--mute); font-size:.76rem; margin:0 4px 4px; }
.fchip{ position:absolute; padding:8px 14px; border-radius:999px; font-size:.78rem; font-weight:700; border:1px solid var(--line2);
  background:rgba(8,18,12,.85); backdrop-filter:blur(10px); box-shadow:0 14px 30px -14px #000; white-space:nowrap; }
.fchip.a{ top:12px; right:-6px; color:var(--mint); } .fchip.b{ bottom:52px; left:-14px; } .fchip.c{ bottom:-4px; right:14px; color:var(--gold); }
@media (prefers-reduced-motion:no-preference){
  .fchip.a{ animation:fl 5s ease-in-out infinite; } .fchip.b{ animation:fl 6s ease-in-out -2s infinite; } .fchip.c{ animation:fl 5.5s ease-in-out -1s infinite; }
  @keyframes fl{ 0%,100%{ transform:translateY(0) } 50%{ transform:translateY(-8px) } }
}
@media (max-width:900px){ .st-key-hero{ padding:32px 22px; border-radius:24px; } .mock{ min-height:340px; margin-top:20px; } .fchip.a{ right:0; } .fchip.b{ left:0; } }

/* ---------- section */
.sec{ text-align:center; max-width:680px; margin:54px auto 26px; }
.sec .pill{ margin-bottom:12px; }
.sec h2{ font-size:clamp(1.7rem,3vw,2.4rem); font-weight:800; margin:0 0 10px; letter-spacing:-.03em; }
.sec p{ color:var(--mute); line-height:1.7; margin:0; }
.sec.left{ text-align:left; margin-left:0; }
.grid3{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
.grid4{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }
.feat,.cls,.flow .f,.member,.tipc{ border:1px solid var(--line); border-radius:var(--r-lg); padding:24px; transition:transform .2s,border-color .2s;
  background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.015)); }
.feat:hover,.cls:hover{ transform:translateY(-3px); border-color:rgba(34,197,94,.45); }
.ico{ width:46px; height:46px; border-radius:14px; display:grid; place-items:center; color:var(--jade); background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.25); margin-bottom:16px; }
.ico svg{ width:22px; height:22px; }
.feat b,.cls b,.flow .f b,.member b,.tipc b{ display:block; font-size:1.02rem; font-weight:700; margin-bottom:6px; }
.feat span,.cls span,.flow .f span,.member span,.tipc span{ color:var(--mute); font-size:.88rem; line-height:1.6; }
.flow{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; counter-reset:s; }
.flow .f{ position:relative; padding-top:30px; }
.flow .f{ text-align:center; }
.flow .f .num{ position:absolute; top:-19px; left:50%; margin-left:-19px; width:38px; height:38px; border-radius:50%; display:grid; place-items:center; font-weight:800; color:#04120A;
  background:linear-gradient(140deg,#4ADE80,#16A34A); box-shadow:0 10px 22px -8px rgba(34,197,94,.7); }
.cls{ border-top:3px solid var(--c); padding:20px 22px; }
.tipc .n{ color:var(--jade); font-weight:800; font-size:1.5rem; margin-bottom:8px; }
.member{ text-align:center; }
.member .av{ width:60px; height:60px; border-radius:50%; margin:0 auto 12px; display:grid; place-items:center; color:#04120A; font-weight:800; font-size:1.2rem;
  background:linear-gradient(140deg,#4ADE80,#16A34A); }
.st-key-ctaband{ border-radius:28px; padding:38px 44px; margin-top:54px; border:1px solid rgba(34,197,94,.35);
  background:radial-gradient(500px 220px at 100% 0%,rgba(34,197,94,.28),transparent 70%),linear-gradient(135deg,#0C2A1A,#07140D); }
.st-key-ctaband h3{ font-size:1.7rem; font-weight:800; margin:0 0 6px; } .st-key-ctaband p{ color:#B5C6BC; margin:0; }
@media (max-width:900px){ .grid3,.grid4,.flow{ grid-template-columns:1fr; } .flow .f{ margin-top:14px; } .st-key-ctaband{ padding:26px 22px; } }
@media (min-width:901px) and (max-width:1100px){ .grid4,.flow{ grid-template-columns:repeat(2,1fr); } }

.pagehead{ padding:8px 0 22px; } .pagehead h1{ font-size:clamp(1.9rem,3.6vw,2.8rem); font-weight:800; margin:12px 0 8px; letter-spacing:-.03em; }
.pagehead p{ color:var(--mute); max-width:640px; line-height:1.7; margin:0; }

/* ---------- komponen hasil */
.card{ border:1px solid var(--line); border-radius:var(--r-lg); padding:22px 24px; box-shadow:0 18px 40px -30px #000;
  background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.015)); }
.card h4{ margin:0 0 8px !important; }
.card.empty{ text-align:center; padding:46px 24px; border:1px dashed var(--line2); background:radial-gradient(500px 200px at 50% 0%,rgba(34,197,94,.09),transparent 70%),var(--panel); }
.card.empty .ic{ width:60px; margin:0 auto 14px; color:var(--jade); opacity:.85; }
.card.empty p{ color:var(--mute); max-width:520px; margin:6px auto 0; line-height:1.6; }
.kpi{ min-width:0; border:1px solid var(--line); border-radius:var(--r-md); padding:18px 20px; height:100%; position:relative; overflow:hidden;
  background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.015)); }
.kpi::before{ content:""; position:absolute; left:0; top:16px; bottom:16px; width:3px; border-radius:3px; background:var(--jade); }
.kpi .v{ font-size:clamp(1.25rem,2.1vw,1.75rem); font-weight:800; line-height:1.15; font-variant-numeric:tabular-nums; overflow-wrap:anywhere; letter-spacing:-.02em; }
.kpi .l{ font-size:.78rem; color:var(--mute); margin-top:6px; line-height:1.4; }
.section-h{ margin:22px 0 10px; } .eyebrow{ font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:var(--jade); font-weight:700; margin-bottom:2px; }
.verdict{ display:flex; gap:24px; align-items:center; justify-content:space-between; border-radius:var(--r-lg); padding:28px 34px; border:1px solid var(--line2);
  margin:6px 0 16px; flex-wrap:wrap; box-shadow:0 30px 60px -40px #000; }
.verdict .left{ display:flex; gap:20px; align-items:center; }
.verdict .mark{ width:56px; height:56px; border-radius:50%; display:grid; place-items:center; color:#04120A; font-weight:800; font-size:1.5rem; flex:none;
  box-shadow:0 0 0 7px rgba(255,255,255,.04), 0 14px 34px -8px currentColor; }
.verdict .k{ font-size:.82rem; letter-spacing:.04em; font-weight:700; text-transform:uppercase; }
.verdict .t{ font-weight:800; font-size:2.1rem; line-height:1.1; margin-top:2px; letter-spacing:-.03em; }
.verdict .s{ color:#B5C6BC; max-width:480px; margin-top:6px; line-height:1.5; }
.verdict svg{ width:200px; height:auto; display:block; }
.bars{ display:flex; flex-direction:column; gap:12px; }
.bar .row{ display:flex; justify-content:space-between; font-size:.92rem; color:var(--mute); } .bar .row .p{ font-variant-numeric:tabular-nums; }
.bar .track{ position:relative; height:10px; border-radius:99px; background:rgba(255,255,255,.07); margin-top:6px; }
.bar .fill{ height:100%; border-radius:99px; background:rgba(255,255,255,.28); }
.bar.top .fill{ background:linear-gradient(90deg,#16A34A,#4ADE80); box-shadow:0 0 16px rgba(34,197,94,.5); }
.bar.top .row{ color:var(--ink); font-weight:700; }
.bars .thr{ position:absolute; top:-4px; bottom:-4px; width:2px; background:var(--gold); border-radius:2px; box-shadow:0 0 8px var(--gold); }
.note{ display:flex; gap:12px; align-items:flex-start; padding:11px 14px; border-radius:var(--r-sm); font-size:.9rem; margin-bottom:8px;
  border:1px solid var(--line); background:var(--panel); color:#CBD7D0; line-height:1.45; }
.note .d{ width:8px; height:8px; border-radius:50%; margin-top:7px; flex:none; }
.note.ok .d{ background:var(--jade); box-shadow:0 0 8px var(--jade); } .note.warn .d{ background:var(--warn); box-shadow:0 0 8px var(--warn); }
.note.bad .d{ background:var(--bad); box-shadow:0 0 8px var(--bad); }
.legend{ margin-top:10px; font-size:.78rem; color:var(--mute); display:flex; align-items:center; gap:8px; } .legend i{ width:14px; height:2px; background:var(--gold); display:inline-block; }
.viz{ border:1px solid var(--line); background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.015)); border-radius:var(--r-lg); padding:20px 22px; height:100%; }
@media (min-width:1100px){ .viz{ min-height:404px; } }
.viz-title{ font-size:1.05rem; font-weight:700; margin:0 0 2px; } .viz-sub{ font-size:.8rem; color:var(--mute); margin-bottom:10px; line-height:1.4; }
.viz svg{ width:100%; height:auto; display:block; max-height:300px; }
.fgrid{ display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
.fgrid div{ height:92px; border-radius:10px; display:flex; flex-direction:column; align-items:center; justify-content:center; border:1px solid var(--line); font-size:1.1rem; font-weight:700; }
.fgrid div small{ font-size:.62rem; color:var(--mute); font-weight:500; }
.meter{ margin-top:14px; } .meter .row{ display:flex; justify-content:space-between; font-size:.82rem; color:#CBD7D0; } .meter .row b{ color:var(--ink); }
.meter .bar{ height:7px; border-radius:7px; background:rgba(255,255,255,.07); margin-top:7px; overflow:hidden; }
.meter .bar i{ display:block; height:100%; border-radius:7px; background:linear-gradient(90deg,#16A34A,#F5C451); }
.steps{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:16px; }
.step{ border:1px solid var(--line); background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.015)); border-radius:var(--r-lg); padding:20px 22px; }
.step .n{ color:var(--jade); font-size:1.7rem; font-weight:800; line-height:1; } .step b{ display:block; margin:10px 0 4px; } .step span{ font-size:.85rem; color:var(--mute); line-height:1.5; }
@media (max-width:760px){ .steps{ grid-template-columns:1fr; } .verdict{ padding:22px; } .verdict .t{ font-size:1.5rem; } .verdict svg{ width:150px; } }
.legend-dots{ display:flex; flex-wrap:wrap; gap:6px 14px; margin-top:12px; font-size:.82rem; color:var(--mute); }
.legend-dots i{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
.rt{ width:100%; border-collapse:collapse; font-size:.92rem; } .rt th{ text-align:left; color:var(--jade); font-weight:700; padding:.65rem .7rem; border-bottom:1px solid var(--line2); }
.rt td{ padding:.7rem; border-bottom:1px solid var(--line); color:#CBD7D0; vertical-align:top; line-height:1.45; }
.tg{ border-radius:999px; padding:.15rem .7rem; font-size:.78rem; font-weight:700; white-space:nowrap; }
.tg.ok{ background:rgba(34,197,94,.16); color:#7FE3A8; } .tg.no{ background:rgba(245,179,66,.16); color:#F5C97A; }
@media (prefers-reduced-motion:no-preference){ .bar .fill{ transition:width .7s cubic-bezier(.2,.7,.2,1); } }

/* ---------- footer */
.st-key-footer{ position:relative; margin-top:80px; padding:46px 48px 22px; border-radius:30px; overflow:hidden;
  border:1px solid rgba(155,214,92,.28);
  background:radial-gradient(520px 260px at 0% 0%,rgba(74,222,128,.16),transparent 70%),radial-gradient(480px 240px at 100% 100%,rgba(155,214,92,.10),transparent 70%),linear-gradient(160deg,#10361F,#0A2415);
  box-shadow:0 40px 90px -50px #000, inset 0 1px 0 rgba(255,255,255,.08); }
.st-key-footer::before{ content:""; position:absolute; left:48px; right:48px; top:0; height:2px; background:linear-gradient(90deg,transparent,#4ADE80,#9BD65C,transparent); }
.st-key-footer [data-testid="stHorizontalBlock"]{ gap:2.5rem !important; align-items:flex-start; flex-wrap:nowrap !important; }
.st-key-footer [data-testid="stColumn"]{ min-width:0 !important; }
.st-key-footer [data-testid="stVerticalBlock"]{ gap:.1rem !important; }
@media (max-width:800px){ .st-key-footer [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; } .st-key-footer [data-testid="stColumn"]{ min-width:45% !important; } }
.st-key-footer [data-testid="stMarkdown"], .st-key-footer [data-testid="stElementContainer"]{ margin:0 !important; }
.fcol h6{ margin:4px 0 16px; font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; color:#4ADE80; font-weight:800; }
.fcol p{ color:#B5C6BC; font-size:.9rem; line-height:1.75; margin:14px 0 18px; max-width:38ch; }
.fcol .row{ display:flex; gap:12px; align-items:flex-start; color:#DCE8E1; font-size:.9rem; line-height:1.55; margin-bottom:14px; }
.fcol .row i{ flex:none; width:32px; height:32px; border-radius:10px; display:grid; place-items:center; background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.12); }
.fcol .row svg{ width:16px; height:16px; stroke:#7FE3A8; fill:none; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }
.fcol .row div{ min-width:0; overflow-wrap:anywhere; }
.fcol .row small{ display:block; color:#8FA699; font-size:.74rem; margin-bottom:1px; }
.fchips{ display:flex; flex-wrap:wrap; gap:8px; }
.fchips span{ padding:5px 12px; border-radius:999px; font-size:.76rem; font-weight:700; color:#CFF3DC; background:rgba(74,222,128,.12); border:1px solid rgba(74,222,128,.28); }
.fcol .kv{ display:flex; justify-content:space-between; gap:14px; padding:9px 0; border-bottom:1px dashed rgba(255,255,255,.14); font-size:.88rem; color:#B5C6BC; }
.fcol .kv b{ color:#fff; font-weight:700; }
.st-key-footer button{ background:transparent !important; border:0 !important; box-shadow:none !important; padding:6px 0 !important; min-height:0 !important; justify-content:flex-start !important; color:#DCE8E1 !important; }
.st-key-footer button p{ color:inherit !important; font-size:.92rem; }
.st-key-footer button:hover{ color:#4ADE80 !important; transform:translateX(4px); }
.st-key-footer button p::before{ content:"→"; margin-right:10px; color:#4ADE80; }
.fbottom{ margin-top:30px; padding-top:18px; border-top:1px solid rgba(255,255,255,.14); display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; font-size:.8rem; color:#8FA699; }
.fbottom b{ color:#CFE3D6; font-weight:600; }
@media (max-width:900px){ .st-key-footer{ padding:34px 24px 20px; } }
.art img{ width:100%; max-width:520px; display:block; margin:0 auto; filter:drop-shadow(0 30px 30px rgba(0,0,0,.3)); }
.small-art img{ max-width:420px; }
.st-key-studio{ border:1px solid rgba(155,214,92,.3); border-radius:32px; padding:34px; background:linear-gradient(120deg,#0F3322,#18492F); box-shadow:0 40px 80px -50px #000; }
.studio-h{ font-size:clamp(1.5rem,2.6vw,2.1rem); font-weight:800; line-height:1.2; margin-bottom:6px; }
@media (max-width:900px){ .st-key-studio{ padding:20px; } }
@media (prefers-reduced-motion:no-preference){
  @supports (animation-timeline: view()){
    @keyframes reveal{ from{ opacity:0; transform:translateY(56px) scale(.95) } to{ opacity:1; transform:none } }
    .sec,.feat,.cls,.flow .f,.member,.tipc,.kpi,.step,.viz,.card,.st-key-ctaband,.site-footer{
      animation:reveal linear both; animation-timeline:view(); animation-range:entry 0% entry 70%; }
  }
}
.stApp .h1big,.stApp .h1big em{ color:#FFFFFF; }
.fchip.b{ bottom:-4px; left:0; }
/* ---------- header putih */
.stApp .st-key-navbar button, .stApp .st-key-navbar button p{ color:#FFFFFF !important; }
.stApp [class*="st-key-nav-on-"] button{ background:rgba(255,255,255,.18) !important; }
.stApp .brand .nm, .stApp .brand .nm b, .stApp .st-key-navbar .brand *{ color:#FFFFFF !important; }
/* ---------- grid lebih menonjol */
.stApp .feat,.stApp .cls,.stApp .flow .f,.stApp .member,.stApp .tipc{ background:linear-gradient(160deg,#235C3D,#17432C);
  border:1px solid rgba(167,243,190,.38); box-shadow:0 22px 40px -24px rgba(0,0,0,.75), inset 0 1px 0 rgba(255,255,255,.12); }
.stApp .cls{ border-top:4px solid var(--c); }
.stApp .feat span,.stApp .cls span,.stApp .flow .f span,.stApp .member span,.stApp .tipc span{ color:#E3EFE7; }
.stApp .feat .ico{ color:#fff; background:rgba(255,255,255,.14); border-color:rgba(255,255,255,.28); }
.stApp .feat:hover,.stApp .cls:hover,.stApp .flow .f:hover,.stApp .member:hover,.stApp .tipc:hover{ translate:0 -8px; border-color:#86EFAC; box-shadow:0 30px 50px -22px rgba(0,0,0,.8),0 0 0 1px #86EFAC; }
.stApp .feat,.stApp .cls,.stApp .flow .f,.stApp .member,.stApp .tipc{ transition:translate .25s, border-color .25s, box-shadow .25s; }
@media (prefers-reduced-motion:no-preference){
  @supports (animation-timeline: view()){
    @keyframes rise{ from{ opacity:0; transform:translateY(90px) scale(.85) } to{ opacity:1; transform:none } }
    .stApp .feat,.stApp .cls,.stApp .flow .f,.stApp .member,.stApp .tipc{ animation:rise linear both; animation-timeline:view(); animation-range:entry 0% cover 28%; }
    .stApp :is(.grid3,.grid4,.flow) > :nth-child(3n+2){ animation-range:entry 12% cover 32%; }
    .stApp :is(.grid3,.grid4,.flow) > :nth-child(3n){ animation-range:entry 24% cover 36%; }
  }
}

/* ---------- responsif ponsel */
[data-testid="stMain"]{ overflow-x:hidden; }
@media (max-width:760px){
  .block-container,[data-testid="stMainBlockContainer"]{ padding:.7rem .8rem 2rem !important; }
  [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"]{ display:none !important; }
  [data-testid="stLayoutWrapper"]:has(> .st-key-navbar), [data-testid="stElementContainer"]:has(> .st-key-navbar), .st-key-navbar{ top:.4rem !important; }
  /* kolom biasa menumpuk */
  [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; row-gap:.9rem; }
  [data-testid="stColumn"]{ min-width:100% !important; flex:1 1 100% !important; }
  /* navbar: logo ringkas + 4 menu sejajar */
  .st-key-navbar{ padding:6px 8px; border-radius:16px; margin-bottom:14px; }
  .st-key-navbar [data-testid="stHorizontalBlock"]{ flex-wrap:nowrap !important; gap:2px !important; row-gap:0; }
  .st-key-navbar [data-testid="stColumn"]{ min-width:0 !important; flex:1 1 0 !important; }
  .st-key-navbar [data-testid="stColumn"]:first-child{ flex:0 0 46px !important; }
  .st-key-navbar .brand{ min-height:40px; }
  .st-key-navbar button{ padding:.3rem .15rem !important; min-height:40px !important; border-radius:10px !important; }
  .st-key-navbar button p, .stApp .st-key-navbar button p{ font-size:.74rem !important; }
  /* hero */
  .st-key-hero{ padding:26px 18px !important; border-radius:22px !important; margin-bottom:22px !important; }
  .stApp .h1big{ font-size:2rem !important; line-height:1.1 !important; overflow-wrap:break-word; }
  .lead{ font-size:.98rem; margin-bottom:22px; }
  .mock{ min-height:0 !important; margin-top:8px !important; }
  .fchip.a{ right:0 !important; } .fchip.b{ left:0 !important; }
  /* judul seksi dan kartu */
  .sec h2, .sec .h2{ font-size:1.55rem !important; }
  .grid3,.grid4,.flow,.steps{ grid-template-columns:1fr !important; }
  .kpi .v{ font-size:1.35rem; }
  .stApp .feat,.stApp .cls,.stApp .flow .f,.stApp .member,.stApp .tipc{ animation:none !important; opacity:1 !important; transform:none !important; }
  .stApp .feat:hover,.stApp .cls:hover,.stApp .flow .f:hover,.stApp .member:hover,.stApp .tipc:hover{ translate:none; }
  /* footer */
  .st-key-footer{ padding:30px 20px 18px !important; margin-top:50px; border-radius:24px; }
  .st-key-footer [data-testid="stHorizontalBlock"]{ gap:1.4rem !important; }
  .st-key-footer [data-testid="stColumn"]{ min-width:100% !important; }
  .fbottom{ flex-direction:column; }
  /* tab Analisis/Batch/Riwayat bisa digeser */
  [role="tablist"]{ overflow-x:auto; scrollbar-width:none; }
  iframe{ max-width:100% !important; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def hero_bg_css() -> str:
    """Bila ada assets/hero.(jpg|png|webp), pakai sebagai foto latar hero."""
    for ext in ("jpg", "jpeg", "png", "webp"):
        p = PROJECT_DIR / "assets" / f"hero.{ext}"
        if p.exists():
            try:
                im = Image.open(p).convert("RGB")
                im.thumbnail((1600, 1600))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=78)
                uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                return (".st-key-hero{background:linear-gradient(100deg,rgba(4,12,8,.96) 0%,rgba(4,12,8,.78) 45%,rgba(4,12,8,.35) 100%),"
                        f"url({uri}) center/cover !important;}}")
            except Exception:  # noqa: BLE001
                return ""
    return ""


_bg = hero_bg_css()
if _bg:
    st.markdown(f"<style>{_bg}</style>", unsafe_allow_html=True)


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


def go(page: str) -> None:
    S["page"] = page


# ======================================================= model & analisis
@st.cache_resource(show_spinner="Memuat model…")
def load_predictor(model_dir: str) -> TeaLeafPredictor:
    return TeaLeafPredictor(Path(model_dir))


@st.cache_resource
def get_lock() -> threading.Lock:
    return threading.Lock()


@st.cache_data(show_spinner=False, max_entries=24)
def analyze(data: bytes, model_dir: str) -> dict:
    """Prediksi + peta Grad-CAM mentah (opasitas/colormap bisa diatur di UI)."""
    p, t0 = load_predictor(model_dir), time.perf_counter()
    with get_lock():
        try:
            pil = p._load_image(data).resize((p.image_size, p.image_size))
            tensor = p.transform(pil).unsqueeze(0).to(p.device)
            cam, logits = p._gradcam(tensor)
            probs = softmax(logits.detach().cpu().numpy()[0].astype(np.float64))
            out = {"probs": probs.tolist(), "cam": np.asarray(cam, dtype=np.float32), "base": np.asarray(pil), "fixed": None}
        except Exception:  # noqa: BLE001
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
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{GOLD}" stroke-width="3" stroke-linecap="round"/>'
        f'<text x="{cx}" y="{cy - 10}" text-anchor="middle" font-size="34" font-weight="800" fill="{INK}">{conf * 100:.0f}%</text>'
        f'<text x="{cx}" y="{cy + 10}" text-anchor="middle" font-size="10" fill="{MUTE}" letter-spacing="1">Ambang {thr * 100:.0f}%</text></svg>'
    )


def verdict_html(d: dict, thr: float) -> str:
    meta = STATUS[d["status"]]
    c = meta["color"]
    label = LABELS.get(d["label"], d["label"])
    title = meta["title"] if d["status"] == "rejected_non_tea" else label
    if d["status"] == "uncertain":
        title = f"Terdekat: {label}"
    return (
        f'<div class="verdict" style="background:radial-gradient(500px 200px at 0% 0%,{c}30,transparent 70%),rgba(255,255,255,.03);border-color:{c}55">'
        f'<div class="left"><div class="mark" style="background:{c};color:#04120A">{meta["mark"]}</div>'
        f'<div><div class="k" style="color:{c}">{esc(meta["title"])}</div><div class="t">{esc(title)}</div>'
        f'<div class="s">{esc(meta["text"])}</div></div></div>{gauge_svg(d["conf"], thr, c)}</div>'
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
            f'<span class="p">{pct:.1f}%</span></div><div class="track"><div class="fill" style="width:{pct:.1f}%"></div>{marker}</div></div>')
    return '<div class="bars">' + "".join(rows) + '</div><div class="legend"><i></i>Ambang keputusan</div>'


SHORT = {"algal_spot": "Alga", "brown_blight": "H. cokelat", "gray_blight": "H. abu", "healthy": "Sehat",
         "helopeltis": "Helopeltis", "red_spot": "B. merah", "non_tea": "Non-teh"}


def radar_svg(probs, names, top_idx: int) -> str:
    n, cx, cy, R = len(names), 170, 150, 96
    ang = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
    pt = lambda a, r: (cx + r * math.cos(a), cy + r * math.sin(a))  # noqa: E731
    rings = "".join(
        '<polygon points="' + " ".join(f"{pt(a, R * f)[0]:.1f},{pt(a, R * f)[1]:.1f}" for a in ang) +
        f'" fill="none" stroke="rgba(255,255,255,{.16 if f == 1 else .08})" stroke-width="1"/>' for f in (.25, .5, .75, 1))
    spokes = "".join(f'<line x1="{cx}" y1="{cy}" x2="{pt(a, R)[0]:.1f}" y2="{pt(a, R)[1]:.1f}" stroke="rgba(255,255,255,.08)"/>' for a in ang)
    poly = " ".join(f"{pt(a, R * max(0.02, float(probs[i])))[0]:.1f},{pt(a, R * max(0.02, float(probs[i])))[1]:.1f}" for i, a in enumerate(ang))
    dots = "".join(
        f'<circle cx="{pt(a, R * max(0.02, float(probs[i])))[0]:.1f}" cy="{pt(a, R * max(0.02, float(probs[i])))[1]:.1f}" '
        f'r="{5 if i == top_idx else 3}" fill="{GOLD if i == top_idx else ACC}"/>' for i, a in enumerate(ang))
    labels = ""
    for i, a in enumerate(ang):
        x, y = pt(a, R + 18)
        c = math.cos(a)
        anchor = "middle" if abs(c) < .25 else ("start" if c > 0 else "end")
        hi = i == top_idx
        labels += (f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" font-size="11" fill="{INK if hi else MUTE}" '
                   f'font-weight="{700 if hi else 500}">{esc(SHORT.get(names[i], names[i]))}</text>')
    return (f'<svg viewBox="0 0 340 300" role="img" aria-label="Radar probabilitas kelas">{rings}{spokes}'
            f'<polygon points="{poly}" fill="rgba(34,197,94,.28)" stroke="{ACC}" stroke-width="2" stroke-linejoin="round"/>{dots}{labels}</svg>')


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
            out += (f'<div style="background:rgba(34,197,94,{a:.2f});border-color:rgba(34,197,94,{min(1, a + .2):.2f})">'
                    f'{share[r, c] * 100:.0f}%<small>{names[r][c]}</small></div>')
    return f'<div class="fgrid">{out}</div>'


def attention_card_html(cam: np.ndarray) -> str:
    st_ = attention_stats(cam)
    cx, cy = 10 + 180 * st_["cx"], 10 + 120 * st_["cy"]
    grid = "".join(f'<line x1="{10 + 60 * k}" y1="10" x2="{10 + 60 * k}" y2="130" stroke="rgba(255,255,255,.07)"/>' for k in (1, 2))
    grid += "".join(f'<line x1="10" y1="{10 + 40 * k}" x2="190" y2="{10 + 40 * k}" stroke="rgba(255,255,255,.07)"/>' for k in (1, 2))
    svg = (f'<svg viewBox="0 0 200 140" role="img" aria-label="Pusat perhatian model" style="max-height:150px">'
           f'<rect x="10" y="10" width="180" height="120" rx="10" fill="rgba(255,255,255,.025)" stroke="rgba(255,255,255,.16)"/>{grid}'
           f'<line x1="{cx:.1f}" y1="10" x2="{cx:.1f}" y2="130" stroke="rgba(245,196,81,.35)" stroke-dasharray="3 3"/>'
           f'<line x1="10" y1="{cy:.1f}" x2="190" y2="{cy:.1f}" stroke="rgba(245,196,81,.35)" stroke-dasharray="3 3"/>'
           f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="14" fill="rgba(34,197,94,.2)"/><circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{GOLD}"/></svg>')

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
            f'<text x="60" y="62" text-anchor="middle" font-size="22" font-weight="800" fill="{INK}">{esc(big)}</text>'
            f'<text x="60" y="76" text-anchor="middle" font-size="7" fill="{MUTE}" letter-spacing=".6">{esc(small)}</text></svg>')


def viz_card(title: str, sub: str, body: str) -> str:
    return f'<div class="viz"><div class="viz-title">{esc(title)}</div><div class="viz-sub">{esc(sub)}</div>{body}</div>'


def kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div></div>'


def section(eyebrow: str, title: str) -> None:
    st.markdown(f'<div class="section-h"><div class="eyebrow">{esc(eyebrow)}</div><h4 style="margin:0">{esc(title)}</h4></div>', unsafe_allow_html=True)


def sec_head(pill: str, title: str, sub: str = "", left: bool = False) -> None:
    st.markdown(f'<div class="sec{" left" if left else ""}"><span class="pill"><i></i>{esc(pill)}</span><h2>{esc(title)}</h2>'
                f'{f"<p>{esc(sub)}</p>" if sub else ""}</div>', unsafe_allow_html=True)


def page_head(pill: str, title: str, sub: str) -> None:
    st.markdown(f'<div class="pagehead"><span class="pill"><i></i>{esc(pill)}</span><h1>{esc(title)}</h1><p>{esc(sub)}</p></div>', unsafe_allow_html=True)


def empty_card(title: str, text: str) -> None:
    st.markdown(f'<div class="card empty"><div class="ic">{LEAF_SVG}</div><h4>{esc(title)}</h4><p>{esc(text)}</p></div>', unsafe_allow_html=True)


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
    hist = S.setdefault("history", [])
    for e in hist:
        if e["hash"] == h:
            e.update(label=d["label"], status=d["status"], conf=d["conf"], threshold=thr)
            return
    names = P.class_names
    hist.insert(0, {"hash": h, "time": datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "file": name,
                    "label": d["label"], "status": d["status"], "conf": d["conf"], "threshold": thr,
                    "thumb": thumb or data_uri(load_display(data), "JPEG", 96), "probs": {n: float(probs[i]) for i, n in enumerate(names)}})
    del hist[MAX_HISTORY:]


def build_report(name: str, d: dict, probs, thr: float, orig_uri: str, cam_uri: str | None, quality, model: str) -> str:
    names = P.class_names
    meta = STATUS[d["status"]]
    rows = "".join(f"<tr><td>{esc(LABELS.get(names[i], names[i]))}</td><td style='text-align:right'>{probs[i] * 100:.1f}%</td></tr>"
                   for i in np.argsort(-np.asarray(probs)))
    notes = "".join(f"<li>{esc(t)}</li>" for _, t in quality)
    k = KNOWLEDGE.get(d["label"], {})
    acts = "".join(f"<li>{esc(a)}</li>" for a in k.get("actions", []))
    cam_block = f"<div><h3>Grad-CAM</h3><img src='{cam_uri}'></div>" if cam_uri else ""
    return f"""<!doctype html><html lang="id"><meta charset="utf-8"><title>Laporan {esc(name)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:860px;margin:40px auto;padding:0 24px;color:#10241F;line-height:1.55}}
h1{{margin:0;font-weight:800}} h3{{font-size:.8rem;letter-spacing:.14em;text-transform:uppercase;color:#15803D}}
.badge{{display:inline-block;padding:6px 16px;border-radius:99px;color:#fff;background:{meta['color']};font:600 .9rem system-ui}}
.imgs{{display:flex;gap:18px;flex-wrap:wrap}} img{{width:320px;border-radius:14px}} table{{border-collapse:collapse;width:340px}}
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
    cols, W, base = [ACC, GOLD, "#6FA8DC"], 640, 210
    out = f'<svg viewBox="0 0 {W} 250" role="img" aria-label="Akurasi per skenario">'
    for g in (25, 50, 75, 100):
        y = base - g * 1.7
        out += f'<line x1="34" x2="{W}" y1="{y}" y2="{y}" stroke="rgba(255,255,255,.08)"/><text x="2" y="{y + 4}" font-size="10" fill="{MUTE}">{g}</text>'
    gw = (W - 50) / len(models)
    for i, m in enumerate(models):
        x0 = 50 + i * gw + (gw - 132) / 2
        for j, k in enumerate("ABC"):
            h = m[k] * 1.7
            out += (f'<rect x="{x0 + j * 46:.1f}" y="{base - h:.1f}" width="38" height="{h:.1f}" rx="6" fill="{cols[j]}"/>'
                    f'<text x="{x0 + j * 46 + 19:.1f}" y="{base - h - 6:.1f}" text-anchor="middle" font-size="11" fill="{INK}" font-weight="700">{m[k]:.0f}</text>')
        out += f'<text x="{50 + i * gw + gw / 2:.1f}" y="234" text-anchor="middle" font-size="12" fill="{MUTE}">{esc(m["n"])}</text>'
    leg = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in zip(cols, ["A: dalam dataset (Kaggle)", "B: lintas dataset (Mendeley)", "C: augmentasi kuat (Mendeley)"]))
    return out + f'</svg><div class="legend-dots">{leg}</div>'


def curve_svg(curve, thr: float) -> str:
    X = lambda c: 40 + (c - 0.55) / 0.35 * 580  # noqa: E731
    Y = lambda a: 210 - (a - 0.86) / 0.12 * 190  # noqa: E731
    pts = " ".join(f"{X(c):.1f},{Y(a):.1f}" for _, c, a in curve)
    dots = "".join(f'<circle cx="{X(c):.1f}" cy="{Y(a):.1f}" r="3.5" fill="{ACC}"/>' for _, c, a in curve)
    t, c, a = min(curve, key=lambda r: abs(r[0] - thr))
    grid = "".join(f'<line x1="40" x2="620" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="rgba(255,255,255,.08)"/><text x="2" y="{Y(v) + 4:.1f}" font-size="10" fill="{MUTE}">{v * 100:.0f}</text>' for v in (.88, .92, .96))
    return (f'<svg viewBox="0 0 640 250" role="img" aria-label="Coverage dan selective accuracy">{grid}'
            f'<polyline points="{pts}" fill="none" stroke="{ACC}" stroke-width="3" stroke-linejoin="round"/>{dots}'
            f'<circle cx="{X(c):.1f}" cy="{Y(a):.1f}" r="9" fill="none" stroke="{GOLD}" stroke-width="2.5"/>'
            f'<text x="{X(c):.1f}" y="{Y(a) - 14:.1f}" text-anchor="middle" font-size="11" fill="{GOLD}" font-weight="700">τ = {t:.2f}</text>'
            f'<text x="330" y="240" text-anchor="middle" font-size="11" fill="{MUTE}">Coverage: proporsi foto yang diterima (%)  →  lebih banyak</text></svg>')


# ================================================================ muat model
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
if S.get("model_key") not in MODEL_DIRS:
    S["model_key"] = next(iter(MODEL_DIRS))
MKEY: str = S["model_key"]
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

S.setdefault("page", "beranda")


# ================================================================ navbar
with st.container(key="navbar"):
    cols = st.columns([2.6, 1, 1.2, 1, 1], vertical_alignment="center")
    cols[0].markdown('<div class="brand"><div class="logo">🍃</div><div class="nm">Teh<b>Scope</b></div></div>', unsafe_allow_html=True)
    for col, (pid, label) in zip(cols[1:], PAGES):
        with col:
            with st.container(key=f"nav-{'on' if S['page'] == pid else 'off'}-{pid}"):
                st.button(label, key=f"navbtn_{pid}", on_click=go, args=(pid,), **FULL)


# ================================================================ HALAMAN: BERANDA
def page_home() -> None:
    with st.container(key="hero"):
        c1, c2 = st.columns([1.1, 1], gap="large", vertical_alignment="center")
        with c1:
            st.markdown('<span class="pill"><i></i>Next-gen Agrotech · Computer Vision</span>'
                        '<div class="h1big">Selamatkan Kebun Teh Anda dari <em>Penyakit Daun</em></div>'
                        '<p class="lead">Deteksi penyakit, hama, atau daun non-teh dari satu foto dengan AI Vision. '
                        'Setiap hasil disertai peta Grad-CAM dan tingkat keyakinan yang transparan, agar keputusan di kebun lebih cepat dan tepat.</p>',
                        unsafe_allow_html=True)
            b1, b2, _ = st.columns([1.2, 1.2, 1])
            b1.button("Mulai Analisis →", type="primary", key="cta_start", on_click=go, args=("uji",), **FULL)
            b2.button("Pelajari lebih lanjut", key="cta_about", on_click=go, args=("tentang",), **FULL)
            st.markdown(f'<div class="hero-stats"><div><b>{len(NAMES)}</b><span>Kelas kondisi</span></div>'
                        f'<div><b>{predictor.image_size}px</b><span>Ukuran input</span></div>'
                        f'<div><b>{esc(predictor.model_name)}</b><span>Arsitektur model {esc(VERSION)}</span></div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(
                f'<div class="mock"><div class="mock-card"><div class="mock-img">{LEAF_SVG}<div class="heat"></div></div>'
                '<div class="mock-lbl"><b>Hawar cokelat</b><span>94%</span></div><div class="mock-bar"><i></i></div>'
                '<div class="mock-sub">Contoh tampilan hasil analisis</div></div>'
                '<div class="fchip a">✓ Prediksi diterima</div><div class="fchip b">Grad-CAM aktif</div>'
                f'<div class="fchip c">{len(NAMES)} kelas kondisi</div></div>', unsafe_allow_html=True)

    sec_head("Fitur", "Semua yang Anda butuhkan untuk memantau daun teh",
             "Dari satu foto sampai laporan, tanpa keahlian teknis.")
    feats = [("scan", f"Deteksi {len(NAMES)} kondisi", "Penyakit, hama, daun sehat, dan penolakan foto bukan daun teh dalam satu model."),
             ("flame", "Grad-CAM transparan", "Peta panas menunjukkan bagian daun yang menjadi dasar prediksi model."),
             ("gauge", "Ambang keyakinan", "Bila model ragu, hasilnya 'Belum yakin' dan meminta foto ulang, bukan menebak."),
             ("layers", "Analisis massal", f"Proses hingga {MAX_BATCH} foto sekaligus lalu unduh hasilnya sebagai CSV."),
             ("image", "Cek kualitas foto", "Ketajaman, pencahayaan, dan resolusi diperiksa agar Anda tahu seberapa layak fotonya."),
             ("file", "Laporan siap unduh", "Simpan hasil sebagai laporan HTML, JSON, atau gambar Grad-CAM.")]
    st.markdown('<div class="grid3">' + "".join(
        f'<div class="feat"><div class="ico">{icon(i)}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>' for i, t, s in feats) + '</div>', unsafe_allow_html=True)

    sec_head("Cara kerja", "Dari foto sampai keputusan dalam hitungan detik")
    flow = [("Unggah foto", "Ambil dari kamera atau pilih file JPG, PNG, WEBP, BMP hingga 10 MB."),
            ("Praproses & klasifikasi", f"Foto diubah ke {predictor.image_size}×{predictor.image_size} px, lalu {predictor.model_name} menghitung probabilitas {len(NAMES)} kelas."),
            ("Ambang keputusan", f"Confidence ≥ {predictor.threshold:.2f} diterima, di bawahnya 'belum yakin', dan foto non-teh ditolak."),
            ("Penjelasan & laporan", "Grad-CAM menunjukkan area yang dilihat model, lengkap dengan langkah umum dan laporan unduhan.")]
    st.markdown('<div class="flow">' + "".join(
        f'<div class="f"><div class="num">{n}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>' for n, (t, s) in enumerate(flow, 1)) + '</div>', unsafe_allow_html=True)

    sec_head("Cakupan", "Kondisi yang dapat dikenali")
    st.markdown('<div class="grid4">' + "".join(
        f'<div class="cls" style="--c:{CLASS_COLOR.get(n, ACC)}"><b>{esc(LABELS.get(n, n))}</b>'
        f'<span>{esc((KNOWLEDGE[n]["signs"] or [KNOWLEDGE[n]["cause"]])[0])}</span></div>' for n in NAMES if n in KNOWLEDGE) + '</div>', unsafe_allow_html=True)

    sec_head("Tips", "Agar hasil lebih akurat")
    st.markdown('<div class="grid4">' + "".join(
        f'<div class="tipc"><div class="n">{n}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>' for n, t, s in PHOTO_TIPS) + '</div>', unsafe_allow_html=True)

    with st.container(key="ctaband"):
        a, b = st.columns([2.4, 1], gap="large", vertical_alignment="center")
        a.markdown("<h3>Siap memeriksa daun teh Anda?</h3><p>Unggah satu foto dan lihat hasilnya langsung, gratis dan tanpa daftar.</p>", unsafe_allow_html=True)
        b.button("Coba sekarang →", type="primary", key="cta_bottom", on_click=go, args=("uji",), **FULL)


# ================================================================ HALAMAN: UJI COBA
def page_test() -> None:
    page_head("Uji Coba", "Analisis daun teh Anda",
              "Unggah satu foto atau banyak foto sekaligus. Hasil lengkap dengan Grad-CAM, probabilitas, dan penilaian kualitas foto.")

    thr, use_cam = float(predictor.threshold), True
    if str(cfg.get("run_mode", "")).lower() == "quick":
        st.warning("Model ini berasal dari mode quick di notebook dan hanya untuk uji pipeline. Jangan dipakai untuk hasil penelitian.")

    tab_one, tab_batch, tab_hist = st.tabs(["Analisis", "Batch", "Riwayat"])

    # ---------------------------------------------------------- analisis
    with tab_one:
        slot = st.container(key="studio")
        with slot:
            left_in, right_art = st.columns([1.1, 1], gap="large", vertical_alignment="center")
            with left_in:
                st.markdown('<div class="studio-h">Periksa daun teh sekarang</div>'
                            '<p class="small">Pilih foto, analisis langsung berjalan.</p>', unsafe_allow_html=True)
                src = st.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True, label_visibility="collapsed")
                up = (st.file_uploader("Seret foto daun ke sini atau pilih file", type=ALLOWED_TYPES, key="single_up")
                      if src == "Unggah file" else st.camera_input("Ambil foto daun"))
            with right_art:
                st.markdown(
                    f'<div class="mock"><div class="mock-card"><div class="mock-img">{LEAF_SVG}<div class="heat"></div></div>'
                    '<div class="mock-lbl"><b>Hawar cokelat</b><span>94%</span></div><div class="mock-bar"><i></i></div>'
                    '<div class="mock-sub">Contoh tampilan hasil analisis</div></div>'
                    '<div class="fchip a">✓ Prediksi diterima</div><div class="fchip b">Grad-CAM aktif</div>'
                    f'<div class="fchip c">{len(NAMES)} kelas kondisi</div></div>', unsafe_allow_html=True)
        if up is None:
            sec_head("Panduan foto", "Foto yang bagus, hasil lebih tepat")
            st.markdown('<div class="grid4">' + "".join(
                f'<div class="tipc"><div class="n">{n}</div><b>{esc(t)}</b><span>{esc(x)}</span></div>' for n, t, x in PHOTO_TIPS)
                + '</div>', unsafe_allow_html=True)
            sec_head("Dikenali", "Kondisi yang akan diperiksa")
            st.markdown('<div class="grid4">' + "".join(
                f'<div class="cls" style="--c:{CLASS_COLOR.get(n, ACC)}"><b>{esc(LABELS.get(n, n))}</b>'
                f'<span>{esc(KNOWLEDGE[n]["signs"][0])}</span></div>' for n in NAMES if n in KNOWLEDGE) + '</div>', unsafe_allow_html=True)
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
                    return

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
                    overlay_arr = None

                    def tile(img, caption):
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
                    st.markdown("".join(f"<div class='note {lv}'><span class='d'></span><span>{esc(tx)}</span></div>" for lv, tx in quality), unsafe_allow_html=True)

                st.write("")
                if cam is not None:
                    v1, v2, v3 = st.columns(3, gap="large")
                else:
                    v1, v2 = st.columns(2, gap="large")
                    v3 = None
                with v1:
                    st.markdown(viz_card("Profil kelas", "Semakin jauh titik dari pusat, semakin tinggi probabilitasnya.", radar_svg(probs, NAMES, d["idx"])), unsafe_allow_html=True)
                with v2:
                    if cam is not None:
                        st.markdown(viz_card("Peta fokus 3×3", "Porsi perhatian Grad-CAM tiap area foto. Lebih pekat = lebih diperhatikan.", focus_grid_html(cam)), unsafe_allow_html=True)
                    else:
                        st.markdown(viz_card("Peta fokus", "Tidak tersedia pada mode Grad-CAM tetap.", ""), unsafe_allow_html=True)
                if v3 is not None:
                    with v3:
                        st.markdown(viz_card("Pusat perhatian", "Titik emas = pusat aktivasi Grad-CAM pada bingkai foto.", attention_card_html(cam)), unsafe_allow_html=True)
                st.write("")
                with st.expander("Simulasi ambang keputusan"):
                    rows = [{"Ambang": f"{t:.2f}", "Status": STATUS[decide(probs, t)["status"]]["title"]} for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]
                    show_df(pd.DataFrame(rows))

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

    # ------------------------------------------------------------- batch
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
                out.append({"file": f.name, "probs": pr, "thumb": data_uri(load_display(raw), "JPEG", 80), "hash": file_hash(raw)})
            if zf is not None:
                zf.close()
            bar.empty()
            S["batch"] = out
            S["batch_zip"] = zbuf.getvalue() if batch_cam else None
            for e in out:
                if "probs" in e:
                    log_history(e["file"], e["hash"], None, e["probs"], decide(e["probs"], thr), thr, thumb=e["thumb"])

        batch = S.get("batch")
        if not batch:
            empty_card("Belum ada hasil batch", "Hasil akan tampil di sini. Unggah foto lalu tekan tombol proses.")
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
                    st.bar_chart(df.groupby("Prediksi").size().rename("Jumlah").sort_values(ascending=False), color=ACC)
                with cc2:
                    section("Detail", "Daftar hasil")
                    flt = st.multiselect("Filter status", ["Prediksi diterima", "Belum yakin", "Ditolak"],
                                         default=["Prediksi diterima", "Belum yakin", "Ditolak"], key="batch_filter")
                    show_df(df[df.Status.isin(flt)][["Foto", "File", "Status", "Prediksi", "Confidence"]], column_config={
                        "Foto": st.column_config.ImageColumn("Foto", width="small"),
                        "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="percent")})
                csv = df.drop(columns=["Foto", "status_key", "label_key"]).assign(Ambang=thr).to_csv(index=False).encode("utf-8")
                d1, d2, _ = st.columns([1, 1, 2])
                d1.download_button("Unduh CSV", csv, "hasil_batch.csv", "text/csv", **FULL)
                if S.get("batch_zip"):
                    d2.download_button("Unduh Grad-CAM (ZIP)", S["batch_zip"], "gradcam_batch.zip", "application/zip", **FULL)
            if st.button("Bersihkan hasil batch"):
                S.pop("batch", None)
                S.pop("batch_zip", None)
                st.rerun()

    # ----------------------------------------------------------- riwayat
    with tab_hist:
        hist = S.get("history", [])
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
                st.bar_chart(hdf.groupby("Prediksi").size().rename("Jumlah"), color=ACC)
            with g2:
                st.markdown("**Confidence dari waktu ke waktu**")
                st.line_chart(hdf.iloc[::-1].reset_index(drop=True)["Confidence"], color=GOLD)
            show_df(hdf, column_config={
                "Foto": st.column_config.ImageColumn("Foto", width="small"),
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="percent")})
            e1, e2, e3, _ = st.columns([1, 1, 1, 2])
            e1.download_button("Unduh CSV", hdf.drop(columns=["Foto"]).to_csv(index=False).encode("utf-8"), "riwayat.csv", "text/csv", **FULL)
            e2.download_button("Unduh JSON", json.dumps([{k: v for k, v in e.items() if k != "thumb"} for e in hist], indent=2, ensure_ascii=False),
                               "riwayat.json", "application/json", **FULL)
            if e3.button("Hapus riwayat", **FULL):
                S["history"] = []
                st.rerun()


# ================================================================ HALAMAN: TENTANG
def page_about() -> None:
    page_head("Tentang", "Prototipe penelitian untuk pemantauan daun teh",
              "Teh Scope mengenali kondisi daun teh dari foto dan menjelaskan alasannya, bukan sekadar memberi label.")
    st.markdown('<div class="grid3">'
                f'<div class="feat"><div class="ico">{icon("scan")}</div><b>Apa itu Teh Scope?</b><span>Aplikasi computer vision yang mengenali {len(NAMES)} kelas: penyakit, hama, daun sehat, dan foto bukan daun teh.</span></div>'
                f'<div class="feat"><div class="ico">{icon("gauge")}</div><b>Mengapa transparan?</b><span>Setiap hasil disertai confidence, ambang keputusan, dan Grad-CAM agar bisa diperiksa manusia.</span></div>'
                f'<div class="feat"><div class="ico">{icon("building")}</div><b>Siapa pembuatnya?</b><span>Mahasiswa Universitas Muhammadiyah Malang sebagai bagian dari tugas besar. Hasil bersifat indikatif.</span></div>'
                '</div>', unsafe_allow_html=True)
    st.write("")
    tab_res, tab_guide, tab_model = st.tabs(["Hasil", "Panduan", "Model"])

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

    with tab_guide:
        section("Referensi", "Panduan kondisi daun")
        st.caption("Ringkasan umum untuk memahami tiap kelas. Bukan pengganti pemeriksaan lapangan atau saran penyuluh.")
        pick = st.selectbox("Pilih kondisi", list(NAMES), format_func=lambda n: LABELS.get(n, n))
        with st.container(border=True):
            knowledge_panel(pick)
        section("Logika", "Cara model memutuskan")
        t = predictor.threshold
        st.markdown(
            f"""<div class="card"><div class="note ok"><span class="d"></span><span><b>Diterima.</b> Kelas teh tertinggi dengan confidence ≥ {t:.2f}.</span></div>
<div class="note warn"><span class="d"></span><span><b>Belum yakin.</b> Kelas teh tertinggi, tetapi confidence &lt; {t:.2f}. Foto ulang.</span></div>
<div class="note bad" style="margin:0"><span class="d"></span><span><b>Ditolak.</b> Prediksi tertinggi adalah bukan daun teh.</span></div></div>""", unsafe_allow_html=True)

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
                ("Folder model", str(MODEL_DIR))], columns=["Parameter", "Nilai"]))
        with st.expander("Isi folder deploy"):
            show_df(pd.DataFrame([{"File": p.name, "Ukuran (MB)": round(p.stat().st_size / 1024 ** 2, 2)} for p in sorted(MODEL_DIR.iterdir()) if p.is_file()]))
        exp = next((p for p in [MODEL_DIR.parent / "outputs" / "experiment_summary_mean_std.csv",
                                PROJECT_DIR / "tea_leaf_project" / "outputs" / "experiment_summary_mean_std.csv"] if p.exists()), None)
        if exp is not None:
            with st.expander("Ringkasan hasil eksperimen (dari notebook)"):
                try:
                    edf = pd.read_csv(exp)
                    keep = [c for c in ["scenario", "model", "split", "n", "accuracy_mean", "accuracy_std", "f1_macro_tea_mean", "auc_macro_tea_mean"] if c in edf.columns]
                    show_df(edf[keep].round(4))
                except Exception as exc:  # noqa: BLE001
                    st.caption(f"Tidak dapat membaca ringkasan eksperimen: {exc}")
        st.caption("Alat bantu penelitian; bukan pengganti penilaian ahli tanaman.")


# ================================================================ HALAMAN: KONTAK
def page_contact() -> None:
    page_head("Kontak", "Punya pertanyaan atau saran?", "Kirim pesan kepada kami atau kenali tim di balik Teh Scope.")
    k1, k2 = st.columns([1.3, 1], gap="large")
    with k1:
        with st.form("form_kontak", clear_on_submit=False):
            f_nama = st.text_input("Nama")
            f_mail = st.text_input("Email Anda")
            f_msg = st.text_area("Pesan, saran, atau laporan masalah", height=150)
            kirim = st.form_submit_button("Siapkan email", type="primary")
        if kirim:
            if not f_msg.strip():
                st.warning("Tulis pesan terlebih dahulu.")
            elif not CONTACT_EMAIL:
                st.info("Alamat email tujuan belum diatur. Isi `TEA_CONTACT_EMAIL` di secrets atau variabel lingkungan.")
            else:
                body = f"Nama: {f_nama}\nEmail: {f_mail}\n\n{f_msg}"
                st.link_button("Buka aplikasi email", f"mailto:{CONTACT_EMAIL}?subject={quote('Teh Scope')}&body={quote(body)}")
    with k2:
        items = [("mail", "Email", CONTACT_EMAIL or "Belum diatur"), ("building", "Institusi", "Universitas Muhammadiyah Malang")]
        st.markdown("".join(
            f'<div class="feat" style="margin-bottom:12px;display:flex;gap:16px;align-items:center;padding:18px 20px"><div class="ico" style="margin:0;flex:none">{icon(i)}</div>'
            f'<div><b style="margin:0">{esc(a)}</b><span>{esc(b)}</span></div></div>' for i, a, b in items), unsafe_allow_html=True)
        import streamlit.components.v1 as components
        components.html(
            '<iframe src="https://maps.google.com/maps?q=Universitas+Muhammadiyah+Malang+Kampus+3+Tlogomas&hl=id&z=16&output=embed" '
            'width="100%" height="250" style="border:0;border-radius:18px;filter:saturate(.9)" loading="lazy" '
            'referrerpolicy="no-referrer-when-downgrade" allowfullscreen></iframe>', height=256)
        st.markdown('<a href="https://www.google.com/maps/search/?api=1&query=Universitas+Muhammadiyah+Malang+Kampus+3" target="_blank" rel="noopener" '
                    'style="color:#7FE3A8;font-size:.88rem;font-weight:600;text-decoration:none">Buka di Google Maps ↗</a>', unsafe_allow_html=True)

    sec_head("Tim", "Pengembang", left=True)
    st.markdown('<div class="grid3">' + "".join(
        f'<div class="member"><div class="av">{ini}</div><b>{esc(nm)}</b><span>Universitas Muhammadiyah Malang</span></div>' for nm, ini in TEAM) + '</div>', unsafe_allow_html=True)


# ================================================================ render halaman
{"beranda": page_home, "uji": page_test, "tentang": page_about, "kontak": page_contact}[S["page"]]()

# ================================================================== footer
with st.container(key="footer"):
    f1, f2, f3, f4 = st.columns([1.55, 0.7, 1.0, 1.5])
    with f1:
        st.markdown(
            '<div class="fcol"><div class="brand"><div class="logo">🍃</div><div class="nm" style="display:block">Teh<b>Scope</b></div></div>'
            '<p>Diagnosis visual daun teh berbasis computer vision, lengkap dengan Grad-CAM dan tingkat keyakinan yang transparan.</p>'
            '<div class="fchips"><span>Computer Vision</span><span>Grad-CAM</span></div></div>', unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="fcol"><h6>Navigasi</h6></div>', unsafe_allow_html=True)
        for pid, label in PAGES:
            st.button(label, key=f"fnav_{pid}", on_click=go, args=(pid,))
    with f3:
        st.markdown(
            f'<div class="fcol"><h6>Sistem</h6>'
            f'<div class="kv"><span>Model</span><b>{esc(VERSION)} · {esc(predictor.model_name)}</b></div>'
            f'<div class="kv"><span>Kelas</span><b>{len(NAMES)}</b></div>'
            f'<div class="kv"><span>Input</span><b>{predictor.image_size}px</b></div>'
            f'<div class="kv"><span>Ambang bawaan</span><b>{predictor.threshold:.2f}</b></div></div>', unsafe_allow_html=True)
    with f4:
        st.markdown(
            f'<div class="fcol"><h6>Hubungi kami</h6>'
            f'<div class="row"><i>{icon("building")}</i><div><small>Kampus</small>Universitas Muhammadiyah Malang<br>Kampus 3, Jl. Raya Tlogomas No. 246</div></div>'
            f'<div class="row"><i>{icon("mail")}</i><div><small>Email</small>{esc(CONTACT_EMAIL or "-")}</div></div></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="fbottom"><span>© {datetime.now().year} <b>{esc(COPYRIGHT_HOLDER)}</b>. Hak cipta dilindungi.</span>'
        f'<span>{esc(COPYRIGHT_NOTE)} Foto hanya diproses di memori selama sesi.</span></div>', unsafe_allow_html=True)