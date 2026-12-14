"""
Teh Scope — klasifikasi kondisi daun teh (Streamlit). Satu file, tampilan situs web resmi (header hijau, halaman putih).

Struktur folder:

    Tubes-Tea/
      Ml-Tea/
        app.py
        inference.py
        deploy_v3/                 (model.pth + model_config.json)
        assets/hero.jpg            (OPSIONAL: mengganti ilustrasi beranda; jpg/png/webp)
        .streamlit/config.toml

Jalankan:

    pip install "streamlit>=1.40" torch torchvision numpy pandas pillow huggingface_hub
    cd Tubes-Tea/Ml-Tea
    streamlit run app.py

Halaman: Beranda, Tentang, Penyakit, Riset, Kontak, Deteksi Daun (Analisis, Batch, Riwayat).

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
TEAM = [
    ("Mukhamad Sofyan", "MS", "202310370311135"),
    ("Rizqullah Zuhayr Alfito Khan", "RZ", "202310370311124"),
    ("Luqmanul Hakim", "LH", "202310370311141"),
]
PAGES = [("beranda", "Beranda"), ("tentang", "Tentang"), ("penyakit", "Penyakit"), ("riset", "Riset"), ("kontak", "Kontak")]
FOOT_PAGES = PAGES[:1] + [("uji", "Deteksi Daun")] + PAGES[1:]
LABELS = {
    "algal_spot": "Bercak alga", "brown_blight": "Hawar cokelat", "gray_blight": "Hawar abu-abu", "healthy": "Sehat",
    "helopeltis": "Serangan Helopeltis", "red_spot": "Bercak merah", "non_tea": "Bukan daun teh",
}
CLASS_COLOR = {"algal_spot": "#6FA8DC", "brown_blight": "#C98B4B", "gray_blight": "#9AA7A0", "healthy": "#22C55E",
               "helopeltis": "#B58CE0", "red_spot": "#F0634F", "non_tea": "#7A8A82"}

ACC, GOLD, INK, MUTE = "#0F7F3E", "#C98A0B", "#14231A", "#5C6B62"
STATUS = {
    "accepted": {"color": "#0F7F3E", "mark": "✓", "title": "Prediksi diterima", "text": "Keyakinan model di atas ambang. Tetap periksa langsung di kebun."},
    "uncertain": {"color": "#A86A00", "mark": "?", "title": "Belum yakin", "text": "Keyakinan di bawah ambang. Foto ulang lebih dekat dengan cahaya merata."},
    "rejected_non_tea": {"color": "#C6361F", "mark": "✕", "title": "Ditolak", "text": "Citra diprediksi bukan daun teh. Pastikan daun memenuhi bingkai."},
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
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800;900&display=swap');
:root{ --green:#0F7F3E; --green2:#0B6531; --soft:#F2F8F4; --line:#E4ECE7; --ink:#14231A; --mute:#5C6B62; --gold:#C98A0B; --warn:#D98E04; --bad:#D9432F; }
.stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-icons):not(svg *){ font-family:'Nunito', system-ui, sans-serif; }
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded{ font-family:'Material Symbols Rounded' !important; letter-spacing:normal !important; }
.stApp svg text{ font-family:'Nunito', sans-serif; }
.stApp{ background:#FFFFFF; color:var(--ink); }
.stApp h1,.stApp h2,.stApp h3,.stApp h4{ color:var(--ink); font-weight:800; letter-spacing:-.015em; }
h4{ font-size:1.25rem !important; }
.block-container,[data-testid="stMainBlockContainer"]{ max-width:1200px !important; margin:0 auto; padding:0 1.5rem 0 !important; }
[data-testid="stMain"]{ overflow-x:hidden; }
[data-testid="stMainBlockContainer"], [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]{ overflow:visible !important; }
footer,#MainMenu,header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{ display:none !important; }
[data-testid="stElementContainer"]:has(style){ display:none; }
[data-testid="stColumn"]{ min-width:0; }
.small{ font-size:.9rem; color:var(--mute); }
:focus-visible{ outline:2px solid var(--gold) !important; outline-offset:2px; }

/* ===== HEADER (satu-satunya bagian hijau) */
[data-testid="stLayoutWrapper"]:has(> .st-key-navbar), .st-key-navbar{ position:sticky; top:0; z-index:1000; }
.st-key-navbar{ width:100vw !important; max-width:100vw !important; margin-left:calc(50% - 50vw); background:var(--green);
  padding:12px max(20px, calc(50vw - 640px)); box-shadow:0 2px 14px rgba(11,60,30,.18); }
.st-key-navbar [data-testid="stHorizontalBlock"]{ flex-wrap:nowrap !important; align-items:center; gap:.25rem; }
.st-key-navbar [data-testid="stElementContainer"], .st-key-navbar [data-testid="stMarkdownContainer"]{ margin:0 !important; }
.st-key-navbar button{ background:transparent !important; border:0 !important; border-radius:8px !important; box-shadow:none !important; min-height:44px; padding:.35rem .7rem !important; }
.stApp .st-key-navbar button p{ color:#fff !important; font-weight:800; font-size:1rem; white-space:nowrap; margin:0; }
.st-key-navbar button:hover{ background:rgba(255,255,255,.14) !important; }
[class*="st-key-nav-on-"] button{ box-shadow:inset 0 -3px 0 #fff !important; border-radius:8px 8px 2px 2px !important; }
.st-key-navcta button{ background:#fff !important; border-radius:999px !important; }
.stApp .st-key-navcta button p{ color:var(--green) !important; }
.st-key-navcta button:hover{ background:#E6F4EB !important; }
.logo-w{ display:flex; align-items:center; gap:10px; color:#fff; }
.logo-w svg{ width:34px; height:34px; flex:none; }
.logo-w b{ display:block; font-size:1.55rem; font-weight:900; line-height:1; letter-spacing:-.02em; }
.logo-w small{ display:block; font-size:.54rem; letter-spacing:.2em; font-weight:700; margin-top:4px; }

/* ===== beranda */
.welcome{ text-align:center; padding:52px 0 0; position:relative; z-index:2; }
.welcome .hi{ font-size:clamp(1.3rem,2.4vw,2.1rem); font-weight:800; }
.welcome .mark{ display:block; width:min(88vw,520px); margin:2px auto 0; }
.welcome p{ color:var(--mute); font-size:1.08rem; max-width:620px; margin:10px auto 18px !important; line-height:1.7; }
.st-key-herocta{ position:relative; z-index:2; max-width:460px; margin:0 auto; }
.art{ width:100vw; margin-left:calc(50% - 50vw); margin-top:-10px; line-height:0; border-bottom:1px solid var(--line); }
.art img{ display:block; width:100%; height:auto; }

/* ===== tombol & input */
div.stButton > button, div.stDownloadButton > button, div.stLinkButton > a, div.stFormSubmitButton > button{ border-radius:999px; border:1.5px solid var(--green); background:#fff; color:var(--green); font-weight:800; padding:.6rem 1.4rem; }
div.stButton > button p, div.stDownloadButton > button p{ color:inherit !important; font-weight:800; }
div.stButton > button:hover, div.stDownloadButton > button:hover{ background:var(--soft); color:var(--green2); border-color:var(--green2); }
div.stButton > button[kind="primary"], div.stFormSubmitButton > button{ background:var(--green); color:#fff; }
div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover{ background:var(--green2); color:#fff; }
div.stButton > button:disabled{ opacity:.45; }
div.stFormSubmitButton > button p{ color:#fff !important; }
[data-testid="stFileUploaderDropzone"]{ background:var(--soft); border:1.5px dashed var(--green); border-radius:18px; padding:28px; }
[data-testid="stExpander"]{ border:1px solid var(--line) !important; border-radius:14px !important; background:#fff; }
[data-testid="stImage"] img{ border-radius:16px; border:1px solid var(--line); }
[data-testid="stForm"]{ border:1px solid var(--line); border-radius:20px; padding:24px; box-shadow:0 12px 32px -22px rgba(20,60,35,.35); }
.stTabs [role="tab"] p{ font-weight:800; }

/* ===== bagian & kartu */
.pill{ display:inline-block; color:var(--green); font-size:.8rem; font-weight:900; letter-spacing:.12em; text-transform:uppercase; }
.sec{ text-align:center; max-width:700px; margin:68px auto 30px; }
.sec h2{ font-size:clamp(1.6rem,3vw,2.3rem); margin:4px 0 8px; padding:0; }
.sec p{ color:var(--mute); margin:0; }
.sec.left{ text-align:left; margin-left:0; }
.pagehead{ text-align:center; padding:44px 0 30px; } .pagehead h1{ font-size:clamp(1.8rem,3.6vw,2.7rem); margin:4px 0 6px; padding:0; }
.pagehead p{ color:var(--mute); max-width:660px; margin:0 auto !important; }
.grid3{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }
.grid4,.flow{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; }
.feat,.cls,.flow .f,.member,.tipc,.kpi,.step,.viz,.card{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:22px; box-shadow:0 12px 32px -22px rgba(20,60,35,.35); }
.feat,.cls{ transition:transform .2s, box-shadow .2s; } .feat:hover,.cls:hover{ transform:translateY(-4px); box-shadow:0 20px 36px -20px rgba(20,60,35,.4); }
.cls{ border-top:5px solid var(--c); }
.feat b,.cls b,.flow .f b,.member b,.tipc b{ display:block; font-size:1.08rem; font-weight:800; margin-bottom:5px; }
.feat span,.cls span,.flow .f span,.member span,.tipc span{ color:var(--mute); font-size:.93rem; line-height:1.6; }
.ico{ width:48px; height:48px; border-radius:14px; display:grid; place-items:center; color:var(--green); background:var(--soft); margin-bottom:14px; }
.ico svg{ width:24px; height:24px; }
.flow .f{ text-align:center; }
.flow .f .num,.member .av{ width:44px; height:44px; border-radius:50%; margin:0 auto 12px; display:grid; place-items:center; background:var(--green); color:#fff; font-weight:900; }
.member{ text-align:center; } .member .av{ width:62px; height:62px; font-size:1.15rem; }
.tipc .n{ color:var(--green); font-weight:900; font-size:1.6rem; }
.st-key-ctaband{ border:1px solid var(--line); border-radius:22px; padding:32px 38px; margin-top:68px; box-shadow:0 12px 32px -22px rgba(20,60,35,.35); }
.st-key-ctaband h3{ margin:0 0 4px; padding:0; } .st-key-ctaband p{ color:var(--mute); margin:0; }
.st-key-studio{ border:1px solid var(--line); border-radius:22px; padding:30px; box-shadow:0 18px 40px -28px rgba(20,60,35,.4); }
.studio-h{ font-size:clamp(1.4rem,2.4vw,1.9rem); font-weight:900; }
.tiplist .t{ display:flex; gap:14px; padding:11px 0; border-bottom:1px solid var(--line); } .tiplist .t i{ font-style:normal; font-weight:900; color:var(--green); } .tiplist .t span{ color:var(--mute); font-size:.92rem; }

/* ===== hasil analisis */
.card h4{ margin:0 0 8px !important; }
.card.empty{ text-align:center; padding:44px 24px; border-style:dashed; } .card.empty .ic{ width:60px; margin:0 auto 12px; color:var(--green); } .card.empty p{ color:var(--mute); }
.kpi{ border-left:4px solid var(--green); height:100%; padding:16px 18px; }
.kpi .v{ font-size:clamp(1.2rem,2vw,1.7rem); font-weight:900; overflow-wrap:anywhere; } .kpi .l{ font-size:.8rem; color:var(--mute); }
.section-h{ margin:22px 0 10px; } .eyebrow{ font-size:.75rem; letter-spacing:.13em; text-transform:uppercase; color:var(--green); font-weight:900; }
.verdict{ display:flex; gap:24px; align-items:center; justify-content:space-between; flex-wrap:wrap; border:1.5px solid; border-radius:20px; padding:24px 30px; margin:22px 0 16px; }
.verdict .left{ display:flex; gap:18px; align-items:center; }
.verdict .mark{ width:54px; height:54px; border-radius:50%; display:grid; place-items:center; font-weight:900; font-size:1.5rem; flex:none; }
.verdict .k{ font-size:.82rem; font-weight:900; text-transform:uppercase; } .verdict .t{ font-weight:900; font-size:2rem; line-height:1.15; } .verdict .s{ color:var(--mute); max-width:480px; }
.verdict svg{ width:200px; height:auto; }
.bars{ display:flex; flex-direction:column; gap:12px; }
.bar .row{ display:flex; justify-content:space-between; font-size:.92rem; color:var(--mute); }
.bar .track{ position:relative; height:10px; border-radius:99px; background:#EDF2EF; margin-top:5px; }
.bar .fill{ height:100%; border-radius:99px; background:#B9CCC0; } .bar.top .fill{ background:var(--green); } .bar.top .row{ color:var(--ink); font-weight:800; }
.bars .thr{ position:absolute; top:-4px; bottom:-4px; width:2px; background:var(--gold); }
.note{ display:flex; gap:12px; padding:11px 14px; border-radius:11px; font-size:.92rem; margin-bottom:8px; border:1px solid var(--line); background:#fff; }
.note .d{ width:8px; height:8px; border-radius:50%; margin-top:7px; flex:none; }
.note.ok .d{ background:var(--green); } .note.warn .d{ background:var(--warn); } .note.bad .d{ background:var(--bad); }
.legend{ margin-top:10px; font-size:.78rem; color:var(--mute); display:flex; align-items:center; gap:8px; } .legend i{ width:14px; height:2px; background:var(--gold); }
.viz{ height:100%; } .viz-title{ font-size:1.05rem; font-weight:800; } .viz-sub{ font-size:.82rem; color:var(--mute); margin-bottom:10px; }
.viz svg{ width:100%; height:auto; display:block; max-height:300px; }
.fgrid{ display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
.fgrid div{ height:92px; border-radius:10px; display:flex; flex-direction:column; align-items:center; justify-content:center; border:1px solid; font-weight:900; } .fgrid small{ font-size:.65rem; font-weight:600; }
.meter{ margin-top:14px; } .meter .row{ display:flex; justify-content:space-between; font-size:.84rem; }
.meter .bar{ height:7px; border-radius:7px; background:#EDF2EF; margin-top:6px; overflow:hidden; } .meter .bar i{ display:block; height:100%; background:var(--green); }
.legend-dots{ display:flex; flex-wrap:wrap; gap:6px 14px; margin-top:12px; font-size:.82rem; color:var(--mute); } .legend-dots i{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
.rt{ width:100%; border-collapse:collapse; font-size:.92rem; } .rt th{ text-align:left; color:var(--green); padding:.65rem; border-bottom:2px solid var(--line); } .rt td{ padding:.7rem; border-bottom:1px solid var(--line); }
.tg{ border-radius:999px; padding:.15rem .7rem; font-size:.78rem; font-weight:800; white-space:nowrap; } .tg.ok{ background:#E2F3E8; color:var(--green2); } .tg.no{ background:#FDF0D5; color:#8A5A00; }

/* ===== footer (putih) */
.st-key-footer{ margin-top:80px; padding:40px 0 22px; border-top:1px solid var(--line); }
.fcol h6{ margin:4px 0 12px; padding:0; font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:var(--green); font-weight:900; }
.fcol p{ color:var(--mute); font-size:.93rem; line-height:1.7; margin-top:10px !important; }
.fcol .logo-w{ color:var(--ink); }
.st-key-footer button{ border:0 !important; background:transparent !important; padding:2px 0 !important; min-height:0 !important; }
.st-key-footer div.stButton > button p{ color:var(--ink) !important; font-weight:600; font-size:.93rem; }
.st-key-footer div.stButton > button:hover p{ color:var(--green) !important; }
.st-key-footer [data-testid="stVerticalBlock"]{ gap:.35rem; }
.fbottom{ margin-top:26px; padding-top:16px; border-top:1px solid var(--line); display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; font-size:.8rem; color:var(--mute); }

@media (max-width:1000px) and (min-width:761px){ .grid4,.flow{ grid-template-columns:repeat(2,1fr); } .logo-w small, .logo-w b{ display:none; } .stApp .st-key-navbar button p{ font-size:.85rem; } }
@media (max-width:760px){
  .block-container,[data-testid="stMainBlockContainer"]{ padding:0 1rem !important; }
  [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; }
  [data-testid="stColumn"]{ min-width:100% !important; flex:1 1 100% !important; }
  .st-key-navbar{ padding:8px 10px 4px; }
  .st-key-navbar [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; gap:0 !important; row-gap:4px !important; }
  .st-key-navbar [data-testid="stColumn"]{ min-width:0 !important; flex:1 0 18% !important; order:2; }
  .st-key-navbar [data-testid="stColumn"]:first-child{ flex:1 1 55% !important; order:0; }
  .st-key-navbar [data-testid="stColumn"]:last-child{ flex:0 0 42% !important; order:1; }
  .st-key-navbar button{ padding:.2rem 0 !important; min-height:38px; }
  .stApp .st-key-navbar button p{ font-size:.8rem; }
  .grid3,.grid4,.flow{ grid-template-columns:1fr; }
  .welcome{ padding-top:30px; }
  .art{ margin-top:14px; } .art img{ height:250px; object-fit:cover; object-position:72% bottom; }
  .st-key-ctaband,.st-key-studio{ padding:20px; }
}
@media (min-width:1100px){
  .welcome{ padding-top:14px; } .welcome .mark{ width:420px; } .welcome p{ margin:6px auto 12px !important; }
  .art{ margin-top:-150px; pointer-events:none; }
}
/* ===== selang-seling hijau putih */
.band, .st-key-hero, .st-key-ctaband, .st-key-footer, .pagehead{ width:100vw !important; max-width:100vw !important; margin-left:calc(50% - 50vw) !important; }
.band{ padding:0 0 64px; } .band .wrap{ max-width:1152px; margin:0 auto; padding:0 24px; } .band .sec{ margin-top:0; padding-top:60px; }
.band.green{ background:var(--green); } .band.mint{ background:#E7F4EB; }
.stApp .band.green .sec h2, .stApp .band.green .pill{ color:#fff; }
.band.green .flow .f{ border:0; }
.st-key-hero{ background:linear-gradient(120deg,#0B5E2E,#13934A); padding:56px max(24px, calc(50vw - 576px)) 40px; border-radius:0 0 50% 50% / 0 0 44px 44px; }
.hero-t, .stApp .hero-t .pill{ color:#fff; }
.hero-t .big{ font-size:clamp(2.1rem,4.4vw,3.6rem); font-weight:900; line-height:1.12; margin:10px 0 14px; } .hero-t em{ font-style:normal; color:#F2C94C; }
.hero-t p{ color:#E6F4EB; font-size:1.08rem; line-height:1.7; max-width:520px; margin-bottom:12px !important; }
.st-key-hero div.stButton > button{ background:transparent; border-color:#fff; color:#fff; }
.st-key-hero div.stButton > button[kind="primary"]{ background:#fff; color:var(--green); }
.scope{ width:100%; max-width:540px; display:block; margin:0 auto; }
.st-key-ctaband{ background:var(--green); border:0; border-radius:0; box-shadow:none; margin-top:0 !important; padding:44px max(24px, calc(50vw - 576px)); }
.stApp .st-key-ctaband h3{ color:#fff; } .st-key-ctaband p{ color:#E6F4EB; }
.st-key-ctaband div.stButton > button[kind="primary"]{ background:#fff; color:var(--green); }
.pagehead{ background:var(--green); padding:42px 24px 38px; margin-top:-1rem; margin-bottom:30px; }
.stApp .pagehead h1, .stApp .pagehead p, .stApp .pagehead .pill{ color:#fff; }
.pic{ aspect-ratio:4/3; border-radius:12px; background:#EDF6EF; margin-bottom:14px; overflow:hidden; display:grid; place-items:center; }
.pic{ position:relative; display:block; } .pic img{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; padding:8px; box-sizing:border-box; } .big-pic{ aspect-ratio:1; }
.st-key-footer{ background:#0A4F27; margin-top:70px !important; padding:44px max(24px, calc(50vw - 576px)) 24px; border:0; }
.stApp:has(.st-key-ctaband) .st-key-footer{ margin-top:0 !important; border-top:1px solid rgba(255,255,255,.18); }
.fcol .logo-w, .stApp .fcol p, .stApp .fcol h6, .stApp .st-key-footer div.stButton > button p, .fbottom{ color:#fff !important; }
.stApp .st-key-footer div.stButton > button:hover p{ color:#F2C94C !important; }
.fbottom{ border-color:rgba(255,255,255,.18); }
@media (max-width:760px){ .st-key-hero{ padding:34px 18px 26px; } .band .wrap{ padding:0 16px; } }
/* ===== perbaikan responsif */
.feat > div{ min-width:0; } .feat span, .fcol p{ overflow-wrap:anywhere; }
.card:has(.rt){ overflow-x:auto; }
@media (min-width:761px) and (max-width:1000px){
  .st-key-hero [data-testid="stColumn"] [data-testid="stColumn"]{ min-width:100% !important; flex:1 1 100% !important; }
  .st-key-hero [data-testid="stColumn"] [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; }
  .st-key-footer [data-testid="stHorizontalBlock"]{ flex-wrap:wrap !important; }
  .st-key-footer [data-testid="stColumn"]:first-child{ flex:1 1 100% !important; }
}
@media (max-width:760px){
  .grid4:has(.cls){ grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
  .grid4 .cls{ padding:10px; } .grid4 .cls b{ font-size:.95rem; } .grid4 .cls span{ font-size:.82rem; line-height:1.5; display:block; }
  .card:has(.rt){ padding:10px; } .rt{ font-size:.78rem; } .rt th, .rt td{ padding:.45rem .3rem; } .tg{ white-space:normal; display:inline-block; font-size:.68rem; padding:.15rem .45rem; text-align:center; }
}
/* ===== gulir ke atas saat pindah halaman */
[data-testid="stLayoutWrapper"]:has(> .st-key-scrolltop), .st-key-scrolltop{ position:absolute; height:0; overflow:hidden; }
[data-testid="stMain"]{ overflow-anchor:none; }
/* ===== animasi */
[data-testid="stLayoutWrapper"]:has(> .st-key-animjs), .st-key-animjs{ position:absolute; height:0; overflow:hidden; }
@keyframes muncul{ from{ opacity:0; translate:0 60px; scale:.9; } to{ opacity:1; translate:0 0; scale:1; } }
@keyframes dari-kiri{ from{ opacity:0; translate:-70px 0; } to{ opacity:1; translate:0 0; } }
@keyframes dari-kanan{ from{ opacity:0; translate:70px 0; } to{ opacity:1; translate:0 0; } }
@keyframes melayang{ 0%,100%{ translate:0 0; } 50%{ translate:0 -14px; } }
@keyframes goyang{ 0%,100%{ rotate:-5deg; } 50%{ rotate:5deg; } }
@keyframes denyut{ 0%{ box-shadow:0 0 0 0 rgba(242,201,76,.75); } 70%,100%{ box-shadow:0 0 0 14px rgba(242,201,76,0); } }
@keyframes gradasi{ 0%,100%{ background-position:0% 50%; } 50%{ background-position:100% 50%; } }
@keyframes daun-jatuh{ 0%{ translate:0 -40px; rotate:0deg; opacity:0; } 15%,80%{ opacity:.22; } 100%{ translate:-70px 260px; rotate:300deg; opacity:0; } }
@keyframes tumbuh{ from{ width:0; } }
@media (prefers-reduced-motion:no-preference){
  /* muncul saat di-scroll (diatur oleh skrip) */
  [data-muncul="0"]{ opacity:0; }
  [data-muncul="1"]{ animation:muncul .8s cubic-bezier(.2,.8,.3,1.2) var(--tunda,0s) backwards; }
  [data-muncul="1"].tipc:nth-child(odd), [data-muncul="1"].t{ animation-name:dari-kiri; }
  [data-muncul="1"].tipc:nth-child(even), [data-muncul="1"].note{ animation-name:dari-kanan; }
  [data-muncul="1"] .bar .fill, [data-muncul="1"] .meter .bar i{ animation:tumbuh 1.2s ease-out .2s backwards; }
  /* gerak terus-menerus */
  .scope{ animation:melayang 5s ease-in-out infinite; }
  .ico svg{ animation:melayang 3s ease-in-out infinite; }
  .pic img{ animation:goyang 6s ease-in-out infinite; }
  .logo-w svg{ animation:goyang 4s ease-in-out infinite; }
  .flow .f .num, .member .av, .st-key-cta_start button, .st-key-cta_bottom button{ animation:denyut 2.2s infinite; }
  .st-key-hero, .band.green, .pagehead, .st-key-ctaband, .st-key-footer{
    background-image:linear-gradient(120deg,#0A4F27,#16A052,#0B5E2E,#13934A) !important; background-size:300% 300% !important;
    animation:gradasi 12s ease infinite; position:relative; overflow:hidden; }
  /* daun berjatuhan di bagian hijau */
  .st-key-hero::before, .st-key-hero::after, .band.green::before, .band.green::after, .pagehead::before, .pagehead::after,
  .st-key-ctaband::before, .st-key-footer::before{ content:""; position:absolute; top:0; left:8%; width:30px; height:30px; pointer-events:none;
    background:#fff; border-radius:0 100% 0 100%; opacity:0; animation:daun-jatuh 9s linear infinite; }
  .st-key-hero::after, .band.green::after, .pagehead::after{ left:88%; width:22px; height:22px; animation-duration:12s; animation-delay:3s; }
  /* reaksi saat disentuh kursor */
  div.stButton > button, div.stDownloadButton > button{ transition:scale .2s, background-color .2s; }
  div.stButton > button:hover, div.stDownloadButton > button:hover{ scale:1.05; }
  .flow .f, .tipc, .member, .kpi{ transition:transform .25s; }
  .flow .f:hover, .tipc:hover, .member:hover, .kpi:hover{ transform:translateY(-8px); }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================ logo & ilustrasi
LEAF_MARK = ('<svg viewBox="0 0 40 40" aria-hidden="true"><path fill="currentColor" d="M35 4C16 4 5 13 5 25c0 4 1 7 3 9 2-9 8-16 18-20-7 6-12 12-14 22 2 1 4 1 6 1 12 0 18-13 17-33Z"/></svg>')


def logo_html() -> str:
    return f'<div class="logo-w">{LEAF_MARK}<div><b>tehscope</b><small>PINDAI DAUN TEH</small></div></div>'


def svg_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


LEAF_PATH = "M200 22C292 58 352 134 340 222C328 306 268 352 200 372C132 352 72 306 60 222C48 134 108 58 200 22Z"


def leaf_art(kind: str) -> str:
    """Ilustrasi daun untuk tiap kondisi (viewBox 400x400, tanpa tag svg)."""
    if kind == "non_tea":
        return ('<path d="M110 150h160v110a70 70 0 0 1-70 70h-20a70 70 0 0 1-70-70Z" fill="#C9D3CD"/>'
                '<path d="M270 175h20a40 40 0 0 1 0 80h-24" fill="none" stroke="#C9D3CD" stroke-width="22"/>'
                '<path d="M150 118c-16-22 16-34 0-58M205 118c-16-22 16-34 0-58" fill="none" stroke="#AEBBB3" stroke-width="10" stroke-linecap="round"/>'
                '<path d="M80 60l250 285" stroke="#C6361F" stroke-width="18" stroke-linecap="round"/>')
    o = [f'<path d="{LEAF_PATH}" fill="#3F9A55" stroke="#24693A" stroke-width="6"/>',
         '<path d="M200 394V52" stroke="#BFE3A8" stroke-width="7" stroke-linecap="round" fill="none"/>']
    for y in (110, 165, 220, 275):
        o.append(f'<path d="M200 {y + 34}Q160 {y + 18} 108 {y - 14}M200 {y + 34}Q240 {y + 18} 292 {y - 14}" stroke="#A9D693" stroke-width="3.5" fill="none" stroke-linecap="round"/>')

    def dot(x, y, r, fill, extra=""):
        o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" {extra}/>')

    if kind == "algal_spot":
        for x, y, r in [(140, 150, 25), (255, 195, 30), (165, 265, 19), (252, 110, 15), (120, 215, 12), (235, 295, 17)]:
            dot(x, y, r, "#C97A2B", 'stroke="#C9D6A0" stroke-width="6"')
            dot(x, y, r * .45, "#E39A45")
    elif kind == "brown_blight":
        o.append('<path d="M322 154C282 150 243 172 256 205C225 225 243 270 277 262C270 298 292 307 305 301C335 268 346 215 322 154Z" fill="#7A4A24" stroke="#D9B14A" stroke-width="9" stroke-linejoin="round"/>'
                 '<path d="M312 180c-34 6-42 22-32 38c-22 14-8 34 14 26" fill="none" stroke="#4F2D14" stroke-width="5"/>')
        dot(128, 275, 22, "#7A4A24", 'stroke="#D9B14A" stroke-width="7"')
    elif kind == "gray_blight":
        for x, y, r in [(260, 175, 52), (135, 255, 33)]:
            dot(x, y, r, "#C9C7BC", 'stroke="#6B4A2E" stroke-width="8"')
            dot(x, y, r * .66, "none", 'stroke="#8F8B7E" stroke-width="4"')
            dot(x, y, r * .34, "none", 'stroke="#8F8B7E" stroke-width="3"')
            for dx, dy in [(-.2, -.1), (.15, .05), (0, .25), (.05, -.28)]:
                dot(x + dx * r, y + dy * r, 3.5, "#1D1D1B")
    elif kind == "helopeltis":
        for x, y, r in [(135, 130, 14), (170, 175, 10), (250, 140, 17), (275, 215, 12), (230, 255, 15), (130, 230, 16), (175, 305, 11), (225, 90, 9), (110, 180, 9)]:
            dot(x, y, r, "#3A2418", 'stroke="#B5A04A" stroke-width="5"')
    elif kind == "red_spot":
        for x, y, r in [(145, 140, 17), (250, 160, 23), (130, 235, 21), (235, 270, 15), (275, 235, 10), (175, 300, 12), (232, 105, 11)]:
            dot(x, y, r, "#A52F24", 'stroke="#E58B4A" stroke-width="5"')
    return "".join(o)


def disease_img(kind: str) -> str:
    """Pakai foto assets/penyakit/<kode>.jpg bila ada; jika tidak, ilustrasi."""
    for ext in ("jpg", "jpeg", "png", "webp"):
        p = PROJECT_DIR / "assets" / "penyakit" / f"{kind}.{ext}"
        if p.exists():
            try:
                return data_uri(Image.open(p), "JPEG", 640)
            except Exception:  # noqa: BLE001
                break
    return svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">{leaf_art(kind)}</svg>')


def scope_uri() -> str:
    """Ilustrasi beranda: daun teh yang diperiksa dengan kaca pembesar."""
    return svg_uri(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 480">'
        '<circle cx="290" cy="240" r="222" fill="#fff" opacity=".08"/><circle cx="290" cy="240" r="170" fill="#fff" opacity=".08"/>'
        f'<g transform="translate(60 38) rotate(24 200 200)">{leaf_art("brown_blight")}</g>'
        '<path d="M432 342l74 80" stroke="#F2C94C" stroke-width="30" stroke-linecap="round"/>'
        '<circle cx="364" cy="268" r="100" fill="#fff" opacity=".16"/><circle cx="364" cy="268" r="100" fill="none" stroke="#fff" stroke-width="15"/>'
        '<path d="M300 228a76 76 0 0 1 52-36" fill="none" stroke="#fff" stroke-width="8" stroke-linecap="round" opacity=".8"/>'
        '<g fill="none" stroke="#F2C94C" stroke-width="6" stroke-linecap="round"><path d="M322 246v-22h22M408 224h22v22M430 292v22h-22M344 314h-22v-22"/></g></svg>')


def disease_cards(names) -> str:
    return '<div class="grid4">' + "".join(
        f'<div class="cls" style="--c:{CLASS_COLOR.get(n, ACC)}"><div class="pic"><img src="{disease_img(n)}" alt="{esc(LABELS.get(n, n))}"></div>'
        f'<b>{esc(LABELS.get(n, n))}</b><span>{esc(KNOWLEDGE[n]["signs"][0])}</span></div>' for n in names if n in KNOWLEDGE) + '</div>'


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
    S["scroll_top"] = True
    S["nav_count"] = S.get("nav_count", 0) + 1


def scroll_to_top() -> None:
    """Gulir ke atas sekali setelah pindah halaman."""
    with st.container(key="scrolltop"):
        if not S.pop("scroll_top", False):
            return
        js = """<script>
        /* pindah ke-__N__ */
        (() => {
          const d = document.querySelector('[data-testid="stApp"]') ? document : window.parent.document;
          const up = () => {
            d.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main')
             .forEach(el => el.scrollTo({top: 0, behavior: "instant"}));
            d.documentElement.scrollTop = 0;
          };
          up();
          setTimeout(up, 100);
          setTimeout(up, 300);
        })();
        </script>""".replace("__N__", str(S.get("nav_count", 0)))

        if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
            st.html(js, unsafe_allow_javascript=True)
        else:  # Streamlit versi lama
            import streamlit.components.v1 as components
            components.html(js, height=0)


def hidupkan() -> None:
    """Animasikan setiap bagian ketika masuk layar (berulang saat di-scroll lagi)."""
    js = """<script>
    (() => {
      const d = document.querySelector('[data-testid="stApp"]') ? document : window.parent.document;
      const w = d.defaultView;
      if (w.__tehAnim) return;
      const target = '.sec, .feat, .cls, .flow .f, .tipc, .tiplist .t, .member, .kpi, .viz, .card, .note, .hero-t, .fcol, .fbottom,'
        + '.pagehead > *, .st-key-ctaband h3, .st-key-ctaband p, .st-key-footer .stButton, [data-testid="stForm"], [data-testid="stExpander"]';
      const tampil = new w.IntersectionObserver(list => list.forEach(e => {
        if (e.intersectionRatio >= 0.1) e.target.dataset.muncul = "1";
      }), {threshold: [0.1]});
      /* diulang hanya setelah benar-benar jauh dari layar, agar tidak berkedip di tepi */
      const ulang = new w.IntersectionObserver(list => list.forEach(e => {
        const r = e.boundingClientRect;  /* bagian yang hanya terpotong bingkai tidak diulang */
        if (!e.isIntersecting && (r.top > w.innerHeight + 100 || r.bottom < -100)) e.target.dataset.muncul = "0";
      }), {rootMargin: "120px"});
      const pasang = () => d.querySelectorAll(target).forEach(el => {
        if (el.dataset.muncul !== undefined) return;
        const urut = Array.prototype.indexOf.call(el.parentElement.children, el);
        el.style.setProperty("--tunda", (urut % 4) * 0.12 + "s");
        el.dataset.muncul = "0";
        tampil.observe(el);
        ulang.observe(el);
      });
      w.__tehAnim = new w.MutationObserver(pasang);
      w.__tehAnim.observe(d.body, {childList: true, subtree: true});
      pasang();
    })();
    </script>"""
    with st.container(key="animjs"):
        if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
            st.html(js, unsafe_allow_javascript=True)
        else:  # Streamlit versi lama
            import streamlit.components.v1 as components
            components.html(js, height=0)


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
        f'<path d="{arc}" fill="none" stroke="rgba(20,60,35,.09)" stroke-width="12" stroke-linecap="round"/>'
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
        f'<div class="verdict" style="background:radial-gradient(500px 200px at 0% 0%,{c}30,transparent 70%),#fff;border-color:{c}66">'
        f'<div class="left"><div class="mark" style="background:{c};color:#fff">{meta["mark"]}</div>'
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
        f'" fill="none" stroke="rgba(20,60,35,{.16 if f == 1 else .08})" stroke-width="1"/>' for f in (.25, .5, .75, 1))
    spokes = "".join(f'<line x1="{cx}" y1="{cy}" x2="{pt(a, R)[0]:.1f}" y2="{pt(a, R)[1]:.1f}" stroke="rgba(20,60,35,.08)"/>' for a in ang)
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
            f'<polygon points="{poly}" fill="rgba(15,127,62,.28)" stroke="{ACC}" stroke-width="2" stroke-linejoin="round"/>{dots}{labels}</svg>')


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
            out += (f'<div style="background:rgba(15,127,62,{a:.2f});border-color:rgba(15,127,62,{min(1, a + .2):.2f})">'
                    f'{share[r, c] * 100:.0f}%<small>{names[r][c]}</small></div>')
    return f'<div class="fgrid">{out}</div>'


def attention_card_html(cam: np.ndarray) -> str:
    st_ = attention_stats(cam)
    cx, cy = 10 + 180 * st_["cx"], 10 + 120 * st_["cy"]
    grid = "".join(f'<line x1="{10 + 60 * k}" y1="10" x2="{10 + 60 * k}" y2="130" stroke="rgba(20,60,35,.07)"/>' for k in (1, 2))
    grid += "".join(f'<line x1="10" y1="{10 + 40 * k}" x2="190" y2="{10 + 40 * k}" stroke="rgba(20,60,35,.07)"/>' for k in (1, 2))
    svg = (f'<svg viewBox="0 0 200 140" role="img" aria-label="Pusat perhatian model" style="max-height:150px">'
           f'<rect x="10" y="10" width="180" height="120" rx="10" fill="rgba(20,60,35,.025)" stroke="rgba(20,60,35,.16)"/>{grid}'
           f'<line x1="{cx:.1f}" y1="10" x2="{cx:.1f}" y2="130" stroke="rgba(245,196,81,.35)" stroke-dasharray="3 3"/>'
           f'<line x1="10" y1="{cy:.1f}" x2="190" y2="{cy:.1f}" stroke="rgba(245,196,81,.35)" stroke-dasharray="3 3"/>'
           f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="14" fill="rgba(15,127,62,.2)"/><circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{GOLD}"/></svg>')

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
            f'<circle cx="60" cy="60" r="{r}" fill="none" stroke="rgba(20,60,35,.06)" stroke-width="13"/>{segs}'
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
        out += f'<line x1="34" x2="{W}" y1="{y}" y2="{y}" stroke="rgba(20,60,35,.08)"/><text x="2" y="{y + 4}" font-size="10" fill="{MUTE}">{g}</text>'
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
    grid = "".join(f'<line x1="40" x2="620" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="rgba(20,60,35,.08)"/><text x="2" y="{Y(v) + 4:.1f}" font-size="10" fill="{MUTE}">{v * 100:.0f}</text>' for v in (.88, .92, .96))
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


# ================================================================ header
with st.container(key="navbar"):
    cols = st.columns([2.8, 1, 1, 1.05, .85, .95, 1.6], vertical_alignment="center")
    cols[0].markdown(logo_html(), unsafe_allow_html=True)
    for col, (pid, label) in zip(cols[1:6], PAGES):
        with col:
            with st.container(key=f"nav-{'on' if S['page'] == pid else 'off'}-{pid}"):
                st.button(label, key=f"navbtn_{pid}", on_click=go, args=(pid,), **FULL)
    with cols[6]:
        with st.container(key="navcta"):
            st.button("Deteksi Daun", key="navbtn_uji", on_click=go, args=("uji",), **FULL)

scroll_to_top()
hidupkan()


# ================================================================ HALAMAN: BERANDA
def head(pill: str, title: str, sub: str = "") -> str:
    return f'<div class="sec"><span class="pill">{esc(pill)}</span><h2>{esc(title)}</h2>{f"<p>{esc(sub)}</p>" if sub else ""}</div>'


def band(inner: str, tone: str = "") -> None:
    """Bagian selebar layar: "" putih, "green" hijau, "mint" hijau muda."""
    st.markdown(f'<div class="band {tone}"><div class="wrap">{inner}</div></div>', unsafe_allow_html=True)


def page_home() -> None:
    st.markdown("<style>[data-testid='stMainBlockContainer'] > [data-testid='stVerticalBlock']{gap:0}</style>", unsafe_allow_html=True)
    with st.container(key="hero"):
        c1, c2 = st.columns([1.1, 1], gap="large", vertical_alignment="center")
        with c1:
            st.markdown('<div class="hero-t"><span class="pill">Pemeriksa daun teh berbasis AI</span>'
                        '<div class="big">Satu foto daun,<br><em>kebun lebih terjaga.</em></div>'
                        '<p>Foto daun yang mencurigakan. Teh Scope memperkirakan penyakit atau hamanya dan menunjukkan bagian yang diperiksa.</p></div>',
                        unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            b1.button("Periksa Daun Saya", type="primary", key="cta_start", on_click=go, args=("uji",), **FULL)
            b2.button("Lihat Daftar Penyakit", key="cta_about", on_click=go, args=("penyakit",), **FULL)
        with c2:
            st.markdown(f'<img class="scope" src="{scope_uri()}" alt="Daun teh diperiksa dengan kaca pembesar">', unsafe_allow_html=True)

    feats = [("scan", f"Deteksi {len(NAMES)} kondisi", "Penyakit, hama, daun sehat, dan penolakan foto bukan daun teh dalam satu model."),
             ("flame", "Grad-CAM transparan", "Peta panas menunjukkan bagian daun yang menjadi dasar prediksi model."),
             ("gauge", "Ambang keyakinan", "Bila model ragu, hasilnya 'Belum yakin' dan meminta foto ulang, bukan menebak."),
             ("layers", "Analisis massal", f"Proses hingga {MAX_BATCH} foto sekaligus lalu unduh hasilnya sebagai CSV."),
             ("image", "Cek kualitas foto", "Ketajaman, pencahayaan, dan resolusi diperiksa agar Anda tahu seberapa layak fotonya."),
             ("file", "Laporan siap unduh", "Simpan hasil sebagai laporan HTML, JSON, atau gambar Grad-CAM.")]
    band(head("Fitur", "Semua yang Anda butuhkan untuk memantau daun teh", "Dari satu foto sampai laporan, tanpa keahlian teknis.")
         + '<div class="grid3">' + "".join(f'<div class="feat"><div class="ico">{icon(i)}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>' for i, t, s in feats) + '</div>')

    flow = [("Unggah foto", "Ambil dari kamera atau pilih file JPG, PNG, WEBP, BMP hingga 10 MB."),
            ("Klasifikasi", f"{predictor.model_name} menghitung probabilitas {len(NAMES)} kelas."),
            ("Ambang keputusan", f"Confidence ≥ {predictor.threshold:.2f} diterima, di bawahnya 'belum yakin', foto non-teh ditolak."),
            ("Penjelasan", "Grad-CAM, langkah umum, dan laporan siap unduh.")]
    band(head("Cara kerja", "Dari foto sampai keputusan") + '<div class="flow">' + "".join(
        f'<div class="f"><div class="num">{n}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>' for n, (t, s) in enumerate(flow, 1)) + '</div>', "green")

    band(head("Cakupan", "Kondisi yang dapat dikenali") + disease_cards(NAMES))

    band(head("Tips", "Agar hasil lebih akurat") + '<div class="grid4">' + "".join(
        f'<div class="tipc"><div class="n">{n}</div><b>{esc(t)}</b><span>{esc(s)}</span></div>' for n, t, s in PHOTO_TIPS) + '</div>', "mint")

    with st.container(key="ctaband"):
        a, b = st.columns([2.4, 1], gap="large", vertical_alignment="center")
        a.markdown("<h3>Siap memeriksa daun teh Anda?</h3><p>Unggah satu foto dan lihat hasilnya langsung, gratis dan tanpa daftar.</p>", unsafe_allow_html=True)
        b.button("Coba sekarang →", type="primary", key="cta_bottom", on_click=go, args=("uji",), **FULL)


# ================================================================ HALAMAN: UJI COBA
def page_test() -> None:
    page_head("Deteksi Daun", "Analisis daun teh Anda",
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
                st.markdown('<div class="tiplist">' + "".join(
                    f'<div class="t"><i>{n}</i><div><b>{esc(t)}</b><br><span>{esc(x)}</span></div></div>' for n, t, x in PHOTO_TIPS)
                    + '</div>', unsafe_allow_html=True)
        if up is None:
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
def team_grid() -> None:
    st.markdown('<div class="grid3">' + "".join(
        f'<div class="member"><div class="av">{ini}</div><b>{esc(nm)}</b>'
        f'<span>NIM {esc(nim)}<br>Universitas Muhammadiyah Malang</span></div>'
        for nm, ini, nim in TEAM) + '</div>', unsafe_allow_html=True)


def page_about() -> None:
    page_head("Tentang", "Prototipe penelitian untuk pemantauan daun teh",
              "Teh Scope mengenali kondisi daun teh dari foto dan menjelaskan alasannya, bukan sekadar memberi label.")
    st.markdown('<div class="grid3">'
                f'<div class="feat"><div class="ico">{icon("scan")}</div><b>Apa itu Teh Scope?</b><span>Aplikasi computer vision yang mengenali {len(NAMES)} kelas: penyakit, hama, daun sehat, dan foto bukan daun teh.</span></div>'
                f'<div class="feat"><div class="ico">{icon("gauge")}</div><b>Mengapa transparan?</b><span>Setiap hasil disertai confidence, ambang keputusan, dan Grad-CAM agar bisa diperiksa manusia.</span></div>'
                f'<div class="feat"><div class="ico">{icon("building")}</div><b>Siapa pembuatnya?</b><span>Mahasiswa Universitas Muhammadiyah Malang sebagai bagian dari tugas besar. Hasil bersifat indikatif.</span></div>'
                '</div>', unsafe_allow_html=True)
    sec_head("Teknis", "Model yang digunakan")
    model_info()


def page_research() -> None:
    page_head("Riset", "Hasil evaluasi model", "Angka pengujian apa adanya, termasuk keterbatasannya.")
    if True:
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


def page_disease() -> None:
    page_head("Penyakit", "Penyakit dan hama daun teh", "Pilih kondisi untuk melihat ciri, penyebab, dan langkah umum penanganannya.")
    st.markdown(disease_cards(NAMES), unsafe_allow_html=True)
    st.caption("Gambar berupa ilustrasi ciri gejala, bukan foto asli.")
    if True:
        st.caption("Ringkasan umum untuk memahami tiap kelas. Bukan pengganti pemeriksaan lapangan atau saran penyuluh.")
        pick = st.selectbox("Pilih kondisi", list(NAMES), format_func=lambda n: LABELS.get(n, n))
        with st.container(border=True):
            g1, g2 = st.columns([1, 2.4], gap="large")
            g1.markdown(f'<div class="pic big-pic"><img src="{disease_img(pick)}" alt="{esc(LABELS.get(pick, pick))}"></div>', unsafe_allow_html=True)
            with g2:
                knowledge_panel(pick)
        section("Logika", "Cara model memutuskan")
        t = predictor.threshold
        st.markdown(
            f"""<div class="card"><div class="note ok"><span class="d"></span><span><b>Diterima.</b> Kelas teh tertinggi dengan confidence ≥ {t:.2f}.</span></div>
<div class="note warn"><span class="d"></span><span><b>Belum yakin.</b> Kelas teh tertinggi, tetapi confidence &lt; {t:.2f}. Foto ulang.</span></div>
<div class="note bad" style="margin:0"><span class="d"></span><span><b>Ditolak.</b> Prediksi tertinggi adalah bukan daun teh.</span></div></div>""", unsafe_allow_html=True)


def model_info() -> None:
    if True:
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
                    'style="color:#0F7F3E;font-size:.88rem;font-weight:600;text-decoration:none">Buka di Google Maps ↗</a>', unsafe_allow_html=True)

    sec_head("Tim", "Pengembang")
    team_grid()


# ================================================================ render halaman
{"beranda": page_home, "uji": page_test, "tentang": page_about, "penyakit": page_disease,
 "riset": page_research, "kontak": page_contact}[S["page"]]()

# ================================================================== footer
with st.container(key="footer"):
    f1, f2, f3 = st.columns([1.6, 0.8, 1.2], gap="large")
    with f1:
        st.markdown(f'<div class="fcol">{logo_html()}<p>Diagnosis visual daun teh berbasis computer vision, dengan tingkat keyakinan yang transparan.</p></div>',
                    unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="fcol"><h6>Navigasi</h6></div>', unsafe_allow_html=True)
        for pid, label in FOOT_PAGES:
            st.button(label, key=f"fnav_{pid}", on_click=go, args=(pid,))
    with f3:
        st.markdown(f'<div class="fcol"><h6>Hubungi kami</h6><p>Universitas Muhammadiyah Malang<br>Kampus 3, Jl. Raya Tlogomas No. 246<br>{esc(CONTACT_EMAIL or "-")}</p></div>',
                    unsafe_allow_html=True)
    st.markdown(
        f'<div class="fbottom"><span>© {datetime.now().year} <b>{esc(COPYRIGHT_HOLDER)}</b>. Hak cipta dilindungi.</span>'
        f'<span>{esc(COPYRIGHT_NOTE)} Foto hanya diproses di memori selama sesi.</span></div>', unsafe_allow_html=True)