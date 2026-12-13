import streamlit as st
import json
import sys
import importlib
import pandas as pd
import numpy as np
import altair as alt
from html import escape
from pathlib import Path
import joblib
import xgboost as xgb
from datetime import datetime

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Dashboard Klasifikasi Perawatan Gigi",
    page_icon=":material/dentistry:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. LOKASI FILE PENELITIAN
# =====================================================

BASE_DIR = Path(__file__).parent

FOLDER_HASIL = (
    BASE_DIR
    / "hasil_penelitian"
    / "Hasil_XGBoost_Final"
)

FOLDER_DATASET = FOLDER_HASIL / "Dataset"
FOLDER_EVALUASI = FOLDER_HASIL / "Evaluasi"
FOLDER_SHAP = FOLDER_HASIL / "SHAP"

FILE_JSON = FOLDER_HASIL / "Ringkasan_Ekspor.json"

FILE_DATASET = (
    FOLDER_DATASET / "Dataset_Analisis.csv"
)

FILE_METRIK = (
    FOLDER_EVALUASI / "Metrik_Evaluasi.xlsx"
)

FILE_REPORT = (
    FOLDER_EVALUASI / "Classification_Report.xlsx"
)

FILE_CM_PNG = (
    FOLDER_EVALUASI / "Confusion_Matrix.png"
)

FILE_CM_XLSX = (
    FOLDER_EVALUASI / "Confusion_Matrix.xlsx"
)

FILE_PENGULANGAN = (
    FOLDER_EVALUASI / "Evaluasi_20_Pengulangan.csv"
)

FILE_RINGKASAN_20 = (
    FOLDER_EVALUASI
    / "Ringkasan_Evaluasi_20_Pengulangan.xlsx"
)

FILE_HASIL_PREDIKSI = (
    FOLDER_EVALUASI / "Hasil_Prediksi_Data_Uji.csv"
)
FILE_RIWAYAT_KLASIFIKASI = (
    BASE_DIR / "Riwayat_Klasifikasi_Baru.csv"
)
# =====================================================
# LOKASI FILE MODEL XGBOOST
# =====================================================

FOLDER_MODEL = FOLDER_HASIL / "Model"

FILE_MODEL = FOLDER_MODEL / "model_xgboost_smotenc.json"

FILE_PREPROCESSOR = FOLDER_MODEL / "preprocessor.pkl"
FILE_LABEL_ENCODER = FOLDER_MODEL / "label_encoder.pkl"
FILE_DAFTAR_FITUR = FOLDER_MODEL / "daftar_fitur.pkl"

# =====================================================
# 3. MEMUAT DATA PENELITIAN
# =====================================================

@st.cache_data
def muat_data():

    if not FILE_JSON.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {FILE_JSON}"
        )

    if not FILE_DATASET.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {FILE_DATASET}"
        )

    with open(
        FILE_JSON,
        "r",
        encoding="utf-8"
    ) as file:

        informasi = json.load(file)

    dataset = pd.read_csv(FILE_DATASET)

    return informasi, dataset


try:

    informasi, df = muat_data()

except Exception as e:

    st.error(f"Gagal membaca data penelitian: {e}")
    st.stop()


# =====================================================
# 4. FUNGSI MEMBACA FILE EVALUASI
# =====================================================

@st.cache_data
def baca_excel(path):

    return pd.read_excel(path)


@st.cache_data
def baca_csv(path):

    return pd.read_csv(path)


def file_tersedia(path):

    return Path(path).exists()


def format_persen(nilai):

    return f"{nilai * 100:.2f}%"



# =====================================================
# 5. DESAIN GLOBAL DASHBOARD
# =====================================================

FOREST = "#168A4E"
SAGE = "#2FAE68"
MUSTARD = "#E5BD55"
ABU = "#9AA59E"

# Warna tetap untuk tujuh kategori (kunci = nama kelas pada label_encoder)
WARNA_KATEGORI = {
    "Preventif": "#168A4E",
    "Restoratif": "#E0A526",
    "Ortodontik": "#2E86AB",
    "Prostodontik": "#8E6BBF",
    "Periodontal": "#E07A5F",
    "Endodontik": "#D94F70",
    "Ekstraksi atau Bedah Mulut": "#5F6F68",
}

WARNA_CADANGAN = [
    "#168A4E", "#E0A526", "#2E86AB", "#8E6BBF",
    "#E07A5F", "#D94F70", "#5F6F68", "#9AA59E"
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --forest: #168A4E;
    --sage: #2FAE68;
    --white: #FFFFFF;
    --paper: #F4FAF5;
    --mustard: #E5BD55;
    --ink: #1F2A24;
    --muted: #66736B;
    --line: #DCEBE0;
}

/* TIPOGRAFI (font ikon bawaan tidak ditimpa) */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input,
.stApp button, .stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}

.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

.block-container {
    max-width: 1240px;
    padding: 2.8rem 2.5rem 4rem 2.5rem;
}

h1 {
    color: var(--forest) !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    padding-bottom: 0.2rem !important;
}
h2 { color: var(--forest) !important; font-size: 20px !important; }
h3 {
    color: var(--forest) !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}
hr { border-color: var(--line) !important; margin: 28px 0 !important; }

/* BAR ATAS */
.topbar {
    display: flex;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    padding-bottom: 12px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--line);
    font-size: 12.5px;
    color: var(--muted);
}
.topbar { align-items: center; }
.topbar b {
    color: var(--forest);
    font-weight: 700;
    font-size: 20px;
    letter-spacing: -0.01em;
}

.page-desc { color: var(--muted); font-size: 14px; margin: 0 0 24px 0; }

/* DERET ANGKA UTAMA: satu bidang, dipisah garis tipis */
.stats {
    display: flex;
    flex-wrap: wrap;
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 8px;
    margin: 4px 0 8px 0;
    overflow: hidden;
}
.stat {
    flex: 1 1 170px;
    padding: 18px 22px;
    box-shadow: 1px 0 0 var(--line), 0 1px 0 var(--line);
}
.stat-label { color: var(--muted); font-size: 12.5px; }
.stat-value {
    color: var(--forest);
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
}
.stat:first-child .stat-value::after {
    content: "";
    display: block;
    width: 24px;
    height: 3px;
    background: var(--mustard);
    margin-top: 6px;
}

/* DAFTAR DEFINISI */
.rows { border-top: 2px solid var(--forest); margin-bottom: 20px; }
.row {
    display: grid;
    grid-template-columns: minmax(130px, 36%) 1fr;
    gap: 16px;
    padding: 13px 0;
    border-bottom: 1px solid var(--line);
    font-size: 14px;
}
.row span:first-child { color: var(--muted); }
.row span:last-child { color: var(--ink); font-weight: 500; }

.note {
    border-left: 3px solid var(--mustard);
    padding: 4px 0 4px 14px;
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
}

/* SIDEBAR */
[data-testid="stSidebar"] { background: var(--forest); }
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span { color: #FFFFFF; }
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.16) !important;
    margin: 18px 0 !important;
}

.brand { display: flex; align-items: center; gap: 12px; }
.brand-mark {
    width: 36px; height: 36px;
    border-radius: 8px;
    background: var(--white);
    border-bottom: 3px solid var(--mustard);
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 13px;
}
[data-testid="stSidebar"] .brand-mark { color: var(--forest); }
.brand-name { font-weight: 700; font-size: 15px; line-height: 1.3; }
.brand-sub { font-size: 12px; opacity: 0.94; }
.user-name { font-size: 13.5px; font-weight: 600; }
.user-role { font-size: 12px; opacity: 0.94; margin-bottom: 8px; }

/* MENU NAVIGASI */
[data-testid="stSidebar"] div { color: #FFFFFF; }
[data-testid="stSidebar"] .brand-mark { color: var(--forest); }

[data-testid="stSidebar"] [class*="st-key-nav_"] button {
    width: 100%;
    min-height: 40px;
    justify-content: flex-start;
    text-align: left;
    padding: 8px 12px;
    border: none;
    border-radius: 6px;
    background: transparent;
    box-shadow: none;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button > div {
    width: 100%;
    justify-content: flex-start;
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {
    background: rgba(255,255,255,0.12);
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
    background: #E6F8EC;
    box-shadow: inset 3px 0 0 var(--mustard);
}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] div,
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] p,
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] span {
    color: var(--forest);
    font-weight: 600;
}

[data-testid="stSidebar"] .st-key-logout button {
    background: transparent;
    border: 1px solid rgba(255,255,255,0.45);
}
[data-testid="stSidebar"] .st-key-logout button:hover {
    background: rgba(255,255,255,0.12);
    border-color: #FFFFFF;
}

/* FORMULIR, INPUT, TOMBOL */
[data-testid="stForm"] {
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 24px;
}
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 6px;
    font-weight: 600;
    min-height: 40px;
}
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: var(--forest);
    border: 1px solid var(--forest);
    color: var(--white);
}
.stFormSubmitButton > button p,
.stDownloadButton > button p { color: var(--white); }
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: var(--sage);
    border-color: var(--sage);
    color: var(--white);
}

/* TAB (Input Manual / Upload CSV) */
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 10px 18px; }
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 14px; }
.stTabs [aria-selected="true"] p { color: var(--forest); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--forest); }

/* UNGGAH FILE */
[data-testid="stFileUploader"] section {
    background: var(--white);
    border: 1.5px dashed var(--sage);
    border-radius: 8px;
}

/* PANEL GRAFIK */
.panel-judul {
    color: var(--forest);
    font-size: 16px;
    font-weight: 600;
    margin: 0 0 4px 0;
}
.panel-ket { color: var(--muted); font-size: 12.5px; margin: 0 0 8px 0; }

/* DAFTAR DEFINISI 3 KOLOM (Data yang Dimasukkan) */
.rows-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    column-gap: 32px;
    border-top: 2px solid var(--forest);
    margin-bottom: 20px;
}
.rows-grid .row {
    display: flex;
    justify-content: space-between;
    gap: 16px;
}

/* TABEL DAN GAMBAR */
[data-testid="stDataFrame"] {
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
}
[data-testid="stImage"] img {
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 12px;
}

.login-title {
    text-align: center;
    color: var(--forest);
    font-size: 24px;
    font-weight: 700;
    margin-top: 8vh;
}
.login-sub {
    text-align: center;
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 20px;
}

/* KARTU HASIL KLASIFIKASI */
.hasil-card {
    background: var(--white);
    border: 1px solid var(--line);
    border-left: 5px solid var(--forest);
    border-radius: 8px;
    padding: 22px 26px;
    margin: 4px 0 8px 0;
}
.hasil-label {
    color: var(--muted);
    font-size: 12.5px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.hasil-nilai {
    color: var(--forest);
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.25;
    margin-top: 6px;
}
.hasil-nilai::after {
    content: "";
    display: block;
    width: 36px;
    height: 3px;
    background: var(--mustard);
    margin-top: 10px;
}
.hasil-info {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 28px;
    margin-top: 14px;
    color: var(--muted);
    font-size: 13px;
}
.hasil-info b { color: var(--ink); font-weight: 600; }

@media (max-width: 640px) {
    .hasil-nilai { font-size: 24px; }
    .block-container { padding: 2.5rem 1rem 3rem 1rem; }
    .row { grid-template-columns: 1fr; gap: 2px; }
    .rows-grid { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# KOMPONEN TAMPILAN (hanya untuk penyajian)
# =====================================================

def judul_halaman(judul, deskripsi):

    st.title(judul)
    st.markdown(
        f"<p class='page-desc'>{escape(deskripsi)}</p>",
        unsafe_allow_html=True
    )


def deret_angka(daftar):

    isi = "".join(
        "<div class='stat'>"
        f"<div class='stat-label'>{escape(str(label))}</div>"
        f"<div class='stat-value'>{escape(str(nilai))}</div>"
        "</div>"
        for label, nilai in daftar
    )

    st.markdown(
        f"<div class='stats'>{isi}</div>",
        unsafe_allow_html=True
    )


def daftar_baris(daftar, kolom=1):

    isi = "".join(
        "<div class='row'>"
        f"<span>{escape(str(label))}</span>"
        f"<span>{escape(str(nilai))}</span>"
        "</div>"
        for label, nilai in daftar
    )

    kelas = "rows-grid" if kolom == 3 else "rows"

    st.markdown(
        f"<div class='{kelas}'>{isi}</div>",
        unsafe_allow_html=True
    )


def grafik_batang(seri, judul_nilai, format_nilai):

    data = pd.DataFrame(
        {
            "Label": seri.index.astype(str),
            "Nilai": seri.values
        }
    )

    dasar = alt.Chart(data).encode(
        y=alt.Y(
            "Label:N",
            sort=None,
            title=None,
            axis=alt.Axis(labelLimit=220)
        ),
        x=alt.X(
            "Nilai:Q",
            title=judul_nilai,
            scale=alt.Scale(
                domain=[0, float(data["Nilai"].max() or 1) * 1.12]
            )
        ),
        tooltip=[
            alt.Tooltip("Label:N", title="Kategori"),
            alt.Tooltip(
                "Nilai:Q",
                title=judul_nilai,
                format=format_nilai
            )
        ]
    )

    batang = dasar.mark_bar(color=FOREST, size=20)

    angka = dasar.mark_text(
        align="left",
        dx=6,
        color="#1F2A24"
    ).encode(
        text=alt.Text("Nilai:Q", format=format_nilai)
    )

    st.altair_chart(
        (batang + angka).properties(height=alt.Step(36)),
        use_container_width=True
    )


# -----------------------------------------------------
# PIE CHART (dipakai input manual dan upload CSV)
# -----------------------------------------------------

def warna_untuk(nama, nomor):

    return WARNA_KATEGORI.get(
        str(nama),
        WARNA_CADANGAN[nomor % len(WARNA_CADANGAN)]
    )


def tabel_ringkasan_pie(seri, nama_nilai, desimal):

    """Tabel Kategori, nilai, dan persentase (urut terbesar)."""

    total = float(seri.sum())

    tabel = pd.DataFrame(
        {
            "Kategori": seri.index.astype(str),
            nama_nilai: seri.values.astype(float)
        }
    )

    tabel["Persentase (%)"] = (
        tabel[nama_nilai] / total * 100 if total > 0 else 0.0
    ).round(2)

    tabel[nama_nilai] = tabel[nama_nilai].round(desimal)

    if desimal == 0:
        tabel[nama_nilai] = tabel[nama_nilai].astype(int)

    return tabel.sort_values(
        nama_nilai, ascending=False
    ).reset_index(drop=True)


def pie_chart(seri, nama_nilai, format_tooltip):

    """
    Pie chart per kategori. 'seri' = Series dengan index nama kategori
    dan nilai angka (probabilitas atau jumlah data). Legenda memuat
    nama kategori dan persentase; warna tetap per kategori.
    """

    total = float(seri.sum())

    if total <= 0:
        st.info("Tidak ada data untuk ditampilkan pada pie chart.")
        return

    data = pd.DataFrame(
        {
            "Kategori": seri.index.astype(str),
            "Nilai": seri.values.astype(float)
        }
    )

    data["Persen"] = data["Nilai"] / total * 100
    data["Label"] = [
        f"{k} ({p:.1f}%)"
        for k, p in zip(data["Kategori"], data["Persen"])
    ]
    data["TeksPersen"] = [
        f"{p:.1f}%" if p >= 6 else ""
        for p in data["Persen"]
    ]

    warna = [
        warna_untuk(k, i)
        for i, k in enumerate(data["Kategori"])
    ]

    dasar = alt.Chart(data).encode(
        theta=alt.Theta("Nilai:Q", stack=True),
        order=alt.Order("Nilai:Q", sort="descending"),
        color=alt.Color(
            "Label:N",
            scale=alt.Scale(
                domain=data["Label"].tolist(),
                range=warna
            ),
            legend=alt.Legend(
                title="Kategori",
                orient="right",
                labelLimit=300,
                symbolType="circle",
                labelFontSize=12,
                titleFontSize=12
            )
        ),
        tooltip=[
            alt.Tooltip("Kategori:N", title="Kategori"),
            alt.Tooltip(
                "Nilai:Q",
                title=nama_nilai,
                format=format_tooltip
            ),
            alt.Tooltip(
                "Persen:Q",
                title="Persentase (%)",
                format=".2f"
            )
        ]
    )

    irisan = dasar.mark_arc(
        outerRadius=125,
        stroke="#FFFFFF",
        strokeWidth=2
    )

    teks = dasar.mark_text(
        radius=88,
        color="#FFFFFF",
        fontWeight="bold",
        fontSize=12
    ).encode(
        text=alt.Text("TeksPersen:N")
    )

    st.altair_chart(
        (irisan + teks)
        .properties(height=290)
        .configure_view(strokeWidth=0),
        use_container_width=True
    )

# =====================================================
# MEMUAT MODEL DAN PREPROCESSING
# =====================================================

@st.cache_resource
def muat_model():

    # 1. Memastikan semua file tersedia
    file_wajib = [
        FILE_MODEL,
        FILE_PREPROCESSOR,
        FILE_LABEL_ENCODER,
        FILE_DAFTAR_FITUR
    ]

    for file in file_wajib:
        if not file.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {file}"
            )

    # 2. Membaca model XGBoost dari JSON
    model = xgb.XGBClassifier()

    try:
        model.load_model(str(FILE_MODEL))
    except Exception as e:
        raise RuntimeError(
            f"Gagal membaca model XGBoost JSON: {e}"
        ) from e

    # 3. Membaca preprocessing dan encoder
    try:
        preprocessor = joblib.load(FILE_PREPROCESSOR)
        label_encoder = joblib.load(FILE_LABEL_ENCODER)
        daftar_fitur = joblib.load(FILE_DAFTAR_FITUR)

    except Exception as e:
        raise RuntimeError(
            f"Gagal membaca file preprocessing: {e}"
        ) from e

    return (
        model,
        preprocessor,
        label_encoder,
        daftar_fitur
    )

# =====================================================
# FUNGSI PREDIKSI DATA BARU
# =====================================================

def hitung_probabilitas(data):

    """
    Preprocessing yang sama dengan pelatihan (preprocessor.pkl),
    lalu probabilitas XGBoost untuk setiap kategori.
    Kolom hasil mengikuti urutan label_encoder.classes_.
    """

    model, preprocessor, label_encoder, daftar_fitur = muat_model()

    # Menyesuaikan urutan fitur
    data = data[list(daftar_fitur)]

    # Melakukan preprocessing
    data_proses = preprocessor.transform(data)

    # Probabilitas setiap kelas
    proba = np.asarray(model.predict_proba(data_proses))

    # Nama kategori sesuai indeks kelas model
    kelas = label_encoder.inverse_transform(
        np.arange(proba.shape[1])
    )

    return proba, np.asarray(kelas)


def prediksi_dengan_probabilitas(data):

    proba, kelas = hitung_probabilitas(data)

    kategori = str(kelas[int(proba[0].argmax())])

    return kategori, pd.Series(proba[0], index=kelas)


def prediksi_data_baru(data):

    kategori, _ = prediksi_dengan_probabilitas(data)

    return kategori

# =====================================================
# FUNGSI RIWAYAT KLASIFIKASI DATA BARU
# Hanya satu file CSV: FILE_RIWAYAT_KLASIFIKASI
# =====================================================

def baca_riwayat_klasifikasi():

    if not FILE_RIWAYAT_KLASIFIKASI.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            FILE_RIWAYAT_KLASIFIKASI,
            encoding="utf-8-sig"
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def simpan_hasil(
    data_baru,
    hasil_prediksi,
    waktu_prediksi,
    status,
    pemeriksa,
    catatan
):

    # Salin data yang dimasukkan
    data_simpan = data_baru.copy().reset_index(drop=True)

    # Tambahkan informasi hasil klasifikasi
    data_simpan["Kategori_Prediksi"] = str(hasil_prediksi)
    data_simpan["Waktu_Prediksi"] = waktu_prediksi

    # Tambahkan informasi pemeriksaan
    data_simpan["Status_Pemeriksaan"] = status
    data_simpan["Nama_Pemeriksa"] = pemeriksa.strip()
    data_simpan["Catatan_Pemeriksa"] = catatan.strip()

    # Gabungkan dengan riwayat sebelumnya
    riwayat_lama = baca_riwayat_klasifikasi()

    if riwayat_lama.empty:
        riwayat_gabungan = data_simpan
    else:
        riwayat_gabungan = pd.concat(
            [riwayat_lama, data_simpan],
            ignore_index=True
        )

    # Simpan ke CSV
    riwayat_gabungan.to_csv(
        FILE_RIWAYAT_KLASIFIKASI,
        index=False,
        encoding="utf-8-sig"
    )


def kosongkan_form_klasifikasi():

    # Semua kotak input memakai nomor versi pada key-nya.
    # Jika nomor naik, Streamlit membuat kotak input baru yang kosong.
    st.session_state.form_versi += 1


def hapus_hasil_prediksi():

    # Dipakai saat logout
    for kunci in [
        "prediksi",
        "probabilitas",
        "waktu_prediksi",
        "sudah_disimpan",
        "info_tersimpan",
        "hasil_csv",
        "pesan_riwayat"
    ]:
        st.session_state.pop(kunci, None)


def tampilkan_hasil_prediksi():

    # Tidak ada hasil -> tidak menampilkan apa pun
    if "prediksi" not in st.session_state:
        return

    data_baru, hasil_prediksi = st.session_state.prediksi
    probabilitas = st.session_state.get("probabilitas")
    waktu_prediksi = st.session_state.get("waktu_prediksi", "-")
    id_prediksi = st.session_state.get("id_prediksi", 0)

    st.divider()
    st.subheader("Hasil Klasifikasi")

    info_probabilitas = ""

    if probabilitas is not None:

        info_probabilitas = (
            "<span>Probabilitas tertinggi: "
            f"<b>{probabilitas.max() * 100:.2f}%</b></span>"
        )

    kartu_html = (
        "<div class='hasil-card'>"
        "<div class='hasil-label'>Kategori Tindakan Perawatan</div>"
        f"<div class='hasil-nilai'>{escape(str(hasil_prediksi))}</div>"
        "<div class='hasil-info'>"
        f"<span>Waktu prediksi: <b>{escape(str(waktu_prediksi))}</b></span>"
        "<span>Model: <b>XGBoost + SMOTENC</b></span>"
        f"{info_probabilitas}"
        "</div>"
        "</div>"
    )

    if probabilitas is None:

        st.markdown(kartu_html, unsafe_allow_html=True)

    else:

        kiri, kanan = st.columns([1, 1.25], gap="large")

        with kiri:

            st.markdown(kartu_html, unsafe_allow_html=True)

            st.markdown(
                "<p class='panel-judul'>Probabilitas per Kategori</p>"
                "<p class='panel-ket'>Nilai probabilitas dari "
                "model XGBoost (jumlah seluruh kategori = 1).</p>",
                unsafe_allow_html=True
            )

            st.dataframe(
                tabel_ringkasan_pie(
                    probabilitas, "Probabilitas", 4
                ),
                use_container_width=True,
                hide_index=True
            )

        with kanan:

            with st.container(border=True):

                st.markdown(
                    "<p class='panel-judul'>Persentase Hasil Prediksi</p>"
                    "<p class='panel-ket'>Pie chart berdasarkan "
                    "probabilitas prediksi untuk setiap kategori.</p>",
                    unsafe_allow_html=True
                )

                pie_chart(probabilitas, "Probabilitas", ".4f")

    st.subheader("Data yang Dimasukkan")

    daftar_baris([
        (fitur, data_baru.iloc[0][fitur])
        for fitur in data_baru.columns
    ], kolom=3)

    st.divider()
    st.subheader("Pemeriksaan Hasil Prediksi")

    # Jika sudah disimpan, tampilkan ringkasan saja
    if st.session_state.get("sudah_disimpan", False):

        info = st.session_state.get("info_tersimpan", {})

        daftar_baris([
            ("Status Pemeriksaan", info.get("status", "-")),
            ("Nama Pemeriksa", info.get("pemeriksa", "-")),
            ("Catatan Pemeriksa", info.get("catatan") or "-")
        ])

        return

    # Belum disimpan -> tampilkan formulir pemeriksaan.
    # Nomor prediksi dipakai pada key agar setiap prediksi baru
    # mulai dengan isian pemeriksaan yang kosong.
    kol_status, kol_nama, kol_catatan = st.columns(
        [1, 1.6, 1.6], gap="large"
    )

    with kol_status:

        status = st.radio(
            "Status Pemeriksaan",
            ["Sesuai", "Perlu Koreksi"],
            horizontal=True,
            key=f"status_pemeriksaan_{id_prediksi}"
        )

    with kol_nama:

        pemeriksa = st.text_input(
            "Nama Pemeriksa",
            key=f"nama_pemeriksa_{id_prediksi}"
        )

    with kol_catatan:

        catatan = st.text_area(
            "Catatan Pemeriksa",
            placeholder="Masukkan catatan jika diperlukan...",
            height=68,
            key=f"catatan_pemeriksa_{id_prediksi}"
        )

    if st.button(
        "Simpan Hasil Pemeriksaan",
        use_container_width=True,
        key=f"tombol_simpan_pemeriksaan_{id_prediksi}"
    ):

        if not pemeriksa.strip():

            st.warning("Nama pemeriksa harus diisi.")

        else:

            try:

                simpan_hasil(
                    data_baru,
                    hasil_prediksi,
                    waktu_prediksi,
                    status,
                    pemeriksa,
                    catatan
                )

            except Exception as e:

                st.error(f"Gagal menyimpan data: {e}")

            else:

                # Hasil klasifikasi TIDAK dihapus
                st.session_state.sudah_disimpan = True
                st.session_state.info_tersimpan = {
                    "status": status,
                    "pemeriksa": pemeriksa.strip(),
                    "catatan": catatan.strip()
                }

                # Kosongkan formulir input data baru
                kosongkan_form_klasifikasi()

                st.rerun()


def simpan_riwayat(riwayat):

    # Menimpa file riwayat dengan data terbaru (setelah hapus / edit)
    riwayat.to_csv(
        FILE_RIWAYAT_KLASIFIKASI,
        index=False,
        encoding="utf-8-sig"
    )


def tampilkan_riwayat_klasifikasi():

    st.divider()
    st.subheader("Riwayat Klasifikasi Data Baru")

    # Pesan hasil hapus (muncul setelah halaman dimuat ulang)
    pesan = st.session_state.pop("pesan_riwayat", None)

    if pesan:
        st.success(pesan)

    riwayat = baca_riwayat_klasifikasi()

    if riwayat.empty:

        st.info("Belum ada riwayat klasifikasi data baru.")
        return

    st.metric("Total Data Klasifikasi", len(riwayat))

    if "versi_riwayat" not in st.session_state:
        st.session_state.versi_riwayat = 0

    st.caption(
        "Centang kolom Hapus pada baris yang ingin dihapus, "
        "lalu tekan Hapus Baris Terpilih."
    )

    # Data terbaru ditampilkan paling atas.
    # Indeks asli dipertahankan agar baris yang dihapus
    # dapat dicocokkan kembali dengan file riwayat.
    tabel_edit = riwayat.iloc[::-1].copy()
    tabel_edit.insert(0, "Hapus", False)

    hasil_edit = st.data_editor(
        tabel_edit,
        column_config={
            "Hapus": st.column_config.CheckboxColumn(
                "Hapus",
                default=False
            )
        },
        disabled=[
            kolom for kolom in tabel_edit.columns
            if kolom != "Hapus"
        ],
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        key=f"editor_riwayat_{st.session_state.versi_riwayat}"
    )

    if st.button(
        "Hapus Baris Terpilih",
        key="tombol_hapus_riwayat",
        use_container_width=True
    ):

        indeks_hapus = hasil_edit.index[hasil_edit["Hapus"]]

        if len(indeks_hapus) == 0:

            st.warning("Belum ada baris yang dicentang untuk dihapus.")

        else:

            try:

                simpan_riwayat(riwayat.drop(index=indeks_hapus))

            except Exception as e:

                st.error(f"Gagal menghapus data: {e}")

            else:

                st.session_state.versi_riwayat += 1
                st.session_state.pesan_riwayat = (
                    f"{len(indeks_hapus)} data riwayat berhasil dihapus."
                )
                st.rerun()

    csv_riwayat = riwayat.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Riwayat Klasifikasi CSV",
        data=csv_riwayat,
        file_name="Riwayat_Klasifikasi_Baru.csv",
        mime="text/csv",
        use_container_width=True
    )


# =====================================================
# FUNGSI UPLOAD CSV (PREDIKSI BANYAK DATA)
#
# Standardisasi diagnosis dan ekstraksi kode gigi TIDAK ditulis
# ulang di sini. Keduanya dipanggil dari file
# preprocessing_penelitian.py (satu folder dengan app.py) yang
# diisi dengan kode preprocessing asli penelitian.
# =====================================================

KOLOM_CSV_MENTAH = ["Usia", "Diagnosis", "Kode_Gigi"]
KOLOM_GIGI = ["Rahang", "Sisi", "Jenis_Gigi", "Status_Gigi"]


def muat_fungsi_preprocessing():

    """Mengembalikan (standardisasi_diagnosis, ekstrak_fitur_gigi)
    atau None jika modul preprocessing belum tersedia."""

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    importlib.invalidate_caches()

    try:
        modul = importlib.import_module("preprocessing_penelitian")
    except ImportError:
        return None

    standardisasi = getattr(modul, "standardisasi_diagnosis", None)
    ekstraksi = getattr(modul, "ekstrak_fitur_gigi", None)

    if callable(standardisasi) and callable(ekstraksi):
        return standardisasi, ekstraksi

    return None


def baca_file_csv_unggahan(file):

    """Membaca CSV dengan deteksi pemisah (, atau ;) dan encoding."""

    for encoding in ("utf-8-sig", "latin-1"):

        file.seek(0)

        try:
            return pd.read_csv(
                file,
                sep=None,
                engine="python",
                encoding=encoding
            )
        except UnicodeDecodeError:
            continue

    raise ValueError("Encoding file CSV tidak dikenali.")


def siapkan_fitur_dari_csv(data_csv, daftar_fitur):

    """
    Mengubah isi CSV menjadi fitur model.
    - Jika CSV sudah memiliki seluruh kolom fitur model, dipakai langsung.
    - Jika CSV memiliki Usia, Diagnosis, Kode_Gigi, fitur dibuat oleh
      fungsi preprocessing penelitian.
    """

    daftar_fitur = list(daftar_fitur)

    if all(kolom in data_csv.columns for kolom in daftar_fitur):

        return data_csv[daftar_fitur].copy()

    kurang = [
        kolom for kolom in KOLOM_CSV_MENTAH
        if kolom not in data_csv.columns
    ]

    if kurang:

        raise ValueError(
            "Kolom CSV tidak lengkap. Kolom yang diperlukan: "
            + ", ".join(KOLOM_CSV_MENTAH)
            + ". Kolom yang belum ada: "
            + ", ".join(kurang) + "."
        )

    fungsi = muat_fungsi_preprocessing()

    if fungsi is None:

        raise ValueError(
            "File preprocessing_penelitian.py belum tersedia atau "
            "belum memuat fungsi standardisasi_diagnosis() dan "
            "ekstrak_fitur_gigi(). Isi file tersebut dengan kode "
            "preprocessing penelitian, lalu coba lagi."
        )

    standardisasi, ekstraksi = fungsi

    try:

        diagnosis = data_csv["Diagnosis"].fillna("").astype(str)
        kode_gigi = data_csv["Kode_Gigi"].fillna("").astype(str)

        usia = pd.to_numeric(data_csv["Usia"], errors="coerce")

        # Sama dengan notebook: usia di luar 0-120 dianggap tidak valid
        usia = usia.where((usia >= 0) & (usia <= 120))

        fitur = pd.DataFrame({"Usia": usia})

        fitur["Diagnosis_Standar"] = [
            standardisasi(nilai) for nilai in diagnosis
        ]

        hasil_gigi = [ekstraksi(nilai) for nilai in kode_gigi]

    except NotImplementedError as e:

        raise ValueError(
            f"Fungsi preprocessing belum diisi: {e}"
        ) from e

    for kolom in KOLOM_GIGI:

        try:
            fitur[kolom] = [hasil[kolom] for hasil in hasil_gigi]
        except (KeyError, TypeError) as e:
            raise ValueError(
                "ekstrak_fitur_gigi() harus mengembalikan dict "
                f"berisi kunci {', '.join(KOLOM_GIGI)}. "
                f"Kunci bermasalah: {e}"
            ) from e

    return fitur[daftar_fitur]


def hitung_nilai_asing(fitur):

    """Jumlah baris yang memuat kategori yang tidak dikenal
    preprocessor (akan diberi kode -1 oleh OrdinalEncoder)."""

    try:

        _, preprocessor, _, _ = muat_model()

        daftar = preprocessor.transformers_

        for nama, transformer, kolom in daftar:

            if nama != "kategorikal":
                continue

            encoder = transformer.named_steps["encoder"]

            asing = pd.Series(False, index=fitur.index)

            for nama_kolom, kategori in zip(
                kolom, encoder.categories_
            ):

                nilai = (
                    fitur[nama_kolom]
                    .fillna("Tidak diketahui")
                    .astype(str)
                )

                asing = asing | ~nilai.isin(set(kategori))

            return int(asing.sum())

    except Exception:

        return None

    return None


def proses_csv(file):

    """Membaca, memproses, dan memprediksi seluruh baris CSV."""

    _, _, label_encoder, daftar_fitur = muat_model()

    data_csv = baca_file_csv_unggahan(file)

    if data_csv.empty:
        raise ValueError("File CSV tidak berisi data.")

    data_csv.columns = [str(k).strip() for k in data_csv.columns]

    fitur = siapkan_fitur_dari_csv(data_csv, daftar_fitur)

    peringatan = []

    usia_kosong = int(
        pd.to_numeric(fitur["Usia"], errors="coerce").isna().sum()
    ) if "Usia" in fitur.columns else 0

    if usia_kosong:
        peringatan.append(
            f"{usia_kosong} baris memiliki Usia kosong atau bukan "
            "angka; nilainya diisi median oleh preprocessor."
        )

    jumlah_asing = hitung_nilai_asing(fitur)

    if jumlah_asing:
        peringatan.append(
            f"{jumlah_asing} baris memuat kategori yang tidak dikenal "
            "model (tidak ada pada data pelatihan). Prediksi baris "
            "tersebut kurang dapat diandalkan."
        )

    proba, kelas = hitung_probabilitas(fitur)

    indeks = proba.argmax(axis=1)

    hasil = data_csv.copy()

    for kolom in fitur.columns:
        if kolom not in hasil.columns:
            hasil[kolom] = fitur[kolom].values

    hasil["Kategori_Prediksi"] = kelas[indeks]
    hasil["Probabilitas_Tertinggi (%)"] = (
        proba.max(axis=1) * 100
    ).round(2)

    distribusi = (
        hasil["Kategori_Prediksi"]
        .value_counts()
        .reindex(list(kelas), fill_value=0)
    )

    return {
        "tabel": hasil,
        "distribusi": distribusi,
        "peringatan": peringatan,
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


def tampilkan_hasil_csv():

    paket = st.session_state.get("hasil_csv")

    if not paket:
        return

    tabel = paket["tabel"]
    distribusi = paket["distribusi"]

    st.divider()
    st.subheader("Hasil Klasifikasi File CSV")

    for pesan in paket["peringatan"]:
        st.warning(pesan)

    terbanyak = distribusi.idxmax()

    deret_angka([
        ("Total Data", f"{len(tabel):,}"),
        ("Kategori Terbanyak", terbanyak),
        (
            "Kategori Muncul",
            f"{int((distribusi > 0).sum())} dari {len(distribusi)}"
        )
    ])

    st.caption(
        f"Diproses pada {paket['waktu']} dengan model "
        "XGBoost + SMOTENC."
    )

    kiri, kanan = st.columns([1, 1.25], gap="large")

    with kiri:

        st.markdown(
            "<p class='panel-judul'>Jumlah Data per Kategori</p>"
            "<p class='panel-ket'>Rekap hasil prediksi seluruh "
            "baris CSV.</p>",
            unsafe_allow_html=True
        )

        st.dataframe(
            tabel_ringkasan_pie(distribusi, "Jumlah Data", 0),
            use_container_width=True,
            hide_index=True
        )

    with kanan:

        with st.container(border=True):

            st.markdown(
                "<p class='panel-judul'>Distribusi Kategori Prediksi</p>"
                "<p class='panel-ket'>Pie chart jumlah dan persentase "
                "setiap kategori.</p>",
                unsafe_allow_html=True
            )

            pie_chart(distribusi, "Jumlah Data", ",d")

    st.subheader("Hasil Prediksi Setiap Baris")

    st.dataframe(
        tabel,
        use_container_width=True,
        hide_index=True
    )

    kol_unduh, kol_hapus = st.columns(2, gap="large")

    with kol_unduh:

        st.download_button(
            label="Download Hasil Prediksi CSV",
            data=tabel.to_csv(index=False).encode("utf-8-sig"),
            file_name="Hasil_Prediksi_CSV.csv",
            mime="text/csv",
            use_container_width=True
        )

    with kol_hapus:

        if st.button(
            "Hapus Hasil CSV",
            key="hapus_hasil_csv",
            use_container_width=True
        ):

            st.session_state.pop("hasil_csv", None)
            st.rerun()


def tampilkan_upload_csv():

    st.markdown(
        "<div class='note'>"
        "Unggah file CSV dengan kolom <b>Usia</b>, "
        "<b>Diagnosis</b>, dan <b>Kode_Gigi</b>. Kode gigi (mis. 16 "
        "atau 1.6) diubah menjadi Rahang, Sisi, Jenis_Gigi, dan "
        "Status_Gigi memakai aturan penelitian. Isi kolom Diagnosis "
        "harus berupa nama diagnosis standar seperti pada dataset "
        "penelitian (mis. Karies Dentin (KD))."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    kol_file, kol_templat = st.columns(
        [4, 1], gap="large", vertical_alignment="bottom"
    )

    with kol_file:

        file = st.file_uploader(
            "Pilih file CSV",
            type=["csv"],
            key="upload_csv_klasifikasi"
        )

    with kol_templat:

        st.download_button(
            label="Unduh Templat Kolom CSV",
            data=(",".join(KOLOM_CSV_MENTAH) + "\n").encode("utf-8-sig"),
            file_name="Templat_Upload_Klasifikasi.csv",
            mime="text/csv",
            use_container_width=True
        )

    if file is None:
        st.info("Belum ada file yang dipilih.")
        tampilkan_hasil_csv()
        return

    if st.button(
        "Klasifikasikan File CSV",
        key="tombol_klasifikasi_csv",
        use_container_width=True
    ):

        try:

            with st.spinner("Memproses dan memprediksi data..."):
                st.session_state.hasil_csv = proses_csv(file)

        except Exception as e:

            st.session_state.pop("hasil_csv", None)
            st.error(f"Gagal memproses file CSV: {e}")

    tampilkan_hasil_csv()


# =====================================================
# 6. STATUS LOGIN
# =====================================================

if "login" not in st.session_state:

    st.session_state.login = False


# =====================================================
# 7. HALAMAN LOGIN
# =====================================================

if not st.session_state.login:

    kiri, tengah, kanan = st.columns([1, 1.2, 1])

    with tengah:

        st.markdown(
            "<div class='login-title'>Login Dashboard</div>"
            "<div class='login-sub'>"
            "Klasifikasi Tindakan Perawatan Gigi"
            "</div>",
            unsafe_allow_html=True
        )

        with st.form("form_login"):

            username = st.text_input(
                "Username",
                placeholder="Masukkan username"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Masukkan password"
            )

            tombol = st.form_submit_button(
                "Masuk",
                use_container_width=True
            )

            if tombol:

                try:

                    akun = st.secrets["credentials"]

                    if (
                        username == akun["username"]
                        and password == akun["password"]
                    ):

                        st.session_state.login = True
                        st.rerun()

                    else:

                        st.error(
                            "Username atau password salah!"
                        )

                except Exception:

                    st.error(
                        "Konfigurasi login tidak ditemukan. "
                        "Periksa file .streamlit/secrets.toml."
                    )

        st.caption(
            "Akses dibatasi untuk pengguna terdaftar."
        )


# =====================================================
# 8. DASHBOARD SETELAH LOGIN
# =====================================================

else:
    if "form_versi" not in st.session_state:
        st.session_state.form_versi = 0
    # -------------------------------------------------
    # SIDEBAR
    # -------------------------------------------------

    st.sidebar.markdown(
        "<div class='brand'>"
        "<div class='brand-mark'>"
        "<svg viewBox='0 0 24 24' width='22' height='22' "
        "fill='#168A4E' xmlns='http://www.w3.org/2000/svg'>"
        "<path d='M12 5.5c-1.2-1.1-2.6-1.5-4-1.5-2.3 0-4 1.8-4 4.4 "
        "0 2 .8 3.4 1.4 5.2.6 1.8.7 3.7 1.1 5.1.3 1 1 1.8 1.9 1.8 "
        "1.2 0 1.6-1.1 1.9-2.4.3-1.4.6-2.9 1.7-2.9s1.4 1.5 1.7 2.9"
        "c.3 1.3.7 2.4 1.9 2.4.9 0 1.6-.8 1.9-1.8.4-1.4.5-3.3 "
        "1.1-5.1.6-1.8 1.4-3.2 1.4-5.2C20 5.8 18.3 4 16 4"
        "c-1.4 0-2.8.4-4 1.5z'/>"
        "</svg>"
        "</div>"
        "<div>"
        "<div class='brand-name'>Dashboard XGBoost</div>"
        "<div class='brand-sub'>Perawatan Gigi</div>"
        "</div></div>",
        unsafe_allow_html=True
    )

    st.sidebar.divider()

    ikon_menu = {
        "Dashboard": ":material/space_dashboard:",
        "Distribusi Kategori": ":material/bar_chart:",
        "Evaluasi Model": ":material/monitoring:",
        "Confusion Matrix": ":material/grid_on:",
        "Interpretasi SHAP": ":material/insights:",
        "Hasil Klasifikasi": ":material/table_rows:",
        "Klasifikasi Baru": ":material/edit_note:"
    }

    if "menu" not in st.session_state:

        st.session_state.menu = "Dashboard"

    def pilih_menu(nama):

        st.session_state.menu = nama

    for nomor, (nama, ikon) in enumerate(ikon_menu.items()):

        st.sidebar.button(
            nama,
            key=f"nav_{nomor}",
            icon=ikon,
            type=(
                "primary"
                if st.session_state.menu == nama
                else "secondary"
            ),
            on_click=pilih_menu,
            args=(nama,),
            use_container_width=True
        )

    menu = st.session_state.menu

    st.sidebar.divider()

    st.sidebar.markdown(
        "<div class='user-name'>Admin</div>"
        "<div class='user-role'>Peneliti, pengguna aktif</div>",
        unsafe_allow_html=True
    )

    if st.sidebar.button(
        "Keluar (Logout)",
        key="logout",
        icon=":material/logout:",
        use_container_width=True
    ):

        st.session_state.login = False
        st.session_state.menu = "Dashboard"
        hapus_hasil_prediksi()
        st.rerun()

    # -------------------------------------------------
    # HEADER UTAMA
    # -------------------------------------------------

    st.markdown(
        "<div class='topbar'>"
        "<span><b>Sistem Klasifikasi Kategori Tindakan "
        "Perawatan Gigi</b></span>"
        "<span>Metode XGBoost + SHAP &nbsp;|&nbsp; "
        "Pengguna: Admin</span>"
        "</div>",
        unsafe_allow_html=True
    )


    # =================================================
    # 9. DASHBOARD UTAMA
    # =================================================

    if menu == "Dashboard":

        judul_halaman(
            "Dashboard Utama",
            "Ringkasan informasi penelitian klasifikasi "
            "kategori tindakan perawatan gigi."
        )

        deret_angka([
            ("Jumlah Data", f"{informasi['Jumlah_Dataset']:,}"),
            ("Jumlah Kategori", informasi["Jumlah_Kelas"]),
            ("Algoritma", "XGBoost"),
            ("Data Pengujian", f"{informasi['Jumlah_Data_Uji']:,}")
        ])

        st.write("")

        kiri, kanan = st.columns([1.6, 1], gap="large")

        with kiri:

            st.subheader("Ringkasan Penelitian")

            daftar_baris([
                ("Data", "Rekam medis tindakan perawatan gigi"),
                ("Target", "Kategori tindakan perawatan gigi"),
                ("Algoritma", "Extreme Gradient Boosting"),
                ("Penanganan ketidakseimbangan", "SMOTENC"),
                ("Interpretasi model", "SHAP"),
                ("Nama model", informasi["Model"]),
                (
                    "Metrik evaluasi",
                    "Accuracy, Precision, Recall, F1-Score, "
                    "dan Macro F1-Score"
                )
            ])

        with kanan:

            st.subheader("Fitur yang Digunakan")

            daftar_baris([
                (f"Fitur {nomor}", fitur)
                for nomor, fitur in enumerate(
                    informasi["Fitur"], start=1
                )
            ])

            st.caption(
                f"{informasi['Jumlah_Fitur']} fitur, "
                f"{informasi['Jumlah_Kelas']} kategori"
            )

            st.markdown(
                "<div class='note'>"
                "Dashboard menyajikan hasil pengolahan dan "
                "evaluasi model serta klasifikasi data baru, "
                "bukan untuk melatih model."
                "</div>",
                unsafe_allow_html=True
            )


    # =================================================
    # 10. DISTRIBUSI KATEGORI
    # =================================================

    elif menu == "Distribusi Kategori":

        judul_halaman(
            "Distribusi Kategori Tindakan",
            "Distribusi jumlah data berdasarkan kategori "
            "tindakan perawatan gigi."
        )

        distribusi = (
            df["Kategori_Perawatan"]
            .value_counts()
            .reindex(
                informasi["Kategori"],
                fill_value=0
            )
        )

        kiri, kanan = st.columns([1.7, 1], gap="large")

        with kiri:

            st.subheader(
                "Jumlah Data per Kategori Tindakan"
            )

            grafik_batang(distribusi, "Jumlah Data", ",d")

        with kanan:

            st.subheader("Tabel Distribusi")

            tabel_distribusi = (
                distribusi
                .rename_axis("Kategori")
                .reset_index(name="Jumlah Data")
            )

            st.dataframe(
                tabel_distribusi,
                hide_index=True,
                use_container_width=True
            )

            st.divider()

            st.subheader(
                "Informasi Ketidakseimbangan"
            )

            jumlah_terbanyak = distribusi.max()
            jumlah_tersedikit = distribusi.min()

            rasio = (
                jumlah_terbanyak / jumlah_tersedikit
                if jumlah_tersedikit > 0
                else 0
            )

            st.write(
                f"Kategori terbanyak: "
                f"**{distribusi.idxmax()}**"
            )

            st.write(
                f"Kategori tersedikit: "
                f"**{distribusi.idxmin()}**"
            )

            deret_angka([
                ("Rasio Mayoritas : Minoritas", f"{rasio:.2f} : 1")
            ])

        st.divider()

        st.caption(
            f"Total data yang ditampilkan: "
            f"{distribusi.sum():,} data"
        )


    # =================================================
    # 11. EVALUASI MODEL
    # =================================================

    elif menu == "Evaluasi Model":

        judul_halaman(
            "Evaluasi Kinerja Model",
            "Hasil evaluasi model XGBoost + SMOTENC "
            "pada data uji dan 20 kali pengulangan."
        )

        # MEMBACA FILE EVALUASI

        file_wajib = [
            FILE_METRIK,
            FILE_REPORT,
            FILE_RINGKASAN_20,
            FILE_PENGULANGAN
        ]

        file_hilang = [
            str(f)
            for f in file_wajib
            if not f.exists()
        ]

        if file_hilang:

            st.error(
                "File evaluasi tidak ditemukan:\n"
                + "\n".join(file_hilang)
            )

        else:

            metrik = baca_excel(FILE_METRIK)

            laporan = baca_excel(FILE_REPORT)

            ringkasan_20 = baca_excel(
                FILE_RINGKASAN_20
            )

            pengulangan = baca_csv(
                FILE_PENGULANGAN
            )

            # A. EVALUASI DATA UJI AKHIR

            st.subheader(
                "A. Evaluasi pada Data Uji Akhir"
            )

            st.caption(
                f"Jumlah data uji: "
                f"{informasi['Jumlah_Data_Uji']} data"
            )

            nilai = dict(
                zip(
                    metrik["Metrik"],
                    metrik["Nilai"]
                )
            )

            deret_angka([
                ("Accuracy", format_persen(nilai["Accuracy"])),
                (
                    "Precision Macro",
                    format_persen(nilai["Precision Macro"])
                ),
                ("Recall Macro", format_persen(nilai["Recall Macro"])),
                (
                    "F1-Score Macro",
                    format_persen(nilai["F1-Score Macro"])
                )
            ])

            st.divider()

            # B. CLASSIFICATION REPORT

            st.subheader(
                "B. Evaluasi Berdasarkan Kategori"
            )

            laporan = laporan.rename(
                columns={
                    "Unnamed: 0": "Kategori"
                }
            )

            laporan_kategori = laporan[
                ~laporan["Kategori"].isin(
                    [
                        "accuracy",
                        "macro avg",
                        "weighted avg"
                    ]
                )
            ].copy()

            laporan_tampil = laporan_kategori.copy()

            for kolom in [
                "precision",
                "recall",
                "f1-score"
            ]:

                laporan_tampil[kolom] = (
                    laporan_tampil[kolom] * 100
                ).round(2)

            laporan_tampil = laporan_tampil.rename(
                columns={
                    "Kategori": "Kategori Perawatan",
                    "precision": "Precision (%)",
                    "recall": "Recall (%)",
                    "f1-score": "F1-Score (%)",
                    "support": "Jumlah Data Uji"
                }
            )

            st.dataframe(
                laporan_tampil,
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Perbandingan F1-Score Setiap Kategori"
            )

            grafik_f1 = (
                laporan_kategori[
                    ["Kategori", "f1-score"]
                ]
                .set_index("Kategori")
                * 100
            )

            grafik_batang(
                grafik_f1["f1-score"],
                "F1-Score (%)",
                ".2f"
            )

            st.divider()

            # C. EVALUASI 20 PENGULANGAN

            st.subheader(
                "C. Evaluasi Berdasarkan 20 Pengulangan"
            )

            ringkasan_tampil = ringkasan_20.copy()

            kolom_ringkasan = [
                "Rata_Rata",
                "Standar_Deviasi",
                "Minimum",
                "Maksimum"
            ]

            for kolom in kolom_ringkasan:

                ringkasan_tampil[kolom] = (
                    ringkasan_tampil[kolom] * 100
                ).round(2)

            ringkasan_tampil = ringkasan_tampil.rename(
                columns={
                    "Rata_Rata": "Rata-rata (%)",
                    "Standar_Deviasi": "Standar Deviasi (%)",
                    "Minimum": "Minimum (%)",
                    "Maksimum": "Maksimum (%)"
                }
            )

            st.dataframe(
                ringkasan_tampil,
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "Grafik Hasil 20 Pengulangan"
            )

            grafik_pengulangan = (
                pengulangan
                .set_index("Pengulangan")[
                    [
                        "Accuracy",
                        "Precision_Macro",
                        "Recall_Macro",
                        "F1_Macro"
                    ]
                ]
                * 100
            )

            grafik_pengulangan = (
                grafik_pengulangan.rename(
                    columns={
                        "Precision_Macro": "Precision Macro",
                        "Recall_Macro": "Recall Macro",
                        "F1_Macro": "F1-Score Macro"
                    }
                )
            )

            st.line_chart(
                grafik_pengulangan,
                color=[FOREST, SAGE, MUSTARD, ABU]
            )

            st.caption(
                "Grafik memperlihatkan perubahan nilai "
                "metrik pada setiap pengulangan."
            )


    # =================================================
    # 12. CONFUSION MATRIX
    # =================================================

    elif menu == "Confusion Matrix":

        judul_halaman(
            "Confusion Matrix",
            "Visualisasi perbandingan kategori aktual "
            "dan kategori prediksi model XGBoost."
        )

        # GAMBAR CONFUSION MATRIX

        if FILE_CM_PNG.exists():

            st.subheader(
                "Visualisasi Confusion Matrix"
            )

            st.image(
                str(FILE_CM_PNG),
                caption=(
                    "Confusion Matrix "
                    "XGBoost + SMOTENC"
                ),
                use_container_width=True
            )

        else:

            st.error(
                "File Confusion_Matrix.png tidak ditemukan."
            )

        st.divider()

        # TABEL CONFUSION MATRIX

        if FILE_CM_XLSX.exists():

            st.subheader(
                "Tabel Confusion Matrix"
            )

            cm = baca_excel(FILE_CM_XLSX)

            if "Kategori_Aktual" in cm.columns:

                cm = cm.set_index(
                    "Kategori_Aktual"
                )

            st.dataframe(
                cm,
                use_container_width=True
            )

            # MENGHITUNG HASIL CONFUSION MATRIX

            if cm.shape[0] == cm.shape[1]:

                total_benar = sum(
                    cm.iloc[i, i]
                    for i in range(len(cm))
                )

                total_data = cm.values.sum()

                akurasi_cm = (
                    total_benar / total_data
                    if total_data > 0
                    else 0
                )

                st.divider()

                deret_angka([
                    ("Total Data Uji", total_data),
                    ("Prediksi Benar", total_benar),
                    (
                        "Akurasi Confusion Matrix",
                        format_persen(akurasi_cm)
                    )
                ])

        else:

            st.error(
                "File Confusion_Matrix.xlsx tidak ditemukan."
            )

        st.divider()

        st.subheader("Cara Membaca Confusion Matrix")

        st.markdown("""
        - **Baris:** Kategori aktual.
        - **Kolom:** Kategori hasil prediksi.
        - **Nilai diagonal:** Jumlah prediksi benar.
        - **Nilai di luar diagonal:** Jumlah prediksi salah.
        """)


    # =================================================
    # 13. INTERPRETASI SHAP
    # =================================================

    elif menu == "Interpretasi SHAP":

        judul_halaman(
            "Interpretasi Model dengan SHAP",
            "Visualisasi interpretasi model XGBoost "
            "menggunakan metode SHAP."
        )

        # Lokasi folder SHAP
        folder_shap = FOLDER_HASIL / "SHAP"
        folder_grafik = folder_shap / "Grafik_SHAP"

        st.divider()

        # =====================================
        # A. SHAP GLOBAL
        # =====================================

        st.subheader("A. Interpretasi SHAP Global")

        file_global = folder_grafik / "SHAP_Global.png"

        if file_global.exists():

            st.image(
                str(file_global),
                caption="SHAP Global Feature Importance",
                use_container_width=True
            )

        else:
            st.warning("Gambar SHAP Global tidak ditemukan.")

        st.divider()

        # =====================================
        # B. SHAP PER KELAS
        # =====================================

        st.subheader("B. Interpretasi SHAP Berdasarkan Kategori")

        kategori_shap = {
            "Ekstraksi atau Bedah Mulut":
                "SHAP_Ekstraksi_atau_Bedah_Mulut.png",

            "Endodontik":
                "SHAP_Endodontik.png",

            "Ortodontik":
                "SHAP_Ortodontik.png",

            "Periodontal":
                "SHAP_Periodontal.png",

            "Preventif":
                "SHAP_Preventif.png",

            "Prostodontik":
                "SHAP_Prostodontik.png",

            "Restoratif":
                "SHAP_Restoratif.png"
        }

        pilihan_kategori = st.selectbox(
            "Pilih Kategori Perawatan",
            list(kategori_shap.keys())
        )

        file_kategori = (
            folder_grafik / kategori_shap[pilihan_kategori]
        )

        if file_kategori.exists():

            st.image(
                str(file_kategori),
                caption=f"Interpretasi SHAP - {pilihan_kategori}",
                use_container_width=True
            )

        else:
            st.warning(
                f"Gambar untuk kategori {pilihan_kategori} "
                "tidak ditemukan."
            )

        st.divider()

        # =====================================
        # C. DATA SHAP GLOBAL
        # =====================================

        st.subheader("C. Data SHAP Global")

        file_data_global = folder_shap / "SHAP_Global.csv"

        if file_data_global.exists():

            data_global = pd.read_csv(file_data_global)

            st.dataframe(
                data_global,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        # =====================================
        # D. DATA SHAP PER KELAS
        # =====================================

        st.subheader("D. Data SHAP Per Kategori")

        file_data_kelas = folder_shap / "SHAP_Per_Kelas.csv"

        if file_data_kelas.exists():

            data_kelas = pd.read_csv(file_data_kelas)

            st.dataframe(
                data_kelas,
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Seluruh visualisasi dan data diambil dari "
            "hasil interpretasi SHAP penelitian."
        )



    # =================================================
    # 14. HASIL KLASIFIKASI
    # =================================================

    elif menu == "Hasil Klasifikasi":

        judul_halaman(
            "Hasil Klasifikasi",
            "Hasil prediksi model XGBoost pada data pengujian."
        )

        if not FILE_HASIL_PREDIKSI.exists():

            st.error(
                "File Hasil_Prediksi_Data_Uji.csv "
                "tidak ditemukan."
            )

        else:

            hasil = baca_csv(FILE_HASIL_PREDIKSI)

            # INFORMASI HASIL PREDIKSI

            total_data = len(hasil)

            jumlah_benar = (
                hasil["Status_Prediksi"]
                .astype(str)
                .str.strip()
                .str.lower()
                .eq("benar")
                .sum()
            )

            jumlah_salah = total_data - jumlah_benar

            akurasi = (
                jumlah_benar / total_data
                if total_data > 0
                else 0
            )

            deret_angka([
                ("Total Data Uji", total_data),
                ("Prediksi Benar", jumlah_benar),
                ("Prediksi Salah", jumlah_salah),
                ("Akurasi Prediksi", format_persen(akurasi))
            ])

            st.divider()

            # FILTER STATUS PREDIKSI

            st.subheader(
                "Tabel Hasil Klasifikasi"
            )

            pilihan = st.selectbox(
                "Filter Status Prediksi",
                [
                    "Semua",
                    "Benar",
                    "Salah"
                ]
            )

            if pilihan != "Semua":

                hasil_tampil = hasil[
                    hasil["Status_Prediksi"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    == pilihan.lower()
                ]

            else:

                hasil_tampil = hasil.copy()

            # PENCARIAN DATA

            pencarian = st.text_input(
                "Cari ID Data atau Kategori",
                placeholder="Contoh: DATA-0001 atau Preventif"
            )

            if pencarian:

                kolom_cari = [
                    "ID_Data",
                    "Kategori_Aktual",
                    "Kategori_Prediksi"
                ]

                mask = pd.Series(
                    False,
                    index=hasil_tampil.index
                )

                for kolom in kolom_cari:

                    if kolom in hasil_tampil.columns:

                        mask = mask | (
                            hasil_tampil[kolom]
                            .astype(str)
                            .str.contains(
                                pencarian,
                                case=False,
                                na=False
                            )
                        )

                hasil_tampil = hasil_tampil[mask]

            st.dataframe(
                hasil_tampil,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"Menampilkan {len(hasil_tampil)} "
                f"dari {total_data} data pengujian."
            )

            st.divider()

            # DISTRIBUSI STATUS PREDIKSI

            st.subheader(
                "Distribusi Status Prediksi"
            )

            distribusi_status = (
                hasil["Status_Prediksi"]
                .value_counts()
            )

            grafik_batang(distribusi_status, "Jumlah Data", ",d")

            st.divider()

            # DOWNLOAD HASIL

            st.subheader(
                "Unduh Hasil Klasifikasi"
            )

            csv_hasil = hasil.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="Download Hasil Klasifikasi CSV",
                data=csv_hasil,
                file_name="Hasil_Klasifikasi_XGBoost.csv",
                mime="text/csv",
                use_container_width=True
            )


    # =================================================
    # 15. KLASIFIKASI DATA BARU
    # Dua cara: Input Manual dan Upload CSV
    # =================================================

    elif menu == "Klasifikasi Baru":

        judul_halaman(
            "Klasifikasi Data Baru",
            "Masukkan data atau unggah file CSV untuk mendapatkan "
            "prediksi kategori tindakan perawatan gigi "
            "menggunakan model XGBoost."
        )

        try:

            model, preprocessor, label_encoder, daftar_fitur = (
                muat_model()
            )

        except Exception as e:

            st.error(f"Gagal memuat model: {e}")
            st.stop()

        tab_manual, tab_csv = st.tabs(
            ["Input Manual", "Upload CSV"]
        )

        # -------------------------------------------------
        # TAB 1: INPUT MANUAL
        # -------------------------------------------------

        with tab_manual:

            st.write("")

            st.markdown(
                "<div class='note'>"
                "Model XGBoost berhasil dimuat. "
                "Silakan lengkapi seluruh fitur untuk "
                "melakukan klasifikasi."
                "</div>",
                unsafe_allow_html=True
            )

            st.write("")

            # FORM INPUT
            # Semua key memakai form_versi supaya form bisa dikosongkan

            versi = st.session_state.form_versi

            with st.form("form_klasifikasi"):

                st.subheader("Input Data Pemeriksaan")

                masukan = {}

                kolom_form = st.columns(2, gap="large")

                for nomor, fitur in enumerate(daftar_fitur):

                    with kolom_form[nomor % 2]:

                        if fitur not in df.columns:

                            masukan[fitur] = st.text_input(
                                fitur,
                                key=f"input_{fitur}_{versi}"
                            )

                        elif pd.api.types.is_numeric_dtype(df[fitur]):

                            adalah_bulat = pd.api.types.is_integer_dtype(
                                df[fitur]
                            )

                            masukan[fitur] = st.number_input(
                                fitur,
                                value=None,
                                step=1 if adalah_bulat else 0.01,
                                placeholder="Masukkan nilai",
                                key=f"input_{fitur}_{versi}"
                            )

                        else:

                            pilihan = sorted(
                                df[fitur]
                                .dropna()
                                .astype(str)
                                .unique()
                                .tolist()
                            )

                            masukan[fitur] = st.selectbox(
                                fitur,
                                pilihan,
                                index=None,
                                placeholder="Pilih kategori",
                                key=f"input_{fitur}_{versi}"
                            )

                tombol_prediksi = st.form_submit_button(
                    "Klasifikasikan Data",
                    use_container_width=True
                )

            # PROSES PREDIKSI
            # Hasil lama hanya diganti jika prediksi baru berhasil.

            if tombol_prediksi:

                kosong = [
                    fitur
                    for fitur, nilai in masukan.items()
                    if nilai is None or str(nilai).strip() == ""
                ]

                if kosong:

                    st.warning(
                        "Mohon lengkapi seluruh data sebelum klasifikasi."
                    )

                else:

                    try:

                        # Mengubah input menjadi DataFrame
                        data_baru = pd.DataFrame(
                            [masukan],
                            columns=list(daftar_fitur)
                        )

                        # Menjalankan prediksi beserta probabilitasnya
                        hasil_prediksi, probabilitas = (
                            prediksi_dengan_probabilitas(data_baru)
                        )

                        # Simpan di session_state (BELUM ke CSV).
                        # CSV baru diisi saat tombol
                        # "Simpan Hasil Pemeriksaan" ditekan.
                        st.session_state.prediksi = (
                            data_baru,
                            hasil_prediksi
                        )
                        st.session_state.probabilitas = probabilitas
                        st.session_state.waktu_prediksi = (
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        )
                        st.session_state.id_prediksi = (
                            st.session_state.get("id_prediksi", 0) + 1
                        )
                        st.session_state.sudah_disimpan = False
                        st.session_state.pop("info_tersimpan", None)

                    except Exception as e:

                        st.error(
                            f"Terjadi kesalahan saat klasifikasi: {e}"
                        )

            # Hasil + pie chart: hanya muncul setelah klasifikasi
            # berhasil. Hasil tetap ada di st.session_state saat
            # pindah menu lalu kembali.
            tampilkan_hasil_prediksi()

            # Riwayat klasifikasi data baru (input manual)
            tampilkan_riwayat_klasifikasi()

        # -------------------------------------------------
        # TAB 2: UPLOAD CSV
        # -------------------------------------------------

        with tab_csv:

            st.write("")

            tampilkan_upload_csv()


# =====================================================
# 17. AKHIR APLIKASI
# =====================================================