"""
Preprocessing penelitian untuk fitur Upload CSV pada app.py.

Isi file ini disalin dari notebook penelitian (Emilya_Penelitian1):
- Sel "4. DATA CLEANING"           -> pembersihan nilai kosong dan diagnosis
- Sel "6. EKSTRAKSI FITUR KODE GIGI" -> fungsi ekstrak_fitur_gigi

CATATAN: pada notebook, kolom Diagnosis_Standar sudah ada pada file
Excel sumber (distandardisasi sebelum notebook dijalankan). Notebook
tidak memuat kamus atau aturan yang mengubah diagnosis mentah menjadi
Diagnosis_Standar, jadi tidak ada aturan semacam itu yang ditulis di
sini. Fungsi standardisasi_diagnosis() hanya mengulang pembersihan
yang dilakukan notebook. Isi kolom Diagnosis pada CSV harus sudah
berupa nama diagnosis standar seperti pada Dataset_Analisis.csv.
"""

import re

import numpy as np
import pandas as pd

# Nilai kosong yang dianggap hilang (sama dengan notebook)
NILAI_KOSONG = ["", "-", "–", "—", "nan", "none", "null"]


def standardisasi_diagnosis(diagnosis_mentah) -> str:
    """Pembersihan diagnosis persis seperti notebook: hapus spasi di
    tepi, nilai kosong atau tanda '-' menjadi 'Tidak diketahui'."""

    if diagnosis_mentah is None or pd.isna(diagnosis_mentah):
        return "Tidak diketahui"

    teks = str(diagnosis_mentah).strip()

    if teks in NILAI_KOSONG or re.fullmatch(r"\s*[-–—]\s*", teks):
        return "Tidak diketahui"

    return teks


def bersihkan_usia(usia):
    """Usia: angka; di luar 0-120 dianggap tidak valid (NaN),
    sama dengan notebook."""

    nilai = pd.to_numeric(usia, errors="coerce")

    if pd.isna(nilai) or nilai < 0 or nilai > 120:
        return np.nan

    return nilai


def ekstrak_fitur_gigi(kode) -> dict:
    """Disalin dari notebook (sel 6). Mengembalikan dict berisi
    Rahang, Sisi, Jenis_Gigi, Status_Gigi, Status_Kode_Gigi."""

    # Kode kosong (nilai kosong notebook dibersihkan menjadi NaN)
    if pd.isna(kode) or str(kode).strip() == "" or \
            str(kode).strip().lower() in NILAI_KOSONG or \
            re.fullmatch(r"\s*[-–—]\s*", str(kode)):
        return {
            "Rahang": "Tidak tercatat",
            "Sisi": "Tidak tercatat",
            "Jenis_Gigi": "Tidak tercatat",
            "Status_Gigi": "Tidak tercatat",
            "Status_Kode_Gigi": "Tidak tercatat"
        }

    teks = str(kode).lower().strip()

    rahang = set()
    sisi = set()
    jenis = set()
    status = set()

    # Rahang dari teks
    if re.search(r"\b(atas|rahang atas)\b", teks):
        rahang.add("Atas")

    if re.search(r"\b(bawah|rahang bawah)\b", teks):
        rahang.add("Bawah")

    # Sisi dari teks
    if re.search(r"\bkanan\b", teks):
        sisi.add("Kanan")

    if re.search(r"\bkiri\b", teks):
        sisi.add("Kiri")

    # Status gigi jika tertulis eksplisit
    if re.search(r"\b(permanen|tetap)\b", teks):
        status.add("Permanen")

    if re.search(r"\b(susu|sulung)\b", teks):
        status.add("Sulung")

    # Pola kode FDI (16 atau 1.6)
    pola_fdi = re.findall(
        r"(?<!\d)([1-8])\s*\.?\s*([1-8])(?!\d)",
        teks
    )

    kode_valid = set()
    kode_tidak_valid = []

    for kuadran_teks, posisi_teks in pola_fdi:

        kuadran = int(kuadran_teks)
        posisi = int(posisi_teks)

        if kuadran in [1, 2, 3, 4]:
            valid = 1 <= posisi <= 8
        else:
            valid = 1 <= posisi <= 5

        if not valid:
            kode_tidak_valid.append(f"{kuadran}{posisi}")
            continue

        kode_valid.add((kuadran, posisi))

    # Kode FDI menjadi fitur
    for kuadran, posisi in kode_valid:

        if kuadran in [1, 2, 5, 6]:
            rahang.add("Atas")
        else:
            rahang.add("Bawah")

        if kuadran in [1, 4, 5, 8]:
            sisi.add("Kanan")
        else:
            sisi.add("Kiri")

        if kuadran in [1, 2, 3, 4]:
            status.add("Permanen")
        else:
            status.add("Sulung")

        if posisi in [1, 2]:
            jenis.add("Insisivus")
        elif posisi == 3:
            jenis.add("Kaninus")
        elif posisi in [4, 5] and kuadran in [1, 2, 3, 4]:
            jenis.add("Premolar")
        else:
            jenis.add("Molar")

    def gabung(nilai):
        if not nilai:
            return "Tidak diketahui"
        return " dan ".join(sorted(nilai))

    ada_informasi_teks = bool(rahang or sisi or status)

    if kode_valid and not kode_tidak_valid:
        status_kode = "Teridentifikasi"
    elif kode_valid and kode_tidak_valid:
        status_kode = "Sebagian teridentifikasi"
    elif ada_informasi_teks:
        status_kode = "Sebagian teridentifikasi"
    else:
        status_kode = "Tidak teridentifikasi"

    return {
        "Rahang": gabung(rahang),
        "Sisi": gabung(sisi),
        "Jenis_Gigi": gabung(jenis),
        "Status_Gigi": gabung(status),
        "Status_Kode_Gigi": status_kode
    }