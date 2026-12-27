# ==============================================================================
# ANTARMUKA WEB STREAMLIT & VISUALISASI MATPLOTLIB
# Proyek 5: Simulator Transformasi Geometri 2D Berbasis Aljabar Matriks
# ==============================================================================

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Mengimpor algoritma inti manual yang telah dibuat dari nol di algoritma_inti.py
from algoritma_inti import (
    EPSILON,
    kali_matriks_manual,
    determinan_2x2_manual,
    eliminasi_gauss_2x2,
)

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Simulator Transformasi Geometri 2D",
    page_icon="📐",
    layout="wide",
)

# ==============================================================================
# GAYA KUSTOM CSS (HEADER BANNER GRADASI, KARTU METRIK & POSISI JUDUL SIDEBAR)
# Catatan: Toolbar standar Streamlit di pojok kanan atas dibiarkan tetap aktif
# ==============================================================================
st.markdown(
    """
    <style>
        /* Header banner gradasi biru modern */
        .hero-banner {
            background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
            color: #FFFFFF;
            padding: 1.5rem 2rem;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(30, 58, 138, 0.22);
            margin-bottom: 1.25rem;
        }
        .hero-banner h1 {
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            font-size: 1.95rem;
            font-weight: 700;
            line-height: 1.25;
        }
        .hero-subtitle {
            color: rgba(255, 255, 255, 0.90);
            margin: 0 0 0.85rem 0;
            font-size: 0.96rem;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-badge {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.30);
            color: #FFFFFF;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 500;
        }

        /* Gaya kotak kartu untuk 4 metrik di atas grafik */
        [data-testid="stMetric"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(59, 130, 246, 0.25);
            border-top: 4px solid #3B82F6;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(30, 58, 138, 0.14);
        }
        [data-testid="stMetricLabel"] {
            font-weight: 600;
            opacity: 0.85;
        }
        [data-testid="stMetricValue"] {
            font-weight: 700;
        }

        /* Menyejajarkan judul 'Panel Kontrol' di sebelah kiri tombol tutup sidebar (<<) */
        [data-testid="stSidebarHeader"] {
            padding: 1rem 1rem 0 1.5rem !important;
            height: 3.25rem !important;
            margin-bottom: 0 !important;
            position: relative;
            z-index: 10;
            pointer-events: none;
        }
        [data-testid="stSidebarHeader"] button {
            pointer-events: auto;
        }
        [data-testid="stSidebarUserContent"] {
            padding-top: 0 !important;
            margin-top: -2.30rem !important;
        }
        .sidebar-title {
            font-size: 1.50rem;
            font-weight: 700;
            line-height: 2rem;
            color: var(--text-color);
            margin: 0 2.5rem 0.25rem 0 !important;
            padding: 0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# FUNGSI BANTUAN OPERASI MATRIKS MANUAL & GEOMETRI
# ==============================================================================
def bersihkan_nol(nilai):
    """Mengubah nilai sangat kecil (-0.0 atau ~1e-16) menjadi 0.0 agar rapi."""
    return 0.0 if abs(nilai) < EPSILON else float(nilai)


def transpose_manual(matriks):
    """Menghitung transpose matriks secara manual (menukar baris dan kolom)."""
    baris = len(matriks)
    kolom = len(matriks[0])
    return [[matriks[i][j] for i in range(baris)] for j in range(kolom)]


def kali_skalar_manual(skalar, matriks):
    """Mengalikan setiap elemen matriks dengan skalar secara manual."""
    return [[skalar * elemen for elemen in baris] for baris in matriks]


def tambah_matriks_manual(matriks_A, matriks_B):
    """Menjumlahkan dua matriks berukuran sama secara manual."""
    baris = len(matriks_A)
    kolom = len(matriks_A[0])
    return [
        [matriks_A[i][j] + matriks_B[i][j] for j in range(kolom)]
        for i in range(baris)
    ]


def hitung_luas_poligon(matriks_P):
    """
    Menghitung luas bangun datar tertutup (N >= 3) menggunakan rumus Shoelace.
    Mengembalikan None jika jumlah titik kurang dari 3.
    """
    n = len(matriks_P[0])
    if n < 3:
        return None
    jumlah = 0.0
    for j in range(n):
        j_next = (j + 1) % n
        x1, y1 = matriks_P[0][j], matriks_P[1][j]
        x2, y2 = matriks_P[0][j_next], matriks_P[1][j_next]
        jumlah += (x1 * y2) - (x2 * y1)
    return abs(jumlah) / 2.0


def obe_rank_2x2_manual(matriks_T):
    """
    Melakukan Operasi Baris Elementer (OBE) manual pada matriks 2x2 hingga
    bentuk eselon baris tereduksi (RREF) untuk menentukan rank matriks.
    """
    M = [
        [float(matriks_T[0][0]), float(matriks_T[0][1])],
        [float(matriks_T[1][0]), float(matriks_T[1][1])],
    ]
    langkah = [
        f"Matriks awal T: [[{M[0][0]:.2f}, {M[0][1]:.2f}], [{M[1][0]:.2f}, {M[1][1]:.2f}]]"
    ]

    baris_pivot = 0
    for kol in range(2):
        # Cari baris dengan nilai mutlak terbesar di kolom saat ini (partial pivoting)
        idx_max = baris_pivot
        for r in range(baris_pivot + 1, 2):
            if abs(M[r][kol]) > abs(M[idx_max][kol]):
                idx_max = r

        # Jika seluruh kandidat pivot pada kolom ini nol, lanjut ke kolom berikutnya
        if abs(M[idx_max][kol]) < EPSILON:
            continue

        # 1. Pertukaran baris jika perlu
        if idx_max != baris_pivot:
            M[baris_pivot], M[idx_max] = M[idx_max], M[baris_pivot]
            langkah.append(
                f"Tukar baris (R1 <-> R2): [[{M[0][0]:.2f}, {M[0][1]:.2f}], [{M[1][0]:.2f}, {M[1][1]:.2f}]]"
            )

        # 2. Perkalian skalar agar elemen pivot menjadi 1
        pivot = M[baris_pivot][kol]
        if abs(pivot - 1.0) > EPSILON:
            for j in range(2):
                M[baris_pivot][j] = bersihkan_nol(M[baris_pivot][j] / pivot)
            langkah.append(
                f"Skala baris (R{baris_pivot+1} <- R{baris_pivot+1} / {pivot:.2f}): "
                f"[[{M[0][0]:.2f}, {M[0][1]:.2f}], [{M[1][0]:.2f}, {M[1][1]:.2f}]]"
            )

        # 3. Penjumlahan kelipatan baris untuk mengenolkan elemen lain di kolom pivot
        for r in range(2):
            if r != baris_pivot and abs(M[r][kol]) > EPSILON:
                faktor = M[r][kol]
                for j in range(2):
                    M[r][j] = bersihkan_nol(M[r][j] - faktor * M[baris_pivot][j])
                langkah.append(
                    f"Eliminasi (R{r+1} <- R{r+1} - ({faktor:.2f})*R{baris_pivot+1}): "
                    f"[[{M[0][0]:.2f}, {M[0][1]:.2f}], [{M[1][0]:.2f}, {M[1][1]:.2f}]]"
                )

        baris_pivot += 1
        if baris_pivot == 2:
            break

    # Rank adalah jumlah baris tak nol pada bentuk eselon baris tereduksi
    rank = sum(
        1 for r in range(2) if abs(M[r][0]) > EPSILON or abs(M[r][1]) > EPSILON
    )
    return {"rref": M, "rank": rank, "langkah": langkah}


def parse_koordinat_manual(teks):
    """Mengubah input teks baris 'x, y' menjadi matriks koordinat 2xN."""
    xs, ys = [], []
    for no_baris, baris in enumerate(teks.strip().splitlines(), start=1):
        baris = baris.strip()
        if not baris:
            continue
        bagian = baris.split(",")
        if len(bagian) != 2:
            raise ValueError(f"Format baris ke-{no_baris} salah. Gunakan format 'x, y'.")
        xs.append(float(bagian[0].strip()))
        ys.append(float(bagian[1].strip()))
    if len(xs) == 0:
        raise ValueError("Minimal masukkan 1 titik koordinat (x, y).")
    return [xs, ys]


def matriks_ke_latex(matriks, nama="M"):
    """Mengubah list 2D menjadi format string LaTeX bmatrix."""
    baris_latex = [
        " & ".join(f"{bersihkan_nol(el):.2f}" for el in baris)
        for baris in matriks
    ]
    isi = r" \\ ".join(baris_latex)
    return rf"{nama} = \begin{{bmatrix}} {isi} \end{{bmatrix}}"


# ==============================================================================
# DATA BAWAAN & STATE MANAGEMENT (TOMBOL RESET)
# ==============================================================================
BANGUN_BAWAAN = {
    "Segitiga Sama Kaki (Default Uji)": {
        "P": [[1.0, 5.0, 3.0], [1.0, 1.0, 3.0]],
        "label": ["A", "B", "C"],
    },
    "Persegi": {
        "P": [[1.0, 4.0, 4.0, 1.0], [1.0, 1.0, 4.0, 4.0]],
        "label": ["A", "B", "C", "D"],
    },
    "Huruf 'F' (Asimetris)": {
        "P": [
            [1.0, 2.0, 2.0, 3.5, 3.5, 2.0, 2.0, 4.0, 4.0, 1.0],
            [1.0, 1.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0],
        ],
        "label": [f"P{i+1}" for i in range(10)],
    },
}

DEFAULTS = {
    "pilih_bangun": "Segitiga Sama Kaki (Default Uji)",
    "input_manual_teks": "1, 1\n5, 1\n3, 3",
    "pilih_transformasi": "Scaling (Penskalaan)",
    "sx": 2.0,
    "sy": 2.0,
    "sudut": 45,
    "jenis_refleksi": "Sumbu-X",
    "kx": 1.0,
    "ky": 0.0,
    "a_val": 1.0,
    "b_val": 2.0,
    "c_val": 2.0,
    "d_val": 4.0,
    "tampil_basis": True,
    "tampil_label": True,
    "mode_grafik": "Berdampingan (Side-by-Side)",
}

for kunci, nilai in DEFAULTS.items():
    if kunci not in st.session_state:
        st.session_state[kunci] = nilai


def reset_semua():
    """Mengembalikan seluruh parameter input ke konfigurasi awal."""
    for kunci, nilai in DEFAULTS.items():
        st.session_state[kunci] = nilai


# ==============================================================================
# FUNGSI VISUALISASI MATPLOTLIB
# ==============================================================================
def hitung_batas_sumbu(P_awal, P_hasil, T):
    """Menghitung batas sumbu X dan Y bersama agar perbandingan skala proporsional."""
    Te1 = [T[0][0], T[1][0]]
    Te2 = [T[0][1], T[1][1]]
    semua_x = P_awal[0] + P_hasil[0] + [0.0, 1.0, Te1[0], Te2[0]]
    semua_y = P_awal[1] + P_hasil[1] + [0.0, 1.0, Te1[1], Te2[1]]

    min_x, max_x = min(semua_x), max(semua_x)
    min_y, max_y = min(semua_y), max(semua_y)
    rentang = max(max_x - min_x, max_y - min_y, 6.0)
    margin = rentang * 0.2
    tengah_x = (min_x + max_x) / 2.0
    tengah_y = (min_y + max_y) / 2.0
    setengah = (rentang / 2.0) + margin

    return (tengah_x - setengah, tengah_x + setengah), (tengah_y - setengah, tengah_y + setengah)


def gambar_perbandingan_2d(P_awal, P_hasil, T, label_titik, tampil_basis, tampil_label):
    """Mode Berdampingan (Side-by-Side): dua bidang Kartesius sebelum vs sesudah."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    Te1 = [T[0][0], T[1][0]]
    Te2 = [T[0][1], T[1][1]]
    xlim, ylim = hitung_batas_sumbu(P_awal, P_hasil, T)

    def plot_objek(ax, P, warna_garis, warna_isi, judul, v1, v2, label_v1, label_v2, suffix):
        ax.axhline(0, color="#64748B", linewidth=1.0, zorder=1)
        ax.axvline(0, color="#64748B", linewidth=1.0, zorder=1)
        ax.grid(True, linestyle="--", alpha=0.35, zorder=0)

        xs, ys = P[0], P[1]
        n = len(xs)

        if n >= 3:
            ax.fill(xs + [xs[0]], ys + [ys[0]], color=warna_isi, alpha=0.24, zorder=2)
            ax.plot(xs + [xs[0]], ys + [ys[0]], color=warna_garis, linewidth=2.3, marker="o", zorder=3)
        elif n == 2:
            ax.plot(xs, ys, color=warna_garis, linewidth=2.5, marker="o", zorder=3)
        else:
            ax.scatter(xs, ys, color=warna_garis, s=75, zorder=3)

        if tampil_label and n <= 6:
            for idx in range(n):
                nama = f"{label_titik[idx]}{suffix}"
                ax.annotate(
                    f"{nama}({bersihkan_nol(xs[idx]):.1f}, {bersihkan_nol(ys[idx]):.1f})",
                    (xs[idx], ys[idx]),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=8.5,
                    fontweight="bold",
                    color=warna_garis,
                    zorder=5,
                )

        if tampil_basis:
            ax.quiver(
                0, 0, v1[0], v1[1],
                angles="xy", scale_units="xy", scale=1,
                color="#DC2626", width=0.012, zorder=4, label=label_v1,
            )
            ax.quiver(
                0, 0, v2[0], v2[1],
                angles="xy", scale_units="xy", scale=1,
                color="#16A34A", width=0.012, zorder=4, label=label_v2,
            )
            ax.legend(loc="upper left", fontsize=8.5, framealpha=0.88)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(judul, fontsize=11, fontweight="bold", color="#1E293B")
        ax.set_xlabel("Sumbu X")
        ax.set_ylabel("Sumbu Y")

    plot_objek(
        ax1, P_awal, "#2563EB", "#3B82F6",
        "Sebelum Transformasi (Objek Awal P)",
        [1, 0], [0, 1], "e1 = (1, 0)", "e2 = (0, 1)", "",
    )
    plot_objek(
        ax2, P_hasil, "#EA580C", "#F97316",
        "Sesudah Transformasi (Hasil P' = T · P)",
        Te1, Te2,
        f"T·e1 = ({bersihkan_nol(Te1[0]):.2f}, {bersihkan_nol(Te1[1]):.2f})",
        f"T·e2 = ({bersihkan_nol(Te2[0]):.2f}, {bersihkan_nol(Te2[1]):.2f})",
        "'",
    )

    plt.tight_layout()
    return fig


def gambar_overlay_2d(P_awal, P_hasil, T, label_titik, tampil_basis, tampil_label):
    """Mode Tumpang Tindih (Overlay): objek awal dan hasil dalam satu bidang Kartesius."""
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    Te1 = [T[0][0], T[1][0]]
    Te2 = [T[0][1], T[1][1]]
    xlim, ylim = hitung_batas_sumbu(P_awal, P_hasil, T)

    ax.axhline(0, color="#64748B", linewidth=1.1, zorder=1)
    ax.axvline(0, color="#64748B", linewidth=1.1, zorder=1)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)

    xs_a, ys_a = P_awal[0], P_awal[1]
    xs_h, ys_h = P_hasil[0], P_hasil[1]
    n = len(xs_a)

    # Garis putus-putus lintasan perpindahan setiap titik sudut (P -> P')
    for idx in range(n):
        ax.plot(
            [xs_a[idx], xs_h[idx]],
            [ys_a[idx], ys_h[idx]],
            linestyle=":", color="#94A3B8", linewidth=1.3, zorder=2,
            label="Lintasan titik (P → P')" if idx == 0 else None,
        )

    # Plot objek awal P (garis putus-putus biru)
    if n >= 3:
        ax.fill(xs_a + [xs_a[0]], ys_a + [ys_a[0]], color="#3B82F6", alpha=0.16, zorder=2)
        ax.plot(
            xs_a + [xs_a[0]], ys_a + [ys_a[0]],
            color="#2563EB", linewidth=2.2, linestyle="--", marker="o",
            zorder=3, label="Objek Awal (P)",
        )
    elif n == 2:
        ax.plot(
            xs_a, ys_a, color="#2563EB", linewidth=2.3, linestyle="--",
            marker="o", zorder=3, label="Objek Awal (P)",
        )
    else:
        ax.scatter(xs_a, ys_a, color="#2563EB", s=75, zorder=3, label="Objek Awal (P)")

    # Plot objek hasil P' (garis solid oranye)
    if n >= 3:
        ax.fill(xs_h + [xs_h[0]], ys_h + [ys_h[0]], color="#F97316", alpha=0.26, zorder=3)
        ax.plot(
            xs_h + [xs_h[0]], ys_h + [ys_h[0]],
            color="#EA580C", linewidth=2.5, marker="s",
            zorder=4, label="Objek Hasil (P' = T·P)",
        )
    elif n == 2:
        ax.plot(
            xs_h, ys_h, color="#EA580C", linewidth=2.6,
            marker="s", zorder=4, label="Objek Hasil (P' = T·P)",
        )
    else:
        ax.scatter(xs_h, ys_h, color="#EA580C", marker="s", s=80, zorder=4, label="Objek Hasil (P' = T·P)")

    # Label koordinat titik awal dan hasil
    if tampil_label and n <= 6:
        for idx in range(n):
            ax.annotate(
                f"{label_titik[idx]}({bersihkan_nol(xs_a[idx]):.1f}, {bersihkan_nol(ys_a[idx]):.1f})",
                (xs_a[idx], ys_a[idx]),
                textcoords="offset points",
                xytext=(-6, -14),
                fontsize=8.2,
                fontweight="bold",
                color="#1D4ED8",
                zorder=6,
            )
            ax.annotate(
                f"{label_titik[idx]}'({bersihkan_nol(xs_h[idx]):.1f}, {bersihkan_nol(ys_h[idx]):.1f})",
                (xs_h[idx], ys_h[idx]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.2,
                fontweight="bold",
                color="#C2410C",
                zorder=6,
            )

    # Panah basis standar (transparan) dan hasil transformasinya (solid)
    if tampil_basis:
        ax.quiver(
            0, 0, 1, 0, angles="xy", scale_units="xy", scale=1,
            color="#FCA5A5", width=0.009, zorder=4, label="e1 = (1, 0)",
        )
        ax.quiver(
            0, 0, 0, 1, angles="xy", scale_units="xy", scale=1,
            color="#86EFAC", width=0.009, zorder=4, label="e2 = (0, 1)",
        )
        ax.quiver(
            0, 0, Te1[0], Te1[1], angles="xy", scale_units="xy", scale=1,
            color="#DC2626", width=0.013, zorder=5,
            label=f"T·e1 = ({bersihkan_nol(Te1[0]):.2f}, {bersihkan_nol(Te1[1]):.2f})",
        )
        ax.quiver(
            0, 0, Te2[0], Te2[1], angles="xy", scale_units="xy", scale=1,
            color="#16A34A", width=0.013, zorder=5,
            label=f"T·e2 = ({bersihkan_nol(Te2[0]):.2f}, {bersihkan_nol(Te2[1]):.2f})",
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Perbandingan Tumpang Tindih (Overlay): Awal P vs Hasil P'", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax.set_xlabel("Sumbu X")
    ax.set_ylabel("Sumbu Y")
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.90)
    plt.tight_layout()
    return fig


def gambar_vektor_eigen(T, daftar_pasangan):
    """Memvisualisasikan vektor eigen v dan hasil transformasinya T*v pada bidang 2D."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.axhline(0, color="#64748B", linewidth=1.0)
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.grid(True, linestyle="--", alpha=0.35)

    warna_v = ["#2563EB", "#9333EA"]
    warna_Tv = ["#DC2626", "#EA580C"]
    max_coord = 2.0

    for idx, (lam, vec, Tv) in enumerate(daftar_pasangan):
        vx, vy = vec[0], vec[1]
        tvx, tvy = Tv[0], Tv[1]
        max_coord = max(max_coord, abs(vx), abs(vy), abs(tvx), abs(tvy))

        # Garis arah invarian (span vektor eigen)
        skala_garis = max(abs(lam), 1.5) * 1.6
        ax.plot(
            [-vx * skala_garis, vx * skala_garis],
            [-vy * skala_garis, vy * skala_garis],
            linestyle=":", color="#94A3B8", linewidth=1.2,
        )

        # Vektor T*v digambar lebih dulu agar v tetap terlihat jelas di atasnya
        ax.quiver(
            0, 0, tvx, tvy,
            angles="xy", scale_units="xy", scale=1,
            color=warna_Tv[idx % 2], width=0.016, alpha=0.75,
            label=f"T·v{idx+1} = λ{idx+1}·v{idx+1} (λ={lam:.2f})",
        )
        ax.quiver(
            0, 0, vx, vy,
            angles="xy", scale_units="xy", scale=1,
            color=warna_v[idx % 2], width=0.010,
            label=f"v{idx+1} = ({vx:.2f}, {vy:.2f})",
        )

    batas = max_coord * 1.35
    ax.set_xlim(-batas, batas)
    ax.set_ylim(-batas, batas)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Visualisasi Arah Invarian Vektor Eigen (v vs T·v)", fontweight="bold")
    ax.set_xlabel("Sumbu X")
    ax.set_ylabel("Sumbu Y")
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    return fig


# ==============================================================================
# SIDEBAR: KONTROL BANGUN DATAR & MATRIKS TRANSFORMASI 2x2
# ==============================================================================
st.sidebar.markdown(
    '<div class="sidebar-title">⚙️ Panel Kontrol</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("Proyek 5: Simulator Transformasi Geometri 2D")

# 1. Pemilihan Bangun Datar
st.sidebar.subheader("1. Pilih Objek Geometri (2×N)")
pilih_bangun = st.sidebar.selectbox(
    "Bangun Datar:",
    options=[
        "Segitiga Sama Kaki (Default Uji)",
        "Persegi",
        "Huruf 'F' (Asimetris)",
        "Input Koordinat Manual",
    ],
    key="pilih_bangun",
)

error_input = None
if pilih_bangun == "Input Koordinat Manual":
    teks_manual = st.sidebar.text_area(
        "Masukkan koordinat x, y (satu titik per baris):",
        height=110,
        key="input_manual_teks",
        help="Contoh:\n1, 1\n5, 1\n3, 3",
    )
    try:
        P_awal = parse_koordinat_manual(teks_manual)
        label_titik = [f"P{i+1}" for i in range(len(P_awal[0]))]
    except ValueError as err:
        error_input = str(err)
        P_awal = BANGUN_BAWAAN["Segitiga Sama Kaki (Default Uji)"]["P"]
        label_titik = BANGUN_BAWAAN["Segitiga Sama Kaki (Default Uji)"]["label"]
else:
    P_awal = BANGUN_BAWAAN[pilih_bangun]["P"]
    label_titik = BANGUN_BAWAAN[pilih_bangun]["label"]

# 2. Pemilihan Matriks Transformasi 2x2
st.sidebar.subheader("2. Pilih Matriks Transformasi (2×2)")
pilih_transformasi = st.sidebar.selectbox(
    "Jenis Transformasi:",
    options=[
        "Scaling (Penskalaan)",
        "Rotasi",
        "Refleksi (Pencerminan)",
        "Shear (Geseran)",
        "Kasus Batas Singular [[1, 2], [2, 4]]",
        "Input Matriks 2x2 Kustom",
    ],
    key="pilih_transformasi",
)

if pilih_transformasi == "Scaling (Penskalaan)":
    col_s1, col_s2 = st.sidebar.columns(2)
    sx = col_s1.number_input("Skala X (sx)", step=0.5, key="sx")
    sy = col_s2.number_input("Skala Y (sy)", step=0.5, key="sy")
    T = [[sx, 0.0], [0.0, sy]]
    nama_trans = f"Scaling (sx={sx}, sy={sy})"

elif pilih_transformasi == "Rotasi":
    sudut = st.sidebar.slider("Sudut Rotasi θ (derajat)", -360, 360, step=15, key="sudut")
    rad = math.radians(sudut)
    c, s = bersihkan_nol(math.cos(rad)), bersihkan_nol(math.sin(rad))
    T = [[c, -s], [s, c]]
    nama_trans = f"Rotasi {sudut}°"

elif pilih_transformasi == "Refleksi (Pencerminan)":
    jenis_ref = st.sidebar.selectbox(
        "Cermin terhadap:",
        options=["Sumbu-X", "Sumbu-Y", "Garis y = x", "Garis y = -x", "Titik Asal (0, 0)"],
        key="jenis_refleksi",
    )
    peta_ref = {
        "Sumbu-X": [[1.0, 0.0], [0.0, -1.0]],
        "Sumbu-Y": [[-1.0, 0.0], [0.0, 1.0]],
        "Garis y = x": [[0.0, 1.0], [1.0, 0.0]],
        "Garis y = -x": [[0.0, -1.0], [-1.0, 0.0]],
        "Titik Asal (0, 0)": [[-1.0, 0.0], [0.0, -1.0]],
    }
    T = peta_ref[jenis_ref]
    nama_trans = f"Refleksi ({jenis_ref})"

elif pilih_transformasi == "Shear (Geseran)":
    col_k1, col_k2 = st.sidebar.columns(2)
    kx = col_k1.number_input("Shear-X (kx)", step=0.5, key="kx")
    ky = col_k2.number_input("Shear-Y (ky)", step=0.5, key="ky")
    T = [[1.0, kx], [ky, 1.0]]
    nama_trans = f"Shear (kx={kx}, ky={ky})"

elif pilih_transformasi == "Kasus Batas Singular [[1, 2], [2, 4]]":
    T = [[1.0, 2.0], [2.0, 4.0]]
    nama_trans = "Kasus Batas Singular [[1, 2], [2, 4]]"
    st.sidebar.info("Preset uji kasus batas: det(T) = 0 sehingga bangun 2D kolaps ke garis y = 2x.")

else:
    st.sidebar.caption("Masukkan 4 elemen matriks T = [[a, b], [c, d]]:")
    c1, c2 = st.sidebar.columns(2)
    a_val = c1.number_input("a (baris 1, kol 1)", step=0.5, key="a_val")
    b_val = c2.number_input("b (baris 1, kol 2)", step=0.5, key="b_val")
    c3, c4 = st.sidebar.columns(2)
    c_val = c3.number_input("c (baris 2, kol 1)", step=0.5, key="c_val")
    d_val = c4.number_input("d (baris 2, kol 2)", step=0.5, key="d_val")
    T = [[a_val, b_val], [c_val, d_val]]
    nama_trans = "Matriks 2×2 Kustom"

# 3. Opsi Visualisasi & Tombol Reset
st.sidebar.subheader("3. Opsi Tampilan")
tampil_basis = st.sidebar.checkbox("Tampilkan vektor basis e1, e2", key="tampil_basis")
tampil_label = st.sidebar.checkbox("Tampilkan label titik (N ≤ 6)", key="tampil_label")
st.sidebar.button("🔄 Reset ke Default", on_click=reset_semua, width="stretch")


# ==============================================================================
# PROSES KOMPUTASI UTAMA (MENGGUNAKAN ALGORITMA MANUAL DARI algoritma_inti.py)
# ==============================================================================
P_hasil = kali_matriks_manual(T, P_awal)
det_T = bersihkan_nol(determinan_2x2_manual(T))
luas_awal = hitung_luas_poligon(P_awal)
luas_akhir = hitung_luas_poligon(P_hasil)


# ==============================================================================
# TAMPILAN UTAMA: HEADER BANNER, 4 KARTU METRIK & GRAFIK 2D INTERAKTIF
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>📐 Simulator Transformasi Geometri 2D</h1>
        <p class="hero-subtitle">
            Mata Kuliah Aljabar Matriks &mdash; Program Studi Teknologi Informasi, Politeknik Caltex Riau
        </p>
        <div class="hero-badges">
            <span class="hero-badge">🔷 Objek Aktif: {pilih_bangun} (2×{len(P_awal[0])})</span>
            <span class="hero-badge">⚡ Transformasi: {nama_trans}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if error_input:
    st.error(f"Kesalahan input koordinat manual: {error_input} Menampilkan segitiga default sementara.")

# Ringkasan 4 Kartu Metrik
m1, m2, m3, m4 = st.columns(4)
m1.metric("Determinan det(T)", f"{det_T:.2f}")
m2.metric("Faktor Skala Luas |det(T)|", f"{abs(det_T):.2f}x")
m3.metric("Status Matriks", "Singular" if abs(det_T) < EPSILON else "Non-Singular")
if det_T > EPSILON:
    status_orientasi = "Tetap"
elif det_T < -EPSILON:
    status_orientasi = "Terbalik"
else:
    status_orientasi = "Kolaps"
m4.metric("Orientasi Geometri", status_orientasi)

st.write("")

# Pemilih Mode Tampilan Grafik (Berdampingan vs Tumpang Tindih / Overlay)
mode_grafik = st.radio(
    "Mode Tampilan Grafik:",
    options=["Berdampingan (Side-by-Side)", "Tumpang Tindih (Overlay)"],
    horizontal=True,
    key="mode_grafik",
)

if mode_grafik == "Berdampingan (Side-by-Side)":
    fig_utama = gambar_perbandingan_2d(P_awal, P_hasil, T, label_titik, tampil_basis, tampil_label)
    st.pyplot(fig_utama)
    plt.close(fig_utama)
else:
    fig_overlay = gambar_overlay_2d(P_awal, P_hasil, T, label_titik, tampil_basis, tampil_label)
    _, col_tengah, _ = st.columns([0.15, 0.70, 0.15])
    with col_tengah:
        st.pyplot(fig_overlay)
    plt.close(fig_overlay)

st.divider()


# ==============================================================================
# PANEL ANALISIS 7 MATERI KULIAH (PEMISAHAN FITUR UTAMA VS MODUL EKSPLORASI)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Dasar Matriks & Determinan (Fitur Utama)",
    "2. OBE (Rank) & SPL Transformasi Balik",
    "3. Ruang Vektor & Basis (Eksplorasi)",
    "4. Nilai & Vektor Eigen (Eksplorasi)",
])

# ------------------------------------------------------------------------------
# TAB 1: DASAR MATRIKS & DETERMINAN
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Representasi Matriks & Transformasi Linier (Algoritma Manual)")
    st.caption(
        "Perhitungan P' = T · P dan det(T) = ad - bc dieksekusi oleh fungsi manual "
        "`kali_matriks_manual()` dan `determinan_2x2_manual()` pada file `algoritma_inti.py`."
    )

    c_lat1, c_lat2 = st.columns([1, 2])
    with c_lat1:
        st.latex(matriks_ke_latex(T, "T"))
    with c_lat2:
        st.latex(matriks_ke_latex(P_awal, "P"))
        st.latex(matriks_ke_latex(P_hasil, "P' = T \\cdot P"))

    # Tabel Koordinat Sebelum vs Sesudah
    df_koordinat = pd.DataFrame({
        "Titik": label_titik,
        "x Awal": [round(bersihkan_nol(v), 4) for v in P_awal[0]],
        "y Awal": [round(bersihkan_nol(v), 4) for v in P_awal[1]],
        "x' Hasil": [round(bersihkan_nol(v), 4) for v in P_hasil[0]],
        "y' Hasil": [round(bersihkan_nol(v), 4) for v in P_hasil[1]],
    })
    st.dataframe(df_koordinat, width="stretch", hide_index=True)

    # Analisis Determinan & Perubahan Luas
    st.subheader("Analisis Determinan & Makna Geometris")
    st.latex(
        rf"\det(T) = ({T[0][0]:.2f})({T[1][1]:.2f}) - ({T[0][1]:.2f})({T[1][0]:.2f}) = {det_T:.4f}"
    )

    if luas_awal is not None:
        st.write(
            f"- **Luas Bangun Awal:** `{luas_awal:.4f}` satuan luas  \n"
            f"- **Luas Bangun Hasil (dari koordinat P'):** `{luas_akhir:.4f}` satuan luas  \n"
            f"- **Verifikasi Rumus `|det(T)| × Luas Awal`:** `{abs(det_T) * luas_awal:.4f}` satuan luas"
        )
    else:
        st.info("Perhitungan luas poligon aktif apabila objek memiliki minimal 3 titik sudut.")

    if abs(det_T) < EPSILON:
        st.warning(
            "**Kasus Singular (det(T) = 0):** Matriks tidak memiliki invers. "
            "Bangun datar 2D mengalami kolaps menjadi garis 1D atau satu titik dengan luas = 0."
        )
    elif det_T < 0:
        st.info(
            f"**Orientasi Terbalik (det(T) < 0):** Objek mengalami pencerminan dengan "
            f"perubahan luas sebesar **{abs(det_T):.2f} kali lipat**."
        )
    else:
        st.success(
            f"**Non-Singular & Orientasi Tetap (det(T) > 0):** Objek mempertahankan orientasi "
            f"dengan perubahan luas sebesar **{abs(det_T):.2f} kali lipat**."
        )

    # Operasi Dasar Matriks Tambahan (Transpose, Skalar, Penjumlahan)
    with st.expander("🔍 Eksplorasi Operasi Dasar Matriks Lainnya (Transpose, Perkalian Skalar, Penjumlahan)"):
        st.write(f"**Ukuran matriks koordinat P:** `{len(P_awal)} baris × {len(P_awal[0])} kolom`")
        P_transpose = transpose_manual(P_awal)
        st.write("**1. Transpose Matriks $P^T$ (berukuran N×2):**")
        st.latex(matriks_ke_latex(P_transpose, "P^T"))

        col_op1, col_op2 = st.columns(2)
        with col_op1:
            skalar_k = st.number_input("Skalar k untuk k · P:", value=2.0, step=0.5)
            st.latex(matriks_ke_latex(kali_skalar_manual(skalar_k, P_awal), f"{skalar_k:.1f}P"))
        with col_op2:
            geser_x = st.number_input("Penjumlahan elemen x (+dx):", value=1.0, step=0.5)
            geser_y = st.number_input("Penjumlahan elemen y (+dy):", value=1.0, step=0.5)
            B_tambah = [[geser_x] * len(P_awal[0]), [geser_y] * len(P_awal[0])]
            st.latex(matriks_ke_latex(tambah_matriks_manual(P_awal, B_tambah), "P + B"))


# ------------------------------------------------------------------------------
# TAB 2: OBE (RANK) & SPL TRANSFORMASI BALIK (INVERSE MAPPING)
# ------------------------------------------------------------------------------
with tab2:
    col_obe, col_spl = st.columns(2)

    with col_obe:
        st.subheader("Modul Eksplorasi: OBE & Rank Matriks T")
        hasil_obe = obe_rank_2x2_manual(T)
        st.write(f"**Rank Matriks T:** `rank(T) = {hasil_obe['rank']}`")
        st.latex(matriks_ke_latex(hasil_obe["rref"], r"\text{RREF}(T)"))

        if hasil_obe["rank"] == 2:
            st.success("Rank = 2 → Ruang hasil transformasi tetap berdimensi 2 (bidang 2D).")
        elif hasil_obe["rank"] == 1:
            st.warning("Rank = 1 → Ruang hasil transformasi kolaps ke dimensi 1 (garis lurus melalui titik asal).")
        else:
            st.error("Rank = 0 → Seluruh titik dipetakan ke titik nol (0, 0) berdimensi 0.")

        st.markdown("**Langkah-langkah OBE Manual:**")
        for no, teks_langkah in enumerate(hasil_obe["langkah"], start=1):
            st.write(f"{no}. `{teks_langkah}`")

    with col_spl:
        st.subheader("Fitur Utama: Transformasi Balik (SPL T·x = b)")
        st.caption(
            "Menyelesaikan sistem persamaan linier T · x = b menggunakan fungsi manual "
            "`eliminasi_gauss_2x2()` dari `algoritma_inti.py` untuk mencari titik asal x."
        )

        # Pilihan cepat mengambil salah satu titik hasil P' atau memasukkan b secara manual
        opsi_b = [
            f"Gunakan titik hasil {label_titik[i]}' ({bersihkan_nol(P_hasil[0][i]):.2f}, {bersihkan_nol(P_hasil[1][i]):.2f})"
            for i in range(min(len(label_titik), 5))
        ] + ["Input Koordinat b Kustom"]

        mode_b = st.selectbox("Pilih koordinat hasil b:", options=opsi_b)

        if mode_b == "Input Koordinat b Kustom":
            cb1, cb2 = st.columns(2)
            bx = cb1.number_input("bx (koordinat x hasil)", value=3.0, step=0.5)
            by = cb2.number_input("by (koordinat y hasil)", value=5.0, step=0.5)
        else:
            idx_pilih = opsi_b.index(mode_b)
            bx = float(P_hasil[0][idx_pilih])
            by = float(P_hasil[1][idx_pilih])

        hasil_spl = eliminasi_gauss_2x2(T, [bx, by])

        st.latex(
            rf"\begin{{bmatrix}} {T[0][0]:.2f} & {T[0][1]:.2f} \\ {T[1][0]:.2f} & {T[1][1]:.2f} \end{{bmatrix}}"
            rf"\begin{{bmatrix}} x \\ y \end{{bmatrix}} = \begin{{bmatrix}} {bx:.2f} \\ {by:.2f} \end{{bmatrix}}"
        )

        if hasil_spl["status"] == "Solusi Tunggal":
            x_asal, y_asal = hasil_spl["solusi"]
            st.success(
                f"**Status:** {hasil_spl['status']}  \n"
                f"**Titik Asal Ditemukan:** `x = ({bersihkan_nol(x_asal):.4f}, {bersihkan_nol(y_asal):.4f})`"
            )
        elif hasil_spl["status"] == "Solusi Tak Hingga Banyaknya":
            st.warning(f"**Status:** {hasil_spl['status']}  \n{hasil_spl['pesan']}")
        else:
            st.error(f"**Status:** {hasil_spl['status']}  \n{hasil_spl['pesan']}")

        st.markdown("**Riwayat Eliminasi Gauss (OBE pada [T | b]):**")
        for no, teks_step in enumerate(hasil_spl["langkah_obe"], start=1):
            st.write(f"{no}. `{teks_step}`")


# ------------------------------------------------------------------------------
# TAB 3: RUANG VEKTOR (BASIS STANDAR, KOMBINASI LINIER, SPAN & KEBEBASAN LINIER)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Modul Eksplorasi: Ruang Vektor di $\\mathbb{R}^2$")

    Te1 = [T[0][0], T[1][0]]
    Te2 = [T[0][1], T[1][1]]

    col_rv1, col_rv2 = st.columns(2)
    with col_rv1:
        st.markdown("**Transformasi Vektor Basis Standar:**")
        st.latex(
            rf"\mathbf{{e}}_1 = \begin{{bmatrix}} 1 \\ 0 \end{{bmatrix}} \mapsto "
            rf"T\mathbf{{e}}_1 = \begin{{bmatrix}} {bersihkan_nol(Te1[0]):.2f} \\ {bersihkan_nol(Te1[1]):.2f} \end{{bmatrix}}"
        )
        st.latex(
            rf"\mathbf{{e}}_2 = \begin{{bmatrix}} 0 \\ 1 \end{{bmatrix}} \mapsto "
            rf"T\mathbf{{e}}_2 = \begin{{bmatrix}} {bersihkan_nol(Te2[0]):.2f} \\ {bersihkan_nol(Te2[1]):.2f} \end{{bmatrix}}"
        )

        st.markdown("**Uji Kebebasan Linier & Rentang (*Span*):**")
        if abs(det_T) > EPSILON:
            st.success(
                f"Karena $\\det([T\\mathbf{{e}}_1 \\;\\; T\\mathbf{{e}}_2]) = {det_T:.2f} \\neq 0$, "
                "vektor $T\\mathbf{e}_1$ dan $T\\mathbf{e}_2$ **bebas linier** dan merentang seluruh bidang $\\mathbb{R}^2$."
            )
        else:
            st.warning(
                "Karena $\\det([T\\mathbf{{e}}_1 \\;\\; T\\mathbf{{e}}_2]) = 0$, "
                "vektor $T\\mathbf{e}_1$ dan $T\\mathbf{e}_2$ **bergantung linier** (segaris/nol), "
                "sehingga *span*-nya menyusut menjadi garis 1D atau titik asal."
            )

    with col_rv2:
        st.markdown("**Demonstrasi Kombinasi Linier ($T(c_1\\mathbf{e}_1 + c_2\\mathbf{e}_2) = c_1 T\\mathbf{e}_1 + c_2 T\\mathbf{e}_2$):**")
        k1, k2 = st.columns(2)
        c1 = k1.number_input("Koefisien c1 (sumbu-x)", value=3.0, step=0.5)
        c2 = k2.number_input("Koefisien c2 (sumbu-y)", value=2.0, step=0.5)

        # Dihitung lewat perkalian matriks manual
        v_kolom = [[c1], [c2]]
        Tv_matriks = kali_matriks_manual(T, v_kolom)
        # Dihitung lewat kombinasi linier kolom T
        kombinasi_x = c1 * Te1[0] + c2 * Te2[0]
        kombinasi_y = c1 * Te1[1] + c2 * Te2[1]

        st.latex(
            rf"\mathbf{{v}} = {c1:.1f}\mathbf{{e}}_1 + {c2:.1f}\mathbf{{e}}_2 = "
            rf"\begin{{bmatrix}} {c1:.2f} \\ {c2:.2f} \end{{bmatrix}}"
        )
        st.latex(
            rf"T\mathbf{{v}} = {c1:.1f}T\mathbf{{e}}_1 + {c2:.1f}T\mathbf{{e}}_2 = "
            rf"\begin{{bmatrix}} {bersihkan_nol(kombinasi_x):.2f} \\ {bersihkan_nol(kombinasi_y):.2f} \end{{bmatrix}}"
        )
        selisih_linier = math.hypot(Tv_matriks[0][0] - kombinasi_x, Tv_matriks[1][0] - kombinasi_y)
        st.caption(f"Verifikasi numerik ||T·v - (c1·Te1 + c2·Te2)|| = {selisih_linier:.2e}")


# ------------------------------------------------------------------------------
# TAB 4: NILAI & VEKTOR EIGEN (DENGAN VERIFIKASI T*v ≈ λ*v)
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Modul Eksplorasi: Nilai Eigen ($\\lambda$) & Vektor Eigen ($\\mathbf{v}$)")

    tr_T = T[0][0] + T[1][1]
    diskriminan = (tr_T ** 2) - (4.0 * det_T)

    st.markdown("**Persamaan Karakteristik $\\det(T - \\lambda I) = 0$:**")
    st.latex(
        rf"\lambda^2 - ({tr_T:.2f})\lambda + ({det_T:.2f}) = 0, \quad "
        rf"\text{{Diskriminan }} D = {diskriminan:.4f}"
    )

    # Komputasi eigen menggunakan NumPy sesuai izin modul, disertai verifikasi manual T*v ≈ λ*v
    eigvals, eigvecs = np.linalg.eig(np.array(T, dtype=float))

    if np.any(np.abs(np.imag(eigvals)) > EPSILON):
        st.info(
            "**Nilai Eigen Bersifat Kompleks ($D < 0$):** Tidak terdapat vektor eigen riil pada bidang 2D. "
            "Secara geometris (seperti pada rotasi murni), tidak ada garis arah yang tetap sejajar setelah transformasi."
        )
        for i in range(2):
            st.write(f"- $\\lambda_{i+1} = {eigvals[i]:.4f}$")
    else:
        col_eg1, col_eg2 = st.columns([1.1, 1.2])
        pasangan_plot = []

        with col_eg1:
            st.success("Matriks memiliki nilai dan vektor eigen riil ($D \\ge 0$).")
            for i in range(2):
                lam = bersihkan_nol(np.real(eigvals[i]))
                vec = [
                    bersihkan_nol(np.real(eigvecs[0, i])),
                    bersihkan_nol(np.real(eigvecs[1, i])),
                ]
                # Verifikasi T*v menggunakan fungsi perkalian matriks manual dari algoritma_inti.py
                Tv_res = kali_matriks_manual(T, [[vec[0]], [vec[1]]])
                Tv = [bersihkan_nol(Tv_res[0][0]), bersihkan_nol(Tv_res[1][0])]
                lam_v = [bersihkan_nol(lam * vec[0]), bersihkan_nol(lam * vec[1])]
                galat = math.hypot(Tv[0] - lam_v[0], Tv[1] - lam_v[1])

                pasangan_plot.append((lam, vec, Tv))

                st.markdown(f"**Pasangan Eigen {i+1}:**")
                st.latex(
                    rf"\lambda_{i+1} = {lam:.4f}, \quad "
                    rf"\mathbf{{v}}_{i+1} = \begin{{bmatrix}} {vec[0]:.4f} \\ {vec[1]:.4f} \end{{bmatrix}}"
                )
                st.write(
                    f"- $T\\mathbf{{v}}_{i+1}$ (manual) = `({Tv[0]:.4f}, {Tv[1]:.4f})`  \n"
                    f"- $\\lambda_{i+1}\\mathbf{{v}}_{i+1}$ = `({lam_v[0]:.4f}, {lam_v[1]:.4f})`  \n"
                    f"- Verifikasi galat $\\|T\\mathbf{{v}} - \\lambda\\mathbf{{v}}\\| = $ `{galat:.2e}` ✅"
                )

        with col_eg2:
            fig_eigen = gambar_vektor_eigen(T, pasangan_plot)
            st.pyplot(fig_eigen)
            plt.close(fig_eigen)