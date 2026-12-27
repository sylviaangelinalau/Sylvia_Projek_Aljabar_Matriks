# ==============================================================================
# MODUL ALGORITMA INTI (PYTHON MURNI TANPA LIBRARY SOLVER INSTAN)
# Proyek 5: Simulator Transformasi Geometri 2D
# ==============================================================================

# Konstanta toleransi untuk menghindari ketidakakuratan bilangan floating-point
EPSILON = 1e-9


# ------------------------------------------------------------------------------
# ALGORITMA INTI 1: PERKALIAN MATRIKS MANUAL (2x2 dikali 2xN)
# ------------------------------------------------------------------------------
def kali_matriks_manual(matriks_T, matriks_P):
    """
    Mengalikan matriks transformasi T (berukuran 2x2) dengan matriks koordinat
    bangun datar P (berukuran 2xN) secara manual menggunakan perulangan bersarang.
    """
    # Mengambil jumlah baris dan kolom dari matriks T
    baris_T = len(matriks_T)
    kolom_T = len(matriks_T[0])

    # Mengambil jumlah baris dan kolom dari matriks P
    baris_P = len(matriks_P)
    kolom_P = len(matriks_P[0])

    # Validasi syarat perkalian matriks: jumlah kolom T harus sama dengan baris P
    if kolom_T != baris_P:
        raise ValueError(
            f"Ukuran matriks tidak kompatibel: ({baris_T}x{kolom_T}) "
            f"tidak dapat dikalikan dengan ({baris_P}x{kolom_P})."
        )

    # Menyiapkan matriks hasil kosong berukuran baris_T x kolom_P berisi nilai 0.0
    hasil = [[0.0 for _ in range(kolom_P)] for _ in range(baris_T)]

    # Perulangan lapis 1: menelusuri setiap baris pada matriks T (i = 0, 1)
    for i in range(baris_T):
        # Perulangan lapis 2: menelusuri setiap kolom/titik pada matriks P (j = 0..N-1)
        for j in range(kolom_P):
            # Variabel penampung jumlah perkalian baris ke-i dengan kolom ke-j
            total = 0.0
            # Perulangan lapis 3: menjumlahkan T[i][k] * P[k][j]
            for k in range(kolom_T):
                total += matriks_T[i][k] * matriks_P[k][j]
            # Menyimpan hasil perkalian ke posisi (i, j) pada matriks hasil
            hasil[i][j] = total

    # Mengembalikan matriks koordinat hasil transformasi berukuran 2xN
    return hasil


# ------------------------------------------------------------------------------
# ALGORITMA INTI 2A: DETERMINAN MATRIKS 2x2 MANUAL
# ------------------------------------------------------------------------------
def determinan_2x2_manual(matriks_T):
    """
    Menghitung determinan matriks persegi 2x2 secara manual dengan rumus ad - bc.
    """
    # Memastikan matriks berukuran tepat 2x2
    if len(matriks_T) != 2 or len(matriks_T[0]) != 2 or len(matriks_T[1]) != 2:
        raise ValueError("Fungsi ini hanya menerima matriks persegi berukuran 2x2.")

    # Mengambil masing-masing elemen a, b, c, d dari matriks 2x2
    a = matriks_T[0][0]
    b = matriks_T[0][1]
    c = matriks_T[1][0]
    d = matriks_T[1][1]

    # Menghitung determinan dengan rumus (a * d) - (b * c)
    det = (a * d) - (b * c)

    # Mengembalikan nilai determinan
    return det


# ------------------------------------------------------------------------------
# ALGORITMA INTI 2B: ELIMINASI GAUSS (OBE) UNTUK SPL / INVERSE MAPPING
# ------------------------------------------------------------------------------
def eliminasi_gauss_2x2(matriks_T, vektor_b):
    """
    Menyelesaikan sistem persamaan linier T * x = b menggunakan Operasi Baris
    Elementer (OBE) dan partial pivoting untuk fitur transformasi balik.
    Mengembalikan dictionary berisi status solusi, nilai x, dan riwayat langkah OBE.
    """
    # Menyalin data ke matriks diperbesar (augmented matrix) [T | b] bertipe float
    # agar matriks asli pengguna tidak ikut berubah saat proses eliminasi
    aug = [
        [float(matriks_T[0][0]), float(matriks_T[0][1]), float(vektor_b[0])],
        [float(matriks_T[1][0]), float(matriks_T[1][1]), float(vektor_b[1])],
    ]

    # List untuk mencatat setiap langkah OBE agar dapat ditampilkan di aplikasi/laporan
    langkah_obe = [
        f"Matriks diperbesar awal [T | b]: {aug[0]} dan {aug[1]}"
    ]

    # --- LANGKAH 1: PARTIAL PIVOTING PADA KOLOM 1 ---
    # Jika nilai mutlak elemen baris 2 kolom 1 lebih besar dari baris 1 kolom 1, tukar baris
    # Tujuannya menghindari pembagian dengan nol dan meningkatkan akurasi numerik
    if abs(aug[1][0]) > abs(aug[0][0]):
        aug[0], aug[1] = aug[1], aug[0]
        langkah_obe.append(
            f"OBE (Tukar Baris R1 <-> R2): {aug[0]} dan {aug[1]}"
        )

    # Mengambil elemen pivot pertama pada posisi (0, 0)
    pivot_1 = aug[0][0]

    # --- LANGKAH 2: PENGECEKAN PIVOT PERTAMA TERHADAP NOL ---
    # Jika |pivot_1| < 1e-9, seluruh kolom pertama bernilai 0 (matriks pasti singular)
    if abs(pivot_1) < EPSILON:
        langkah_obe.append(
            "Pivot kolom 1 bernilai 0 (|pivot| < 1e-9): matriks singular."
        )
        # Cek kolom kedua dengan partial pivoting antara baris 1 dan baris 2
        if abs(aug[1][1]) > abs(aug[0][1]):
            aug[0], aug[1] = aug[1], aug[0]
            langkah_obe.append(
                f"OBE (Tukar Baris R1 <-> R2 untuk pivot kolom 2): {aug[0]} dan {aug[1]}"
            )

        # Jika elemen kolom kedua juga nol, maka seluruh matriks T adalah matriks nol
        if abs(aug[0][1]) < EPSILON:
            # Jika ruas kanan keduanya nol (0 = 0), solusi tak hingga banyaknya
            if abs(aug[0][2]) < EPSILON and abs(aug[1][2]) < EPSILON:
                return {
                    "status": "Solusi Tak Hingga Banyaknya",
                    "solusi": None,
                    "pesan": "Matriks transformasi bernilai nol dan b = (0, 0); semua titik asal memenuhi.",
                    "langkah_obe": langkah_obe,
                }
            # Jika ada ruas kanan tak nol (0 = k), sistem inkonsisten (tidak ada solusi)
            else:
                return {
                    "status": "Tidak Ada Solusi (Inkonsisten)",
                    "solusi": None,
                    "pesan": "Matriks nol tidak dapat memetakan titik asal ke koordinat b selain (0, 0).",
                    "langkah_obe": langkah_obe,
                }
        else:
            # Mengeliminasi elemen baris 2 kolom 2 menggunakan baris 1
            faktor = aug[1][1] / aug[0][1]
            aug[1][1] -= faktor * aug[0][1]
            aug[1][2] -= faktor * aug[0][2]
            langkah_obe.append(
                f"OBE (R2 <- R2 - ({faktor:.4f})*R1): {aug[0]} dan {aug[1]}"
            )

            # Mengecek konsistensi baris kedua (0x + 0y = aug[1][2])
            if abs(aug[1][2]) < EPSILON:
                return {
                    "status": "Solusi Tak Hingga Banyaknya",
                    "solusi": None,
                    "pesan": "Matriks singular (det = 0), titik hasil berada pada ruang kolom (variabel x bebas).",
                    "langkah_obe": langkah_obe,
                }
            else:
                return {
                    "status": "Tidak Ada Solusi (Inkonsisten)",
                    "solusi": None,
                    "pesan": "Matriks singular (det = 0) dan titik hasil berada di luar ruang kolom.",
                    "langkah_obe": langkah_obe,
                }

    # --- LANGKAH 3: ELIMINASI MAJU (MENOLKAN ELEMEN DI BAWAH PIVOT 1) ---
    # Menghitung faktor pengali untuk mengeliminasi aug[1][0]
    faktor = aug[1][0] / pivot_1
    # Mengurangi setiap elemen pada baris 2 dengan (faktor * baris 1)
    for j in range(3):
        aug[1][j] = aug[1][j] - (faktor * aug[0][j])

    # Mencatat hasil bentuk eselon baris setelah eliminasi
    langkah_obe.append(
        f"OBE (R2 <- R2 - ({faktor:.4f})*R1): "
        f"[{aug[0][0]:.2f}, {aug[0][1]:.2f} | {aug[0][2]:.2f}] dan "
        f"[{aug[1][0]:.2f}, {aug[1][1]:.2f} | {aug[1][2]:.2f}]"
    )

    # --- LANGKAH 4: PENGECEKAN PIVOT KEDUA TERHADAP NOL ---
    # Mengambil elemen pivot kedua pada posisi (1, 1)
    pivot_2 = aug[1][1]

    # Cek aman sebelum pembagian: jika |pivot_2| < 1e-9, matriks bersifat singular (det = 0)
    if abs(pivot_2) < EPSILON:
        # Memeriksa ruas kanan baris kedua: 0*y = aug[1][2]
        if abs(aug[1][2]) < EPSILON:
            # 0 = 0 berarti konsisten tetapi bergantung linier -> solusi tak hingga
            return {
                "status": "Solusi Tak Hingga Banyaknya",
                "solusi": None,
                "pesan": "Matriks singular (|pivot| < 1e-9, det = 0). Titik b berada pada garis hasil transformasi sehingga memiliki tak hingga titik asal.",
                "langkah_obe": langkah_obe,
            }
        else:
            # 0 = angka tak nol berarti kontradiksi -> tidak ada solusi
            return {
                "status": "Tidak Ada Solusi (Inkonsisten)",
                "solusi": None,
                "pesan": "Matriks singular (|pivot| < 1e-9, det = 0). Titik b berada di luar garis hasil transformasi sehingga tidak memiliki titik asal.",
                "langkah_obe": langkah_obe,
            }

    # --- LANGKAH 5: SUBSTITUSI BALIK (BACK SUBSTITUTION) ---
    # Karena kedua pivot tak nol, SPL pasti memiliki solusi tunggal
    # Mencari nilai y dari baris kedua: pivot_2 * y = aug[1][2]
    y = aug[1][2] / pivot_2
    # Mencari nilai x dari baris pertama: pivot_1 * x + aug[0][1] * y = aug[0][2]
    x = (aug[0][2] - (aug[0][1] * y)) / pivot_1

    # Mengembalikan hasil solusi tunggal
    return {
        "status": "Solusi Tunggal",
        "solusi": [x, y],
        "pesan": "Transformasi balik berhasil menemukan titik asal secara tunggal.",
        "langkah_obe": langkah_obe,
    }


# ------------------------------------------------------------------------------
# FUNGSI BANTUAN: MENAMPILKAN KOORDINAT DARI MATRIKS 2xN
# ------------------------------------------------------------------------------
def format_titik(matriks_P, label_titik=("A", "B", "C")):
    """Mengubah matriks 2xN menjadi teks daftar koordinat (x, y) yang mudah dibaca."""
    daftar = []
    # Menelusuri setiap kolom sebagai satu titik koordinat
    for j in range(len(matriks_P[0])):
        nama = label_titik[j] if j < len(label_titik) else f"P{j+1}"
        daftar.append(f"{nama}({matriks_P[0][j]:.2f}, {matriks_P[1][j]:.2f})")
    return ", ".join(daftar)


# ==============================================================================
# BLOK UJI COBA MANDIRI (VALIDASI TERHADAP PERHITUNGAN MANUAL)
# ==============================================================================
if __name__ == "__main__":
    # Data segitiga sama kaki: A(1, 1), B(5, 1), C(3, 3) dalam matriks 2x3
    P = [
        [1, 5, 3],  # Baris 1: koordinat x
        [1, 1, 3],  # Baris 2: koordinat y
    ]

    print("=" * 65)
    print("UJI COBA ALGORITMA INTI SIMULATOR TRANSFORMASI GEOMETRI 2D")
    print("=" * 65)
    print("Koordinat Awal P:", format_titik(P))

    # --------------------------------------------------------------------------
    # SKENARIO 1: KASUS NORMAL (SCALING 2 KALI LIPAT)
    # --------------------------------------------------------------------------
    T1 = [
        [2, 0],
        [0, 2],
    ]
    print("\n--- SKENARIO 1: KASUS NORMAL (SCALING 2x) ---")
    print("Matriks T1:", T1)

    # 1. Menghitung determinan T1 secara manual
    det_T1 = determinan_2x2_manual(T1)
    print(f"Determinan det(T1) = {det_T1} (Non-singular, skala luas = {abs(det_T1)}x)")

    # 2. Mengalikan T1 dengan matriks koordinat P secara manual
    P_hasil_1 = kali_matriks_manual(T1, P)
    print("Hasil Transformasi (T1 * P):", format_titik(P_hasil_1, ("A'", "B'", "C'")))

    # 3. Uji Transformasi Balik (Inverse Mapping) untuk mengembalikan A', B', C' ke A, B, C
    print("\nUji Transformasi Balik (SPL T1 * x = b dengan Eliminasi Gauss):")
    label_awal = ("A", "B", "C")
    for idx in range(len(P_hasil_1[0])):
        # Mengambil vektor kolom titik hasil ke-idx sebagai vektor b
        titik_hasil = [P_hasil_1[0][idx], P_hasil_1[1][idx]]
        hasil_spl = eliminasi_gauss_2x2(T1, titik_hasil)
        x_asal, y_asal = hasil_spl["solusi"]
        print(
            f"  Titik {label_awal[idx]}'({titik_hasil[0]:.0f}, {titik_hasil[1]:.0f}) "
            f"-> Kembali ke {label_awal[idx]}({x_asal:.2f}, {y_asal:.2f}) "
            f"[{hasil_spl['status']}]"
        )

    # --------------------------------------------------------------------------
    # SKENARIO 2: KASUS BATAS / SINGULAR (DET = 0)
    # --------------------------------------------------------------------------
    T2 = [
        [1, 2],
        [2, 4],
    ]
    print("\n--- SKENARIO 2: KASUS BATAS / SINGULAR (DET = 0) ---")
    print("Matriks T2:", T2)

    # 1. Menghitung determinan T2 secara manual
    det_T2 = determinan_2x2_manual(T2)
    print(f"Determinan det(T2) = {det_T2} (Singular, bangun 2D kolaps ke garis y = 2x)")

    # 2. Mengalikan T2 dengan matriks koordinat P secara manual
    P_hasil_2 = kali_matriks_manual(T2, P)
    print("Hasil Transformasi (T2 * P):", format_titik(P_hasil_2, ("A'", "B'", "C'")))

    # 3. Uji Transformasi Balik pada matriks singular (tidak boleh crash / ZeroDivisionError)
    print("\nUji Transformasi Balik pada Matriks Singular:")

    # Kasus 2a: Titik b = (3, 6) berada di garis y = 2x -> Solusi Tak Hingga
    b_pada_garis = [3, 6]
    uji_2a = eliminasi_gauss_2x2(T2, b_pada_garis)
    print(f"  Input b = {b_pada_garis} -> Status: {uji_2a['status']}")
    print(f"    Pesan : {uji_2a['pesan']}")
    for langkah in uji_2a["langkah_obe"]:
        print(f"    - {langkah}")

    # Kasus 2b: Titik b = (3, 5) di luar garis y = 2x -> Tidak Ada Solusi
    b_luar_garis = [3, 5]
    uji_2b = eliminasi_gauss_2x2(T2, b_luar_garis)
    print(f"\n  Input b = {b_luar_garis} -> Status: {uji_2b['status']}")
    print(f"    Pesan : {uji_2b['pesan']}")
    for langkah in uji_2b["langkah_obe"]:
        print(f"    - {langkah}")