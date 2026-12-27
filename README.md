# Simulator Transformasi Geometri 2D

## 1. Deskripsi Singkat Proyek

**Simulator Transformasi Geometri 2D** merupakan aplikasi berbasis web yang dikembangkan menggunakan Python dan Streamlit untuk membantu pengguna memahami serta memvisualisasikan konsep Aljabar Matriks, khususnya dalam transformasi geometri dua dimensi.

Aplikasi ini menyediakan perhitungan matriks dan visualisasi perubahan posisi maupun bentuk objek pada bidang koordinat 2D. Pengguna dapat memasukkan matriks atau nilai tertentu, kemudian melihat proses perhitungan serta hasilnya secara langsung.

Perhitungan pada algoritma inti, seperti perkalian matriks dan eliminasi Gauss, diimplementasikan secara manual tanpa menggunakan built-in solver, sehingga proses matematis dapat dipelajari dan ditelusuri.

## 2. Fitur Utama

Aplikasi ini mencakup tujuh materi Aljabar Matriks:

1. **Operasi Matriks**  
   Melakukan operasi dasar matriks, seperti penjumlahan, pengurangan, dan perkalian matriks.

2. **Determinan Matriks**  
   Menghitung nilai determinan matriks dan mengidentifikasi sifat matriks berdasarkan nilai determinannya.

3. **Invers Matriks**  
   Menghitung invers matriks apabila matriks tersebut memenuhi syarat untuk memiliki invers.

4. **Sistem Persamaan Linear (SPL)**  
   Menyelesaikan sistem persamaan linear menggunakan metode eliminasi Gauss.

5. **Rank Matriks**  
   Menentukan peringkat (rank) matriks melalui proses eliminasi baris elementer (OBE).

6. **Nilai Eigen dan Vektor Eigen**  
   Menganalisis nilai eigen dan vektor eigen dari suatu matriks persegi.

7. **Transformasi Geometri 2D**  
   Melakukan transformasi objek dua dimensi menggunakan matriks transformasi, seperti scaling, rotasi, refleksi, dan shear, serta menampilkan visualisasi objek sebelum dan sesudah transformasi.

## 3. Struktur Folder Proyek

Struktur folder proyek disusun sebagai berikut:

```text
Sylvia_Projek_Aljabar_Matriks/
│
├── app.py
│   └── Antarmuka web Streamlit dan visualisasi
│       menggunakan Matplotlib.
│
├── algoritma_inti.py
│   └── Kumpulan fungsi perhitungan matriks,
│       termasuk perkalian matriks 2x2 dan
│       eliminasi Gauss secara manual.
│
├── requirements.txt
│   └── Daftar library Python yang diperlukan.
│
└── README.md
    └── Dokumentasi proyek dan panduan penggunaan.
```

### Penjelasan File

- **app.py**: File utama yang menjalankan aplikasi Streamlit, menerima input pengguna, menampilkan hasil perhitungan, dan menyajikan visualisasi menggunakan Matplotlib.
- **algoritma_inti.py**: Berisi implementasi fungsi algoritma perhitungan matriks secara manual tanpa menggunakan built-in solver.
- **requirements.txt**: Berisi daftar library yang harus diinstal agar aplikasi dapat dijalankan.
- **README.md**: Berisi dokumentasi, informasi fitur, struktur folder, serta panduan instalasi dan penggunaan aplikasi.

## 4. Teknologi dan Library

Proyek ini menggunakan beberapa teknologi dan library Python berikut:

| Teknologi / Library | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| Streamlit | Membuat antarmuka aplikasi berbasis web |
| Matplotlib | Menampilkan visualisasi grafik 2D |
| NumPy | Mendukung operasi dan pengolahan data numerik |
| Pandas | Membantu pengolahan dan penyajian data dalam bentuk tabel |

## 5. Langkah Instalasi

Ikuti langkah-langkah berikut untuk menginstal dan menjalankan aplikasi pada komputer penguji.

### A. Persiapan

Pastikan komputer telah memiliki:

- Python (disarankan Python versi 3.10 atau lebih baru).
- Terminal atau Command Prompt (CMD).
- Folder proyek `Sylvia_Projek_Aljabar_Matriks`.

Untuk memeriksa instalasi Python, buka terminal atau CMD, kemudian jalankan:

```bash
python --version
```

Jika perintah tersebut tidak dikenali, pengguna Windows dapat mencoba:

```bash
py --version
```

### B. Membuka Folder Proyek

Buka terminal atau CMD, kemudian arahkan direktori ke folder proyek.

Contoh:

```bash
cd Sylvia_Projek_Aljabar_Matriks
```

Pastikan terminal berada di direktori yang sama dengan file `app.py` dan `requirements.txt`.

### C. Membuat Virtual Environment (Opsional tetapi Disarankan)

Buat lingkungan virtual agar library proyek terpisah dari instalasi Python lainnya.

```bash
python -m venv venv
```

Aktifkan virtual environment pada Windows (disarankan menggunakan **Command Prompt / CMD**):

```bash
venv\Scripts\activate.bat
```

*(Catatan Windows: Gunakan Command Prompt / CMD agar terhindar dari pemblokiran skrip ExecutionPolicy pada PowerShell).*

Jika menggunakan macOS atau Linux:

```bash
source venv/bin/activate
```

### D. Menginstal Library

Jalankan perintah berikut untuk menginstal seluruh library yang tercantum dalam `requirements.txt`:

```bash
pip install -r requirements.txt
```

Tunggu hingga proses instalasi selesai.

## 6. Cara Menjalankan Aplikasi

Setelah seluruh library berhasil diinstal, jalankan aplikasi dengan perintah:

```bash
streamlit run app.py
```

Setelah dijalankan, Streamlit akan membuka aplikasi melalui browser secara otomatis.

Jika browser tidak terbuka secara otomatis, perhatikan alamat lokal yang muncul pada terminal, biasanya:

```text
http://localhost:8501
```

Salin alamat tersebut ke browser untuk mengakses aplikasi.

Untuk menghentikan aplikasi, kembali ke terminal atau CMD, kemudian tekan:

```text
Ctrl + C
```

### Alternatif Menjalankan dengan `uv` (Jika Lingkungan Python Menggunakan `uv`)

Apabila penguji menggunakan manajer paket `uv`, aplikasi dapat langsung dijalankan tanpa aktivasi virtual environment secara terpisah melalui perintah:

```bash
uv venv
uv pip install -r requirements.txt
uv run streamlit run app.py
```

## 7. Catatan Penggunaan

- Pastikan seluruh file proyek berada dalam satu folder sesuai struktur yang telah ditentukan.
- Pastikan virtual environment telah aktif sebelum menjalankan aplikasi apabila menggunakan virtual environment.
- Pastikan proses instalasi library berhasil sebelum menjalankan aplikasi.
- Jangan memindahkan atau menghapus file `algoritma_inti.py` karena file tersebut digunakan oleh `app.py` untuk menjalankan fungsi perhitungan.
- Gunakan tombol atau menu yang tersedia pada aplikasi untuk mencoba setiap materi Aljabar Matriks.

---

**Proyek Tugas Kuliah**

**Judul:** Simulator Transformasi Geometri 2D  
**Bahasa Pemrograman:** Python  
**Framework:** Streamlit  
**Visualisasi:** Matplotlib
