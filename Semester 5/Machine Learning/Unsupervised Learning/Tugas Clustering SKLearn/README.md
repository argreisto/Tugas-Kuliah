# Latihan Clustering dan PCA

Repository ini berisi pengerjaan tiga latihan **Unsupervised Learning** menggunakan Python dan Jupyter Notebook. Materi utama yang dibahas adalah clustering, evaluasi hasil clustering, dan dimensionality reduction menggunakan PCA.

## Isi Repository

| File | Keterangan |
|---|---|
| `latihan clustering dan PCA.ipynb` | Notebook utama yang berisi kode, visualisasi, evaluasi, dan interpretasi hasil latihan. |
| `Mall_Customers.csv` | Dataset pelanggan mall yang digunakan pada latihan clustering. |
| `requirements.txt` | Daftar library Python yang dibutuhkan untuk menjalankan notebook. |
| `.gitignore` | Mengabaikan file sementara dan file lokal yang tidak perlu diunggah. |

## Daftar Latihan

### Latihan 1 — SKLearn K-Means
Mengelompokkan pelanggan mall menggunakan fitur usia, pendapatan tahunan, dan spending score. Tahapannya meliputi preprocessing, penentuan jumlah cluster dengan Elbow Method, pemodelan K-Means, visualisasi, dan interpretasi karakteristik cluster.

Notebook juga memuat simulasi K-Means dari nol menggunakan contoh data mainan, kemudian membandingkan hasilnya dengan implementasi K-Means dari scikit-learn.

### Latihan 2 — Studi Kasus Clustering
Melakukan analisis clustering pada dataset `Mall_Customers.csv` dengan fitur Annual Income dan Spending Score. Metode yang dicoba meliputi:
- K-Means dan Elbow Method
- Evaluasi Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index
- Hierarchical/Agglomerative Clustering dengan beberapa metode linkage
- DBSCAN dan analisis parameter `eps` serta `min_samples`

Hasil clustering divisualisasikan dan diinterpretasikan untuk memahami karakteristik kelompok pelanggan.

### Latihan 3 — SKLearn PCA
Menggunakan dataset Iris untuk membandingkan model Decision Tree sebelum dan sesudah reduksi dimensi dengan Principal Component Analysis (PCA). Evaluasi dilakukan dengan membandingkan akurasi model dan explained variance.

Notebook juga menampilkan perbandingan visualisasi PCA, LDA, dan t-SNE.

## Dataset

Dataset `Mall_Customers.csv` berisi 200 data pelanggan dengan atribut:
- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

Sumber dataset: [Customer Segmentation Tutorial — Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python).

Dataset Iris pada latihan PCA dimuat langsung melalui `scikit-learn`, sehingga tidak memerlukan file CSV tambahan.

## Teknologi dan Library

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

## Cara Menjalankan

1. Clone repository:

   ```bash
   git clone <URL-REPOSITORY>
   ```

2. Masuk ke folder repository:

   ```bash
   cd <NAMA-FOLDER-REPOSITORY>
   ```

3. (Opsional) Buat dan aktifkan virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\\Scripts\\activate
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

4. Install library yang dibutuhkan:

   ```bash
   pip install -r requirements.txt
   ```

5. Jalankan Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

6. Buka file `latihan clustering dan PCA.ipynb`, lalu jalankan seluruh cell secara berurutan.

> Pastikan file `Mall_Customers.csv` berada dalam folder yang sama dengan notebook. Notebook memiliki alternatif pengambilan dataset dari URL jika file CSV lokal tidak ditemukan, sehingga koneksi internet diperlukan untuk alternatif tersebut.

## Catatan

- Hasil clustering dapat memiliki nomor label cluster yang berbeda pada proses atau versi library tertentu. Interpretasi sebaiknya berfokus pada karakteristik masing-masing cluster.
- Pada latihan PCA, PCA di-fit menggunakan data training, kemudian data testing ditransformasikan menggunakan model PCA yang sama untuk menghindari data leakage.
- Notebook berisi penjelasan, kode, tabel, visualisasi, evaluasi, dan kesimpulan dari setiap latihan.

---
**Topik:** Unsupervised Learning — Clustering dan Dimensionality Reduction (PCA)
