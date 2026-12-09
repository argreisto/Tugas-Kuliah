# Klasifikasi Gambar Kamar Rapi dan Berantakan

Ini adalah latihan membuat model klasifikasi gambar dengan TensorFlow dan Keras. Modelnya dibuat untuk menebak apakah foto sebuah kamar termasuk rapi (clean) atau berantakan (messy). Latihan ini mengikuti materi pengenalan TensorFlow yang diberikan di kelas, lalu ditambah beberapa eksplorasi supaya pemahamannya lebih lengkap.

Dataset yang dipakai adalah messy-vs-clean-room. Isinya 192 gambar latih (96 rapi dan 96 berantakan) dan sebagian gambar untuk validasi. Dataset ini diunduh otomatis lewat kode di dalam notebook, jadi tidak perlu diunduh manual dan tidak ikut disimpan di repository ini.

## Isi notebook

Notebook dimulai dari cek versi TensorFlow, lalu mengunduh dan mengeksplorasi dataset, yaitu jumlah gambar tiap kelas, contoh gambar, dan ukuran gambar aslinya. Setelah itu dilakukan augmentasi gambar dengan ImageDataGenerator, kemudian dibuat model CNN dengan empat lapis Conv2D dan MaxPooling2D. Model dilatih dengan loss binary_crossentropy dan optimizer Adam.

Di luar materi, saya menambahkan visualisasi hasil augmentasi, perhitungan manual jumlah parameter model, visualisasi feature map, grafik akurasi dan loss, confusion matrix, classification report, dan daftar gambar yang salah diprediksi. Ada juga eksperimen yang membandingkan empat variasi model (model asli, tanpa augmentasi, dengan dropout, dan model yang lebih kecil), serta penyimpanan model ke format .keras dan .tflite.

Di bagian akhir ada sel untuk menguji model memakai foto kamar sendiri.

## Tentang versi ini

Ini versi lengkap atau versi berat. Pada bagian eksperimen, setiap model dilatih sebanyak 20 epoch, sama seperti training utama, dan progress tiap epoch tidak ditampilkan. Karena ada empat model yang dilatih, bagian ini cukup lama, terutama kalau dijalankan tanpa GPU. Hasilnya lebih lengkap, tapi memakan waktu lebih banyak.

Kalau ingin versi yang lebih cepat, pakai versi ringan yang ada di repository terpisah.

## Cara menjalankan

Buka Google Colab, pilih Upload, lalu masukkan file klasifikasi_kamar_berat.ipynb. Setelah itu pilih Runtime lalu Run all. Supaya training lebih cepat, ganti dulu runtime-nya ke GPU lewat Runtime, Change runtime type, lalu pilih T4 GPU.

Sel pengujian foto di dekat bagian akhir akan meminta file gambar. Klik Choose Files lalu pilih foto kamar yang ingin dicoba. Fungsi upload itu hanya jalan di Google Colab, jadi tidak akan bekerja kalau notebook dijalankan di komputer sendiri.

## Catatan

Hasil akurasi bisa berbeda di setiap kali dijalankan karena ada faktor acak dan datanya hanya sedikit. Pada kode prediksi gambar, nilai piksel dibagi 255 supaya skalanya sama dengan saat training. Di materi asli bagian ini tidak ada, dan tanpa itu hasil prediksi bisa tidak akurat.
