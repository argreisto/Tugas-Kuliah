# Klasifikasi Gambar Kucing dan Anjing

Ini adalah latihan membuat model klasifikasi gambar dengan TensorFlow dan Keras. Modelnya dibuat untuk menebak apakah sebuah foto berisi kucing (cat) atau anjing (dog). Latihan ini mengikuti materi pengenalan TensorFlow yang diberikan di kelas Machine Learning, dengan dataset yang diganti ke cats and dogs dari Kaggle, lalu ditambah beberapa eksplorasi supaya pemahamannya lebih lengkap.

Dataset yang dipakai adalah Cat and Dog dari tongpython di Kaggle. Isinya sekitar 8.000 gambar latih dan sekitar 2.000 gambar uji, dan folder uji dipakai sebagai data validasi. Dataset diunduh otomatis lewat kode di dalam notebook, jadi tidak ikut disimpan di repository ini.

## Isi notebook

Notebook dimulai dari cek versi TensorFlow, lalu mengunduh dan mengeksplorasi dataset, yaitu jumlah gambar tiap kelas, contoh gambar, dan ukuran gambar aslinya. Setelah itu dilakukan augmentasi gambar dengan ImageDataGenerator, kemudian dibuat model CNN dengan empat lapis Conv2D dan MaxPooling2D. Model dilatih dengan loss binary_crossentropy dan optimizer Adam selama 20 epoch.

Di luar materi, ada visualisasi hasil augmentasi, perhitungan manual jumlah parameter model, visualisasi feature map, grafik akurasi dan loss, confusion matrix, classification report, dan daftar gambar yang salah diprediksi. Ada juga eksperimen yang membandingkan empat variasi model (model asli, tanpa augmentasi, dengan dropout, dan model yang lebih kecil), serta penyimpanan model ke format .keras dan .tflite. Di bagian akhir ada sel untuk menguji model memakai foto sendiri.

## Cara menjalankan

Buka Google Colab, pilih Upload, lalu masukkan file klasifikasi_kucing_anjing_berat.ipynb. Ganti runtime ke GPU lewat Runtime, Change runtime type, lalu pilih T4 GPU. Setelah itu pilih Runtime lalu Run all.

Dataset diunduh dengan kagglehub. Kalau gagal karena perlu login, notebook akan meminta file kaggle.json. File itu bisa dibuat di akun Kaggle lewat Settings, lalu Create New Token. Sel pengujian foto di bagian akhir memakai fungsi upload milik Colab, jadi tidak jalan kalau notebook dijalankan di komputer sendiri.

## Catatan

Ini versi berat. Datanya jauh lebih banyak dari dataset kamar di materi, jadi training utama dan eksperimen membutuhkan waktu cukup lama, terutama kalau tidak memakai GPU. Jumlah epoch untuk eksperimen bisa diubah lewat variabel EXP_EPOCHS. Hasil akurasi bisa berbeda di setiap kali dijalankan karena ada faktor acak. Pada kode prediksi gambar, nilai piksel dibagi 255 supaya skalanya sama dengan saat training. Di materi asli bagian ini tidak ada, dan tanpa itu hasil prediksi bisa tidak akurat.
