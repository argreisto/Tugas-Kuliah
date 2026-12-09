# Klasifikasi Gambar Kucing dan Anjing

Ini adalah latihan membuat model klasifikasi gambar dengan TensorFlow dan Keras. Modelnya dibuat untuk menebak apakah sebuah foto berisi kucing (cat) atau anjing (dog). Latihan ini mengikuti materi pengenalan TensorFlow yang diberikan di kelas Machine Learning, dengan dataset yang diganti ke cats and dogs dari Kaggle, lalu ditambah beberapa eksplorasi supaya pemahamannya lebih lengkap.

## Dataset

Dataset yang dipakai adalah Cats-vs-Dogs dari Kaggle, berisi puluhan ribu gambar kucing dan anjing.

Link dataset: https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset

Untuk mengunduhnya, buka link di atas, login ke akun Kaggle, lalu klik Download. File yang terunduh biasanya bernama archive.zip. Ini halaman dataset biasa, jadi tidak perlu join competition. File zip tidak ikut disimpan di repository karena ukurannya besar.

## Isi notebook

Notebook dimulai dari cek versi TensorFlow, lalu menyiapkan dataset dari file zip. Gambar kucing dan anjing dikelompokkan ke folder cats dan dogs, file gambar yang rusak dibuang, lalu dibagi menjadi data latih dan data validasi dengan perbandingan 80 banding 20. Secara default dipakai 4.000 gambar per kelas supaya tidak terlalu lama, dan jumlahnya bisa diubah lewat variabel JUMLAH_PER_KELAS.

Setelah itu dataset dieksplorasi, dilakukan augmentasi dengan ImageDataGenerator, lalu dibuat model CNN dengan empat lapis Conv2D dan MaxPooling2D. Model dilatih dengan loss binary_crossentropy dan optimizer Adam selama 20 epoch. Di luar materi, ada visualisasi hasil augmentasi, perhitungan manual jumlah parameter, visualisasi feature map, grafik akurasi dan loss, confusion matrix, classification report, daftar gambar yang salah diprediksi, eksperimen empat variasi model, dan penyimpanan model ke format .keras dan .tflite. Di bagian akhir ada sel untuk menguji model dengan foto sendiri.

## Cara menjalankan

Buka Google Colab, upload file notebook (.ipynb) dari repository ini, lalu upload juga file archive.zip lewat ikon folder di sebelah kiri, atau simpan di Google Drive. Di sel kedua notebook, sesuaikan ZIP_PATH dengan lokasi file zip tersebut. Ganti runtime ke GPU lewat Runtime, Change runtime type, lalu pilih T4 GPU, kemudian pilih Runtime dan Run all.

Sel pengujian foto di bagian akhir memakai fungsi upload milik Colab, jadi tidak jalan kalau notebook dijalankan di komputer sendiri.

## Catatan

Datanya cukup banyak, jadi training dan eksperimen membutuhkan waktu yang cukup lama, terutama kalau tidak memakai GPU. Jumlah epoch untuk eksperimen bisa diubah lewat variabel EXP_EPOCHS. Hasil akurasi bisa berbeda di setiap kali dijalankan karena ada faktor acak. Pada kode prediksi gambar, nilai piksel dibagi 255 supaya skalanya sama dengan saat training. Di materi asli bagian ini tidak ada, dan tanpa itu hasil prediksi bisa tidak akurat.
