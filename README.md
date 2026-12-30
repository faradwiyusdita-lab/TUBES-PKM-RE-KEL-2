# Web Analisis Produksi Padi Lampung

Aplikasi Streamlit untuk analisis produksi padi Provinsi Lampung menggunakan regresi linear berganda (OLS), berdasarkan notebook `LINIER_BERGANDA.ipynb`.

## Fitur
- Pilih tahun 2023, 2024, atau 2025.
- Data kabupaten/kota, statistik deskriptif, dan unduh CSV.
- Model OLS dengan variabel curah hujan dan luas panen.
- Metrik MAE, RMSE, MAPE, R-squared, dan adjusted R-squared.
- Grafik produksi aktual vs prediksi serta scatter plot.
- Simulasi prediksi berdasarkan input curah hujan dan luas panen.
- Peta choropleth jika pengguna mengunggah GeoJSON batas kabupaten/kota Lampung.

## Menjalankan di komputer
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy menggunakan GitHub + Streamlit Community Cloud
1. Buat repository baru di GitHub, misalnya `analisis-padi-lampung`.
2. Unggah `app.py`, `requirements.txt`, dan `README.md` ke repository.
3. Buka https://share.streamlit.io/ lalu masuk menggunakan akun GitHub.
4. Pilih **Create app**, pilih repository, branch `main`, dan file utama `app.py`.
5. Tekan **Deploy**. Streamlit akan memasang dependensi dari `requirements.txt`.
6. Setelah deploy, aplikasi dapat dibuka melalui URL Streamlit yang diberikan.

## Peta GeoJSON
Peta membutuhkan GeoJSON batas administrasi kabupaten/kota Provinsi Lampung. Unggah file `.geojson` atau `.json` pada tab **Peta sebaran**. Pilih properti yang berisi nama kabupaten/kota. Nama wilayah di file harus dapat dicocokkan dengan nama pada dataset.

## Catatan metodologis
Metrik MAE, RMSE, dan MAPE pada aplikasi dihitung terhadap data yang sama dengan data pembentukan model (evaluasi in-sample), mengikuti alur notebook asal. Metrik ini bukan estimasi performa pada data uji independen. Model tiap tahun dibangun secara terpisah.
