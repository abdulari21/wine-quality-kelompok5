# 🍷 Wine Quality Studio — Kelompok 5

Dashboard Streamlit dengan **14 pilihan grafik interaktif**, penyaringan kategori kualitas, eksplorasi dataset, unduh CSV, serta **contoh klasifikasi Random Forest** dengan evaluasi data uji.

## Isi proyek

- `app.py` — aplikasi utama Streamlit
- `wineQualityReds.csv` — data Wine Quality Reds (1.599 baris)
- `requirements.txt` — paket Python untuk deployment

Kolom indeks tak bernama yang terbawa dari dataset asli dibuang saat pembacaan. Data asli memiliki 11 atribut fisikokimia dan label `quality` (ditambah satu kolom indeks pada file sumber).

## Jalankan secara lokal

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Memperbarui website yang sudah online

1. Buka repository GitHub yang digunakan untuk aplikasi Streamlit Anda.
2. Unggah **ketiga file** `app.py`, `wineQualityReds.csv`, dan `requirements.txt` dari ZIP ke **root** repository melalui **Add file → Upload files**. Sertakan `README.md` untuk dokumentasi.
3. GitHub akan menandai file lama sebagai pembaruan. Pilih **Commit changes** pada branch `main`.
4. Streamlit Community Cloud biasanya otomatis membangun ulang aplikasi setelah perubahan GitHub. Jika perlu, buka **Manage app → Reboot app**.
5. **Jangan** mengganti lokasi `app.py` dan **jangan** menghapus repository lama agar link publik tetap sama.

## Catatan teknis

- Model klasifikasi memakai `RandomForestClassifier` dengan 150 pohon, `min_samples_leaf=2`, serta split 80/20 terstratifikasi (`random_state=42`).
- Seluruh dataset digunakan untuk pelatihan dan pengujian, sementara filter sidebar hanya mengubah eksplorasi grafik dan tabel.
- Ini merupakan aplikasi **pendidikan/demonstrasi**, bukan sistem penilaian kualitas wine untuk keputusan profesional.
