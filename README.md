# Pembaca Nota OCR (Tugas Besar PCD)

Web MVP: unggah/foto nota belanja -> sistem mengekstrak **toko, tanggal, daftar barang, total** -> bisa diedit -> unduh CSV.
Satu proyek, dua luaran: **artikel** (eksperimen di `eval/`) dan **produk** (web `app.py`).

## Menjalankan
```bash
sudo apt install tesseract-ocr tesseract-ocr-ind     # Windows: pasang Tesseract + data bahasa Indonesia
pip install -r requirements.txt
python app.py                                         # buka http://localhost:5000
```

## Struktur
| File | Fungsi |
|---|---|
| `ocr_engine.py` | pra-pemrosesan citra (OpenCV), OCR (Tesseract ind+eng), parser nota |
| `app.py`, `templates/index.html` | web Flask: upload/kamera, hasil, perbandingan baseline, tahapan citra, ekspor CSV |
| `eval/make_synthetic.py` | membuat nota sintetis + ground truth (untuk uji cepat saja) |
| `eval/evaluate.py` | CER, WER, akurasi tanggal/total, waktu: baseline vs usulan + ablasi |

## Pipeline usulan (materi bab Metode)
1. **Crop perspektif**: deteksi kertas nota (Otsu + kontur terbesar) lalu `warpPerspective`; membuang latar dan meluruskan nota.
2. **Grayscale + resize** (lebar ~1000 px, pembesaran maks 2x).
3. **Pemerataan pencahayaan**: bagi citra dengan estimasi latar (morphological closing + median blur) untuk membuang bayangan.
4. **Deskew** residual (minAreaRect) bila sudut > 0,3 derajat.
5. Tesseract `--oem 1 --psm 6 -l ind+eng`, lalu parser aturan (regex) untuk toko/tanggal/item/total.

**Baseline**: grayscale langsung ke Tesseract.

## Hasil uji awal (12 nota SINTETIS, bukan data nyata)
| Metode | CER | WER | Tanggal benar | Total benar |
|---|---|---|---|---|
| Baseline | 0,024 | 0,103 | 91,7% | 91,7% |
| **Usulan** | **0,005** | **0,029** | 100% | 100% |
| Usulan + denoise | 0,007 | 0,034 | 100% | 100% |
| Usulan + binarisasi adaptif | 0,119 | 0,332 | 83,3% | 66,7% |

Temuan ablasi: denoise tidak menambah manfaat, binarisasi adaptif justru merusak huruf (Tesseract sudah punya binarisasi sendiri).
Akurasi item tepat (nama+qty+harga): 43/51. Kesalahan tersisa murni salah baca OCR ("1kg" jadi "ikg", "36.000" jadi "36.600").

## PENTING sebelum jadi artikel
Angka di atas dari data sintetis berfont tunggal, jadi **tidak boleh dilaporkan sebagai hasil artikel**. Yang perlu dilakukan tim:
1. Kumpulkan **foto nota asli** (min. 100-200; Anda sendiri, teman, UMKM Lampung) atau pakai dataset publik **SROIE** / **CORD**. Izin atau anonimkan data pribadi (rubrik: Orisinalitas dan etika).
2. Beri anotasi: simpan `X.jpg` + `X.json` (`teks`, `tanggal`, `total`) di satu folder, lalu `python eval/evaluate.py folder_anda`.
3. Kebaruan untuk kelompok (rubrik wajib): bandingkan beberapa metode, misalnya tambah **EasyOCR / PaddleOCR** sebagai pembanding mesin OCR, atau usulkan modifikasi pra-pemrosesan (mis. Sauvola, CLAHE). Parser berbasis aturan juga bisa dibandingkan dengan parser berbasis model.
4. Tulis analisis kegagalan (nota kusut, tulisan tangan, thermal pudar, miring ekstrem).
5. Uji ke 5+ calon pengguna (rubrik antarmuka) dan catat umpan baliknya.
