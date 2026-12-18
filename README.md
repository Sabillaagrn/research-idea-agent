# 💡 Research Idea Exploration Agent — UAS NLP

Agen NLP yang membantu mahasiswa **menemukan ide penelitian** dari minat kasar, memetakan sub-topik
dan *research gap* dari paper arXiv terbaru, lalu memberi **bidang penelitian**, **kata kunci**, dan
**5 paper referensi** untuk setiap ide.

## Isi folder
| File | Fungsi |
|---|---|
| `UAS_Research_Idea_Agent.ipynb` | Notebook utama: EDA, TF-IDF+LR vs Word2Vec+BiLSTM, demo agen, export artefak |
| `agent_core.py` | Logika agen (dipakai notebook & Streamlit). Notebook juga menulis ulang file ini |
| `app.py` | Aplikasi demo Streamlit (tab **Cari Ide**, **Analisis Ide**, **Cara Kerja**) |
| `requirements.txt` | Contoh saja. Pakai versi yang dibuat notebook (Bagian 10), karena versinya mengikuti Colab |

## Langkah 1 — Jalankan notebook di Colab
1. Upload notebook ke Colab. *Runtime → Change runtime type → T4 GPU* (agar BiLSTM cepat; CPU juga bisa, hanya lebih lama).
2. Buat Gemini API key gratis di <https://aistudio.google.com/apikey>.
   Di Colab: ikon 🔑 **Secrets** → *Add new secret* → nama `GEMINI_API_KEY` → aktifkan *Notebook access*.
3. *Runtime → Run all*. Di akhir, `streamlit_artifacts.zip` otomatis terunduh.

## Langkah 2 — Deploy ke Streamlit Community Cloud
1. Buat repo GitHub baru, lalu masukkan:
   - `app.py`
   - isi `streamlit_artifacts.zip`: folder `artifacts/`, `agent_core.py`, `requirements.txt`, `model_comparison.png`
2. Buka <https://share.streamlit.io> → **Create app** → pilih repo, branch, file `app.py`.
3. **Advanced settings**:
   - *Python version*: samakan dengan Colab (cek dengan `!python --version`).
   - *Secrets*: `GEMINI_API_KEY = "isi_key_kamu"`
4. Deploy. Tanpa secret pun aplikasi tetap jalan; pengguna bisa mengisi key di sidebar,
   atau agen memakai mode fallback (input bahasa Inggris, ide disusun ekstraktif dari gap).

> Jika model terbaik di notebook adalah **BiLSTM**, `requirements.txt` hasil notebook otomatis memuat
> `tensorflow-cpu`. Build pertama jadi lebih lama, tapi itu normal.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Skenario demo presentasi (±10 menit)
| Menit | Isi |
|---|---|
| 0–1 | Masalah: mahasiswa bingung menentukan topik skripsi → tujuan agen |
| 1–3 | Arsitektur agen (diagram di notebook Bagian 1) & dataset |
| 3–5 | Perbandingan TF-IDF+LR vs Word2Vec+BiLSTM (tabel + confusion matrix Bagian 7), alasan memilih model |
| 5–8 | **Demo live tab Cari Ide**: input *"deteksi hoaks pada berita berbahasa Indonesia"* → peta sub-topik, gap, 3 ide, referensi |
| 8–9 | **Demo tab Analisis Ide**: ide sendiri → bidang, top-3, kata kunci, 5 paper, masukan agen |
| 9–10 | Kesimpulan, keterbatasan, pengembangan |

Tips: jalankan demo sekali sebelum presentasi. Hasilnya di-cache 1 jam, jadi saat presentasi muncul instan
walaupun arXiv/Gemini sedang lambat.
