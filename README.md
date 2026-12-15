# Deployment Model Machine Learning

Project ini menjalankan tiga model sesuai pembagian dataset:

1. **Regresi Linear** — `harga_rumah.csv`, target `harga_juta`.
2. **K-Nearest Neighbors (KNN)** — `iris.csv`, target `Species`.
3. **Gaussian Naive Bayes** — `balance_scale.csv`, target `Class`.

## Struktur folder

```text
project/
├── .gitignore
├── README.md
├── app.py
├── balance_scale.csv
├── concrete.csv
├── harga_rumah.csv
├── iris.csv
├── requirements.txt
├── knn.py
├── naive_bayes.py
├── regressi.py
├── styles.css
├── utils.py
└── streamlit_app.py
```

## Menjalankan di komputer lokal (Windows)

Buka terminal VS Code pada folder project, lalu jalankan:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Jika perintah aktivasi PowerShell diblokir, gunakan Command Prompt atau jalankan:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

Aplikasi akan terbuka pada alamat lokal yang ditampilkan terminal (biasanya `http://localhost:8501`).

## Deploy ke Streamlit Community Cloud

1. Upload seluruh isi folder project ke satu repository GitHub.
2. Pastikan semua CSV berada sejajar dengan `app.py` (bukan di dalam subfolder).
3. Buka https://share.streamlit.io/ dan login dengan GitHub.
4. Pilih **New app**, lalu pilih repository dan branch.
5. Isi **Main file path** dengan `app.py`.
6. Klik **Deploy**.

Jangan hanya meng-upload `app.py`; file CSV,file `.py` dan `requirements.txt` juga wajib ada di repository.

## Catatan model

- Regresi menggunakan Linear Regression dan menampilkan MAE, RMSE, serta R².
- KNN menggunakan StandardScaler di dalam Pipeline agar scaling hanya dipelajari dari data training.
- Naive Bayes menggunakan GaussianNB dan StandardScaler.
- Pemisahan data menggunakan `train_test_split` dengan `random_state=42`; klasifikasi memakai stratifikasi kelas.
# machine-learning_Regresi-KNN-NB
