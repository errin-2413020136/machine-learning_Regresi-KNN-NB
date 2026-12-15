import streamlit as st

from knn import show_knn_page
from naive_bayes import show_naive_bayes_page
from regresi import show_regression_page
from utils import load_css

st.set_page_config(
    page_title="ML Model Studio",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css("styles.css")

with st.sidebar:
    st.markdown("## 🧪 ML Model Studio")
    st.caption("Workspace interaktif untuk pelatihan, evaluasi, dan prediksi model Machine Learning.")

    menu = st.radio(
        "Pilih Model",
        [
            "🏠 Regresi — Harga Rumah",
            "🌸 KNN — Iris",
            "⚖️ Naive Bayes — Balance Scale",
        ],
    )

    st.markdown("### ⚙️ Konfigurasi Training")
    test_size = st.slider("Persentase Data Testing (%)", 10, 40, 20, 5) / 100

    k_neighbors = 5
    if menu == "🌸 KNN — Iris":
        k_neighbors = st.slider("Jumlah Tetangga (K)", 1, 20, 5, 1)

    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Pipeline Aktif</strong><br/>
            • Split data: <code>random_state=0</code><br/>
            • Scaling: <code>StandardScaler</code> (KNN & NB)<br/>
            • Mode: Evaluasi & Prediksi Real-time
        </div>
        """,
        unsafe_allow_html=True,
    )

try:
    if menu == "🏠 Regresi — Harga Rumah":
        show_regression_page(test_size=test_size)
    elif menu == "🌸 KNN — Iris":
        show_knn_page(test_size=test_size, k_neighbors=k_neighbors)
    else:
        show_naive_bayes_page(test_size=test_size)
except FileNotFoundError as error:
    st.error(str(error))
except Exception as error:
    st.error(f"Terjadi kesalahan saat menjalankan aplikasi: {error}")
    st.info("Periksa kembali format CSV, nama kolom, dan instalasi library pada requirements.txt.")