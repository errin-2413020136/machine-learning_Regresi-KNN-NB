from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent


def load_css(filename: str = "styles.css") -> None:
    css_path = BASE_DIR / filename
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data
def load_dataset(filename: str) -> pd.DataFrame:
    file_path = BASE_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File {filename} tidak ditemukan di folder project.")
    return pd.read_csv(file_path)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="studio-hero">
            <div class="studio-badge">{badge}</div>
            <div class="studio-title">{title}</div>
            <p class="studio-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_tab(df: pd.DataFrame, target: str) -> None:
    missing_total = int(df.isnull().sum().sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", f"{len(df):,}")
    c2.metric("Jumlah Fitur", len(df.columns) - 1)
    c3.metric("Kolom Target", target)
    c4.metric("Nilai Kosong", f"{missing_total:,}")

    st.markdown("#### Pratinjau Dataset")
    st.dataframe(df.head(15), use_container_width=True)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("#### Ringkasan Statistik")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
    with col_right:
        st.markdown("#### Struktur & Nilai Kosong")
        info_df = pd.DataFrame({
            "Tipe Data": df.dtypes.astype(str),
            "Nilai Kosong": df.isnull().sum(),
            "Nilai Unik": df.nunique(),
        })
        st.dataframe(info_df, use_container_width=True)