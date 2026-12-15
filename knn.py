import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import load_dataset, render_dataset_tab, render_hero


def show_knn_page(test_size: float, k_neighbors: int = 5) -> None:
    df = load_dataset("iris.csv")
    target = "Species"
    features = [c for c in df.columns if c != target]

    render_hero(
        badge="Klasifikasi • K-Nearest Neighbors",
        title="KNN — Klasifikasi Bunga Iris",
        subtitle="Mengklasifikasikan spesies bunga Iris menggunakan K-Nearest Neighbors dengan StandardScaler Pipeline.",
    )

    if df[features + [target]].isnull().any().any():
        st.error("Dataset memiliki nilai kosong. Bersihkan data terlebih dahulu.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[target],
        test_size=test_size,
        random_state=0,
        stratify=df[target],
    )

    k_max = max(1, min(20, len(X_train)))
    k = min(k_neighbors, k_max)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])
    model_name = f"K-Nearest Neighbors (K={k})"

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    tab_eval, tab_predict, tab_data, tab_compare = st.tabs([
        "Evaluasi Model",
        "Prediksi Interaktif",
        "Dataset & Statistik",
        "Aktual vs Prediksi",
    ])

    with tab_eval:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Akurasi", f"{accuracy * 100:.2f}%")
        m2.metric("Data Training", f"{len(X_train):,}")
        m3.metric("Data Testing", f"{len(y_test):,}")
        m4.metric("Jumlah Kelas", df[target].nunique())

        labels = sorted(df[target].astype(str).unique())
        cm = confusion_matrix(y_test.astype(str), predictions.astype(str), labels=labels)
        cm_df = pd.DataFrame(
            cm,
            index=[f"Aktual: {x}" for x in labels],
            columns=[f"Prediksi: {x}" for x in labels],
        )

        col_cm, col_dist = st.columns([3, 2])
        with col_cm:
            st.markdown("#### Confusion Matrix")
            st.dataframe(cm_df, use_container_width=True)
        with col_dist:
            st.markdown("#### Distribusi Kelas Dataset")
            st.bar_chart(df[target].value_counts().rename("Jumlah"), use_container_width=True)

        st.markdown("#### Classification Report")
        report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    with tab_predict:
        st.markdown(f"#### Masukkan Nilai Fitur ({model_name})")
        defaults = df[features].median(numeric_only=True)
        values = {}
        cols = st.columns(2)
        for i, feature in enumerate(features):
            col_min = float(df[feature].min())
            col_max = float(df[feature].max())
            values[feature] = cols[i % 2].number_input(
                feature.replace("_", " ").title(),
                value=float(defaults[feature]),
                help=f"Rentang data historis: {col_min:g} – {col_max:g}",
                key=f"knn_input_{feature}",
            )

        if st.button(f"Prediksi dengan {model_name}", type="primary", use_container_width=True, key="knn_predict"):
            input_df = pd.DataFrame([values], columns=features)
            result = model.predict(input_df)[0]
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">Hasil Prediksi Kelas ({model_name})</div>
                    <p class="prediction-value">{result}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            probs = model.predict_proba(input_df)[0]
            prob_df = pd.DataFrame({
                "Kelas": model.classes_,
                "Probabilitas (%)": np.round(probs * 100, 2),
            }).sort_values("Probabilitas (%)", ascending=False)
            st.markdown("#### Probabilitas per Kelas")
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with tab_data:
        render_dataset_tab(df, target)

    with tab_compare:
        st.markdown("#### Perbandingan Hasil Prediksi pada Data Testing")
        actual_series = y_test.reset_index(drop=True)
        pred_series = pd.Series(predictions)
        comparison = pd.DataFrame({
            "Aktual": actual_series,
            "Prediksi": pred_series,
            "Status": np.where(actual_series.astype(str) == pred_series.astype(str), "✅ Tepat", "❌ Meleset"),
        })
        st.dataframe(comparison, use_container_width=True)