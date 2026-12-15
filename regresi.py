import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from utils import load_dataset, render_dataset_tab, render_hero


def show_regression_page(test_size: float) -> None:
    df = load_dataset("harga_rumah.csv")
    target = "harga_juta"
    features = [c for c in df.columns if c != target]

    render_hero(
        badge="Regresi • Supervised Learning",
        title="Regresi Linear — Prediksi Harga Rumah",
        subtitle="Memprediksi estimasi harga rumah (dalam juta rupiah) berdasarkan karakteristik properti menggunakan Linear Regression.",
    )

    if df[features + [target]].isnull().any().any():
        st.error("Dataset memiliki nilai kosong. Bersihkan data terlebih dahulu.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[target], test_size=test_size, random_state=0
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    tab_eval, tab_predict, tab_data, tab_compare = st.tabs([
        "Evaluasi Model",
        "Prediksi Interaktif",
        "Dataset & Statistik",
        "Aktual vs Prediksi",
    ])

    with tab_eval:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"{mae:,.2f} jt")
        m2.metric("RMSE", f"{rmse:,.2f} jt")
        m3.metric("R² Score", f"{r2:.4f}")
        m4.metric("Data Testing", f"{len(y_test):,} baris")

        col_chart, col_coef = st.columns([3, 2])
        with col_chart:
            st.markdown("#### Sebaran Harga Aktual vs Prediksi")
            chart_df = pd.DataFrame({
                "Harga Aktual (Juta)": y_test.values,
                "Hasil Prediksi (Juta)": predictions,
            })
            st.scatter_chart(
                chart_df,
                x="Harga Aktual (Juta)",
                y="Hasil Prediksi (Juta)",
                use_container_width=True,
            )

        with col_coef:
            st.markdown("#### Koefisien Fitur")
            coef_df = pd.DataFrame({
                "Fitur": features,
                "Koefisien": np.round(model.coef_, 4),
            }).sort_values(by="Koefisien", key=abs, ascending=False)
            st.dataframe(coef_df, use_container_width=True, hide_index=True)
            st.caption(f"Intercept model: **{model.intercept_:,.4f}**")

    with tab_predict:
        st.markdown("#### Masukkan Karakteristik Rumah")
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
                key=f"house_{feature}",
            )

        if st.button("Prediksi Harga Rumah", type="primary", use_container_width=True):
            result = model.predict(pd.DataFrame([values], columns=features))[0]
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">Perkiraan Harga Rumah</div>
                    <p class="prediction-value">Rp {result:,.2f} juta</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_data:
        render_dataset_tab(df, target)

    with tab_compare:
        st.markdown("#### Perbandingan Data Aktual & Prediksi (Testing)")
        result_df = pd.DataFrame({
            "Harga Aktual (Juta)": np.round(y_test.values, 2),
            "Hasil Prediksi (Juta)": np.round(predictions, 2),
            "Selisih Error (Juta)": np.round(y_test.values - predictions, 2),
        })
        st.dataframe(result_df, use_container_width=True)