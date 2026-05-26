import streamlit as st
import joblib
import numpy as np

# =====================================================
# LOAD MODEL
# =====================================================
model = joblib.load("stunting_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

# =====================================================
# TITLE
# =====================================================
st.title("AI Stunting Detection")
st.write("Prediksi stunting berdasarkan umur, tinggi, dan jenis kelamin")

# =====================================================
# INPUT
# =====================================================
umur = st.number_input(
    "Umur (bulan)",
    min_value=0,
    max_value=60,
    value=24
)

tinggi = st.number_input(
    "Tinggi badan (cm)",
    min_value=30.0,
    max_value=150.0,
    value=80.0
)

sex = st.selectbox(
    "Jenis Kelamin",
    ["Perempuan", "Laki-laki"]
)

# =====================================================
# KONVERSI SEX
# =====================================================
sex_num = 0 if sex == "Perempuan" else 1

# =====================================================
# PREDIKSI
# =====================================================
if st.button("Prediksi"):

    # Data input
    data = np.array([[umur, tinggi, sex_num]])

    # Normalisasi
    data_scaled = scaler.transform(data)

    # Prediksi
    hasil = model.predict(data_scaled)

    # Decode label
    label = encoder.inverse_transform(hasil)

    # Output
    st.success(f"Hasil Prediksi: {label[0]}")