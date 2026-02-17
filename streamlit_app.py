import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Belajar Klasifikasi Prediksi Penyakit jantung ",
    page_icon="🧠",
    layout="centered",
)

# load ini untuk memanggil model
model = joblib.load("model_klasifikasi_penyakit_jantung.joblib")

st.title(
    "🧠 Belajar Klasifikasi Prediksi Penyakit Jantung Dengan Algoritma Gradient Boosting"
)
st.markdown("Aplikasi machine learning ini akurasi 89%.")

st.divider()

age = st.number_input("Umur", min_value=0, value=30)

sex = st.selectbox("Jenis Kelamin", ["Laki-Laki", "Perempuan"])
sex = "M" if sex == "Laki-Laki" else "F"

ChestPainType = st.selectbox(
    "Tipe Nyeri Dada",
    [
        "TA (Typical Angina)",
        "ATA (Atypical Angina)",
        "NAP (Non-Anginal Pain)",
        "ASY (Asymptomatic)",
    ],
)
if ChestPainType == "TA (Typical Angina)":
    ChestPainType = "TA"
elif ChestPainType == "ATA (Atypical Angina)":
    ChestPainType = "ATA"
elif ChestPainType == "NAP (Non-Anginal Pain)":
    ChestPainType = "NAP"
else:
    ChestPainType = "ASY"


RestingBP = st.number_input(
    "Tekanan Darah Istirahat (mm Hg)",
    min_value=0,
)

Cholesterol = st.number_input(
    "Kolestrol (mm/dl)",
    min_value=0,
)

FastingBS = st.pills(
    "Apakah Gula Darah Puasa > 120 mg/dl", ["Iya", "Tidak"], default="Iya"
)
FastingBS = 1 if FastingBS == "Iya" else 0

RestingECG = st.selectbox(
    "Hasil EKG Istirahat",
    ["Normal", "ST", "LVH"],
    help="""
    - Normal: Normal.
    - ST: Kelainan gelombang ST-T.
    - LVH: Penebalan otot jantung (Kriteria Estes).
    """,
)

col1, col2 = st.columns(2)

with col1:
    MaxHR = st.number_input(
        "Denyut Jantung Maksimum (MaxHR)",
        min_value=60,
        max_value=202,
        value=150,
        help="Detak jantung maksimal yang dicapai saat tes beban (stres).",
    )
    ExerciseAngina = st.selectbox(
        "Exercise-Induced Angina",
        options=["Ya", "Tidak"],
        help="Nyeri dada yang muncul saat beraktivitas fisik",
    )
    ExerciseAngina = "Y" if ExerciseAngina == "Ya" else "N"

with col2:
    Oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Menunjukkan tingkat depresi segmen ST pada grafik EKG, yang sering menjadi indikator penyumbatan arteri koroner.",
    )
    st_slope = st.selectbox(
        "ST Slope",
        options=["Up", "Flat", "Down"],
        help="Arah kemiringan segmen ST saat mencapai puncak latihan.",
    )


# Tombol Prediksi
if st.button("🩺 Cek Hasil Prediksi", use_container_width=True):
    # 1. Menyiapkan data input untuk model
    # Biasanya model membutuhkan data numerik, jadi kita mapping manual
    input_data = pd.DataFrame(
        {
            "Age": [age],
            "Sex": [sex],
            "ChestPainType": [ChestPainType],
            "RestingBP": [RestingBP],
            "Cholesterol": [Cholesterol],
            "FastingBS": [FastingBS],
            "RestingECG": [RestingECG],
            "MaxHR": [MaxHR],
            "ExerciseAngina": [ExerciseAngina],
            "Oldpeak": [Oldpeak],
            "ST_Slope": [st_slope],
        }
    )

    label_mapping = {
        0: "Status: Risiko Rendah (Kondisi Jantung Terjaga & Stabil)",
        1: "Status: Waspada Risiko (Diperlukan Konsultasi & Evaluasi Medis)",
    }

    st.markdown("### 📥 Data Pasien")
    st.dataframe(input_data)

    hasil = model.predict(input_data)[0]
    persentase = model.predict_proba(input_data).max()

    # Ubah hasil ke kalimat
    hasil_kalimat = label_mapping[hasil]

    if hasil == 0:
        st.success(
            f"✅ {hasil_kalimat}\n\nTingkat keyakinan model: {persentase*100:.2f}%"
        )
    else:
        st.error(f"⚠️ {hasil_kalimat}\n\nTingkat keyakinan model: {persentase*100:.2f}%")

    st.snow()

st.divider()
st.caption("Dibuat dengan 🧠 oleh **Akbar Hervansyah**")

st.sidebar.info(
    "Gunakan aplikasi ini hanya sebagai referensi awal. Konsultasikan dengan dokter untuk diagnosa medis."
)
