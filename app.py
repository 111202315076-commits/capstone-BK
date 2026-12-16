import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Retur E-Commerce",
    page_icon="📦",
    layout="wide"
)

# Load artefak model dengan caching biar ringan
@st.cache_resource
def load_artefak():
    return joblib.load('model_retur_ecommerce.joblib')

artefak = load_artefak()
pipeline = artefak['pipeline']
fitur_numerik = artefak['fitur_numerik']
fitur_kategorikal = artefak['fitur_kategorikal']
kategori_opsi = artefak['kategori_opsi']
numerik_median = artefak['numerik_median']
nama_model = artefak['nama_model']

# Header Aplikasi
st.title("📦 Sistem Prediksi Pengajuan Retur Pesanan E-Commerce")
st.markdown(
    f"Aplikasi ini memprediksi potensi pengajuan retur oleh pelanggan berdasarkan karakteristik pesanan, "
    f"pengiriman, dan riwayat interaksi pelanggan menggunakan model **{nama_model}**."
)
st.divider()

# Form Input Pengguna
st.subheader("📝 Masukkan Detail Pesanan")

with st.form("form_prediksi_retur"):
    input_data = {}
    
    col1, col2, col3 = st.columns(3)
    
    # Render input untuk fitur numerik
    with col1:
        st.markdown("**Data Kuantitatif & Waktu**")
        for col in fitur_numerik[:len(fitur_numerik)//2 + 1]:
            label_bersih = col.replace("_", " ").title()
            val_default = numerik_median[col]
            input_data[col] = st.number_input(
                label=label_bersih,
                value=float(val_default),
                step=1.0 if val_default.is_integer() else 0.1
            )
            
    with col2:
        st.markdown("**Metrik Pelanggan & Layanan**")
        for col in fitur_numerik[len(fitur_numerik)//2 + 1:]:
            label_bersih = col.replace("_", " ").title()
            val_default = numerik_median[col]
            input_data[col] = st.number_input(
                label=label_bersih,
                value=float(val_default),
                step=1.0 if val_default.is_integer() else 0.1
            )

    # Render dropdown untuk fitur kategorikal
    with col3:
        st.markdown("**Kategori & Metode Pengiriman**")
        for col in fitur_kategorikal:
            label_bersih = col.replace("_", " ").title()
            opsi = kategori_opsi[col]
            input_data[col] = st.selectbox(label=label_bersih, options=opsi)

    submit_btn = st.form_submit_button("🔍 Prediksi Status Retur", use_container_width=True)

# Proses Prediksi
if submit_btn:
    df_input = pd.DataFrame([input_data])
    
    # Pastikan urutan kolom sama persis dengan saat training
    urutan_kolom = fitur_numerik + fitur_kategorikal
    df_input = df_input[urutan_kolom]
    
    prediksi = pipeline.predict(df_input)[0]
    probabilitas = pipeline.predict_proba(df_input)[0]
    
    st.divider()
    st.subheader("📊 Hasil Analisis Prediksi")
    
    res_col1, res_col2 = st.columns([2, 1])
    
    with res_col1:
        if prediksi == 1:
            st.error("⚠️ **BERPOTENSI DIRETUR (Return Requested = 1)**")
            st.write(
                "Pesanan ini memiliki indikasi kuat akan diajukan retur oleh pelanggan. "
                "Disarankan tim operasional melakukan pengecekan kualitas (*quality control*) ekstra sebelum pengiriman."
            )
        else:
            st.success("✅ **AMAN / TIDAK DIRETUR (Return Requested = 0)**")
            st.write(
                "Pesanan ini diprediksi berjalan lancar tanpa pengajuan retur dari pelanggan."
            )
            
    with res_col2:
        st.metric(
            label="Probabilitas Retur",
            value=f"{probabilitas[1]*100:.1f}%"
        )
        st.progress(float(probabilitas[1]))

# Informasi Tambahan di Sidebar
with st.sidebar:
    st.header("Tentang Proyek")
    st.info(
        "Capstone Project Bimbingan Karir Data Science.\n\n"
        "**Alur Pemrosesan:**\n"
        "1. Pembersihan tipe data & anomali\n"
        "2. Pencegahan *data leakage* (`return_reason` dihapus)\n"
        "3. `StandardScaler` & `OneHotEncoder`\n"
        "4. Penanganan *imbalance* via `SMOTE`\n"
        f"5. Klasifikasi dengan **{nama_model}**"
    )