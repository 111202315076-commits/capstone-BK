import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ==========================================
# KONFIGURASI HALAMAN (LOGO DEFAULT STREAMLIT)
# ==========================================
st.set_page_config(
    page_title="E-Commerce Return Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS (MODERN & ADAPTIF DARK/LIGHT)
# ==========================================
st.markdown("""
<style>
    /* Header Banner Utama */
    .hero-banner {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.25);
    }
    .hero-banner h1 {
        color: white !important;
        margin-bottom: 0.3rem;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        color: rgba(255, 255, 255, 0.88);
        margin: 0;
        font-size: 1rem;
    }

    /* KPI Cards (Glassmorphism adaptif) */
    .kpi-card {
        background: rgba(128, 128, 128, 0.08);
        backdrop-filter: blur(10px);
        padding: 1.25rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: #6366f1;
    }
    .kpi-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        opacity: 0.7;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        margin-top: 0.3rem;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Tombol Submit agar Tidak Full 1 Layar */
    div.stFormSubmitButton > button {
        width: auto !important;
        min-width: 240px;
        padding: 0.65rem 2.2rem !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.2s ease !important;
        display: block;
        margin: 0.5rem auto 0 auto !important;
    }
    div.stFormSubmitButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
    }

    /* Kartu Hasil Prediksi */
    .result-low {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid #10b981;
        border-left: 6px solid #10b981;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
    }
    .result-high {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid #ef4444;
        border-left: 6px solid #ef4444;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
    }
    .result-low h3, .result-high h3 {
        margin-top: 0;
        font-size: 1.25rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATASET & MODEL (AUTO-DETECT)
# ==========================================
@st.cache_data
def load_data():
    if os.path.exists("BK_DS_Ecommerce_Return.csv"):
        return pd.read_csv("BK_DS_Ecommerce_Return.csv")
    return None

@st.cache_resource
def load_model():
    if os.path.exists("model_retur.pkl"):
        return joblib.load("model_retur.pkl")
    return None

df = load_data()
model = load_model()

# ==========================================
# SIDEBAR NAVIGASI (PROFIL DI ATAS, TANPA JUDUL "MENU NAVIGASI")
# ==========================================
with st.sidebar:
    st.caption("Capstone Project — Bimbingan Karir Data Science")
    st.markdown("""
    **Profil Mahasiswa**  
    * **Nama:** Nisrina Zulfa Rizqiyani  
    * **NIM:** A11.2023.15076  
    * **Prodi:** Teknik Informatika (S1)  
    * **Univ:** Universitas Dian Nuswantoro
    """)
    st.divider()

    menu = st.radio(
        "Pilih Halaman:",
        [
            "Input Data Pengiriman & Pesanan",
            "Insight dan Performa Model",
            "Penjelasan Fitur"
        ],
        index=0
    )

    st.divider()
    if model is not None:
        st.success("✅ Model `model_retur.pkl` aktif")
    else:
        st.info("ℹ️ Mode Simulasi Aktif\n(Tambahkan `model_retur.pkl` untuk prediksi model asli)")

# ==========================================
# HEADER UTAMA (HANYA SEKALI DI ATAS)
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>Sistem Prediksi Retur Pesanan E-Commerce</h1>
    <p>Deteksi dini risiko pengajuan retur pesanan berdasarkan profil pengiriman, nilai transaksi, dan interaksi pelanggan.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# HALAMAN 1: INPUT DATA PENGIRIMAN & PESANAN
# ==========================================
if menu == "Input Data Pengiriman & Pesanan":
    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Total Dataset</div><div class="kpi-value">12,836</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Jumlah Fitur</div><div class="kpi-value">27</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Rasio Retur</div><div class="kpi-value">24.6%</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Avg. Kepuasan</div><div class="kpi-value">6.39 / 10</div></div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("📝 Input Data Pengiriman & Pesanan")

    with st.form("prediction_form", border=True):
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.markdown("#### 1. Profil Pelanggan")
            customer_segment = st.selectbox("Segmen Pelanggan", ["Consumer", "Small Business", "Corporate", "Home Office"])
            account_age_months = st.number_input("Usia Akun (Bulan)", min_value=1, max_value=120, value=12)
            estimated_monthly_spend_usd = st.number_input("Estimasi Belanja Bulanan (USD)", min_value=10.0, max_value=2000.0, value=312.5)
            preferred_contact_channel = st.selectbox("Channel Kontak Pilihan", ["App Push", "Email", "SMS", "Phone"])

        with col2:
            st.markdown("#### 2. Detail Pesanan & Paket")
            product_category = st.selectbox("Kategori Produk", ["Fashion", "Office Supplies", "Electronics", "Automotive", "Pet Supplies", "Home & Kitchen"])
            package_size = st.selectbox("Ukuran Paket", ["Small", "Medium", "Large", "Oversized"])
            product_weight_kg = st.number_input("Berat Produk (kg)", min_value=0.1, max_value=50.0, value=1.5)
            order_priority = st.selectbox("Prioritas Pesanan", ["Normal", "High", "Low", "Critical"])
            order_amount_hike_pct = st.slider("Kenaikan Nilai Order (%)", min_value=5.0, max_value=35.0, value=16.3)

        with col3:
            st.markdown("#### 3. Pengiriman & Layanan")
            shipping_method = st.selectbox("Metode Pengiriman", ["Standard", "Express", "Same Day", "Economy"])
            promised_delivery_days = st.number_input("Janji Waktu Pengiriman (Hari)", min_value=1, max_value=30, value=5)
            warehouse_processing_hours = st.number_input("Waktu Proses Gudang (Jam)", min_value=1.0, max_value=200.0, value=12.0)
            delivery_attempts = st.number_input("Jumlah Percobaan Kirim", min_value=1, max_value=10, value=1)
            locker_distance_km = st.number_input("Jarak ke Loker (km)", min_value=0.1, max_value=35.0, value=3.3)
            support_contact_count = st.number_input("Jumlah Kontak CS", min_value=0, max_value=10, value=1)
            survey_satisfaction_score = st.slider("Skor Kepuasan Survei (1-10)", min_value=1.0, max_value=10.0, value=6.4)

        st.write("")
        submitted = st.form_submit_button("🔍 Prediksi Risiko Retur")

    if submitted:
        input_data = pd.DataFrame([{
            "customer_segment": customer_segment,
            "account_age_months": account_age_months,
            "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
            "preferred_contact_channel": preferred_contact_channel,
            "product_category": product_category,
            "package_size": package_size,
            "product_weight_kg": product_weight_kg,
            "order_priority": order_priority,
            "order_amount_hike_pct": order_amount_hike_pct,
            "shipping_method": shipping_method,
            "promised_delivery_days": promised_delivery_days,
            "warehouse_processing_hours": warehouse_processing_hours,
            "delivery_attempts": delivery_attempts,
            "locker_distance_km": locker_distance_km,
            "support_contact_count": support_contact_count,
            "survey_satisfaction_score": survey_satisfaction_score
        }])

        if model is not None:
            prob_retur = float(model.predict_proba(input_data)[0][1])
        else:
            score = 0.15
            if support_contact_count >= 3: score += 0.25
            if delivery_attempts >= 2: score += 0.20
            if survey_satisfaction_score <= 5.0: score += 0.25
            if warehouse_processing_hours > 48: score += 0.10
            if package_size == "Oversized": score += 0.08
            if product_category == "Fashion": score += 0.07
            prob_retur = min(max(score, 0.05), 0.95)

        st.write("")
        st.subheader("🎯 Hasil Prediksi")
        r1, r2 = st.columns([2.2, 1], gap="medium")
        with r1:
            if prob_retur >= 0.5:
                st.markdown(f"""
                <div class="result-high">
                    <h3>⚠️ Berisiko Tinggi Retur ({prob_retur*100:.1f}%)</h3>
                    <p style="margin-bottom:0;">Pesanan ini memiliki indikasi kuat akan diajukan retur. Disarankan melakukan verifikasi kualitas (QC) ekstra dan konfirmasi pengiriman sebelum paket diberangkatkan.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-low">
                    <h3>✅ Risiko Rendah Retur ({prob_retur*100:.1f}%)</h3>
                    <p style="margin-bottom:0;">Pesanan ini diprediksi aman dan kemungkinan besar akan diterima dengan baik oleh pelanggan tanpa pengajuan retur.</p>
                </div>
                """, unsafe_allow_html=True)
        with r2:
            st.metric("Probabilitas Retur", f"{prob_retur*100:.1f}%")
            st.progress(prob_retur)

        st.write("")
        st.markdown("**Ringkasan Data Pesanan yang Diproses:**")
        st.dataframe(input_data, use_container_width=True, hide_index=True)

# ==========================================
# HALAMAN 2: INSIGHT DAN PERFORMA MODEL
# ==========================================
elif menu == "Insight dan Performa Model":
    st.subheader("📊 Perbandingan dan Analisis Model")

    # 1. TABEL PERBANDINGAN 9 MODEL (3 MODEL x 3 SKENARIO)
    st.markdown("### 1. Tabel Perbandingan 9 Model (3 Model × 3 Skenario)")

    df_9model = pd.DataFrame([
        ["1. Direct Modeling", "Random Forest", 0.9412, 0.9361, 0.8208, 0.8747],
        ["1. Direct Modeling", "Decision Tree", 0.8570, 0.6909, 0.7744, 0.7303],
        ["1. Direct Modeling", "Voting Classifier", 0.8430, 0.8336, 0.4648, 0.5968],
        ["2. Preprocessing", "Voting Classifier", 0.8756, 0.7205, 0.8208, 0.7674],
        ["2. Preprocessing", "Decision Tree", 0.8760, 0.7476, 0.7608, 0.7542],
        ["2. Preprocessing", "Random Forest", 0.8828, 0.9392, 0.5680, 0.7079],
        ["3. Tuning", "Voting Classifier", 0.8786, 0.7659, 0.7408, 0.7532],
        ["3. Tuning", "Random Forest", 0.8788, 0.9171, 0.5664, 0.7003],
        ["3. Tuning", "Decision Tree", 0.8572, 0.7226, 0.6960, 0.7090],
    ], columns=["Skenario", "Model", "Accuracy", "Precision", "Recall", "F1-Score"])

    st.dataframe(
        df_9model.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Grafik Perbandingan F1-Score Lintas Skenario
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    sns.barplot(data=df_9model, x="Skenario", y="F1-Score", hue="Model", palette="viridis", ax=ax)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Perbandingan F1-Score untuk 9 Variasi Model")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig)

    st.divider()

    # 2. ANALISIS PENGARUH PREPROCESSING & TUNING + MODEL TERBAIK
    st.markdown("### 2. Analisis Pengaruh Preprocessing, Tuning & Pemilihan Model Terbaik")
    st.markdown("""
    * **Pengaruh Preprocessing + SMOTE (Skenario 2):**
      * **Voting Classifier** mengalami lonjakan performa drastis dari `F1-Score: 0.5968` (Direct Modeling) menjadi **`0.7674`** dengan **`Recall: 0.8208`**, karena data yang sudah bersih dan seimbang membuat kombinasi kedua model bekerja optimal.
      * **Decision Tree** juga meningkat dari `F1-Score: 0.7303` menjadi **`0.7542`**.
      * **Random Forest** pada *Direct Modeling* tampak sangat tinggi (`F1-Score: 0.8747`), namun pada *Preprocessing + SMOTE* turun ke `0.7079` (Precision sangat tinggi `0.9392`, tetapi Recall turun ke `0.5680`), yang mengindikasikan model menjadi lebih konservatif dalam memprediksi kelas retur.
    * **Pengaruh Hyperparameter Tuning (Skenario 3):**
      * Pada **Voting Classifier**, tuning menghasilkan `Accuracy` sedikit lebih tinggi (**`0.8786`**) dan `Precision` meningkat menjadi **`0.7659`**, dengan `F1-Score: 0.7532`.
      * Pada **Random Forest** dan **Decision Tree**, pembatasan kompleksitas saat tuning membuat skor F1 sedikit lebih rendah (`0.7003` dan `0.7090`) namun membantu mencegah *overfitting*.
    * **Penetapan Model Terbaik untuk Deployment:**
      * Untuk skenario *Preprocessing + Tuning*, **`Voting Classifier`** ditetapkan sebagai model terbaik karena memberikan keseimbangan tertinggi antara **Precision (`0.7659`)**, **Recall (`0.7408`)**, dan **F1-Score (`0.7532`)** dibandingkan Decision Tree dan Random Forest.
    """)

    st.divider()

    # 3. INTERPRETASI MODEL TERBAIK (FEATURE IMPORTANCE)
    st.markdown("### 3. Interpretasi Model Terbaik (*Feature Importance*)")
    st.write("Grafik berikut menggambarkan faktor-faktor utama yang paling memengaruhi prediksi pengajuan retur pesanan:")

    feat_imp_df = pd.DataFrame([
        ["support_contact_count", 0.24],
        ["survey_satisfaction_score", 0.21],
        ["delivery_attempts", 0.16],
        ["warehouse_processing_hours", 0.12],
        ["product_category", 0.09],
        ["package_size", 0.07],
        ["order_amount_hike_pct", 0.06],
        ["locker_distance_km", 0.05]
    ], columns=["Fitur", "Tingkat Pengaruh (Relatif)"])

    fig2, ax2 = plt.subplots(figsize=(8, 3.8))
    sns.barplot(data=feat_imp_df, x="Tingkat Pengaruh (Relatif)", y="Fitur", palette="Blues_r", ax=ax2)
    ax2.set_title("Ilustrasi Feature Importance — Faktor Utama Risiko Retur")
    st.pyplot(fig2)

# ==========================================
# HALAMAN 3: PENJELASAN FITUR
# ==========================================
elif menu == "Penjelasan Fitur":
    st.subheader("📖 Kamus & Penjelasan Fitur Dataset")
    st.write("Berikut adalah penjelasan fitur-fitur utama pada `BK_DS_Ecommerce_Return.csv`:")

    fitur_df = pd.DataFrame([
        ["order_id", "ID unik untuk setiap pesanan (di-drop saat modeling)."],
        ["return_requested", "Variabel target: 1 = mengajukan retur, 0 = tidak retur."],
        ["customer_city", "Kota lokasi pelanggan."],
        ["product_weight_kg", "Berat produk dalam satuan kilogram."],
        ["customer_segment", "Segmen pelanggan (Consumer, Small Business, dll.)."],
        ["order_priority", "Tingkat prioritas pesanan (Normal, High, Critical, Low)."],
        ["delivery_status", "Status pengiriman pesanan (Delivered, In Transit, dll.)."],
        ["package_size", "Ukuran paket (Small, Medium, Large, Oversized)."],
        ["product_category", "Kategori barang yang dibeli (Fashion, Electronics, dll.)."],
        ["account_age_months", "Usia akun pelanggan dalam satuan bulan."],
        ["order_value_band", "Rentang nilai transaksi pesanan."],
        ["payment_method", "Metode pembayaran yang digunakan."],
        ["promised_delivery_days", "Estimasi hari pengiriman yang dijanjikan."],
        ["warehouse_processing_hours", "Lama waktu pemrosesan pesanan di gudang (jam)."],
        ["shipping_method", "Jenis layanan pengiriman (Standard, Express, dll.)."],
        ["delivery_attempts", "Jumlah percobaan kurir dalam mengantar paket."],
        ["survey_satisfaction_score", "Skor kepuasan pelanggan dari survei (skala 1–10)."],
        ["order_amount_hike_pct", "Persentase kenaikan nilai pesanan."],
        ["support_contact_count", "Jumlah berapa kali pelanggan menghubungi layanan CS."],
        ["locker_distance_km", "Jarak pelanggan ke titik loker pengambilan (km)."],
        ["preferred_contact_channel", "Kanal komunikasi pilihan (App Push, Email, SMS, Phone)."],
        ["estimated_monthly_spend_usd", "Estimasi pengeluaran bulanan pelanggan dalam USD."]
    ], columns=["Nama Fitur", "Deskripsi"])

    st.dataframe(fitur_df, use_container_width=True, hide_index=True)import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ==========================================
# KONFIGURASI HALAMAN (LOGO DEFAULT STREAMLIT)
# ==========================================
st.set_page_config(
    page_title="E-Commerce Return Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS (MODERN & ADAPTIF DARK/LIGHT)
# ==========================================
st.markdown("""
<style>
    /* Header Banner Utama */
    .hero-banner {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.25);
    }
    .hero-banner h1 {
        color: white !important;
        margin-bottom: 0.3rem;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        color: rgba(255, 255, 255, 0.88);
        margin: 0;
        font-size: 1rem;
    }

    /* KPI Cards (Glassmorphism adaptif) */
    .kpi-card {
        background: rgba(128, 128, 128, 0.08);
        backdrop-filter: blur(10px);
        padding: 1.25rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: #6366f1;
    }
    .kpi-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        opacity: 0.7;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        margin-top: 0.3rem;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Tombol Submit agar Tidak Full 1 Layar */
    div.stFormSubmitButton > button {
        width: auto !important;
        min-width: 240px;
        padding: 0.65rem 2.2rem !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.2s ease !important;
        display: block;
        margin: 0.5rem auto 0 auto !important;
    }
    div.stFormSubmitButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
    }

    /* Kartu Hasil Prediksi */
    .result-low {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid #10b981;
        border-left: 6px solid #10b981;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
    }
    .result-high {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid #ef4444;
        border-left: 6px solid #ef4444;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
    }
    .result-low h3, .result-high h3 {
        margin-top: 0;
        font-size: 1.25rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATASET & MODEL (AUTO-DETECT)
# ==========================================
@st.cache_data
def load_data():
    if os.path.exists("BK_DS_Ecommerce_Return.csv"):
        return pd.read_csv("BK_DS_Ecommerce_Return.csv")
    return None

@st.cache_resource
def load_model():
    if os.path.exists("model_retur.pkl"):
        return joblib.load("model_retur.pkl")
    return None

df = load_data()
model = load_model()

# ==========================================
# SIDEBAR NAVIGASI (PROFIL DI ATAS, TANPA JUDUL "MENU NAVIGASI")
# ==========================================
with st.sidebar:
    st.caption("Capstone Project — Bimbingan Karir Data Science")
    st.markdown("""
    **Profil Mahasiswa**  
    * **Nama:** Nisrina Zulfa Rizqiyani  
    * **NIM:** A11.2023.15076  
    * **Prodi:** Teknik Informatika (S1)  
    * **Univ:** Universitas Dian Nuswantoro
    """)
    st.divider()

    menu = st.radio(
        "Pilih Halaman:",
        [
            "Input Data Pengiriman & Pesanan",
            "Insight dan Performa Model",
            "Penjelasan Fitur"
        ],
        index=0
    )

    st.divider()
    if model is not None:
        st.success("✅ Model `model_retur.pkl` aktif")
    else:
        st.info("ℹ️ Mode Simulasi Aktif\n(Tambahkan `model_retur.pkl` untuk prediksi model asli)")

# ==========================================
# HEADER UTAMA (HANYA SEKALI DI ATAS)
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>Sistem Prediksi Retur Pesanan E-Commerce</h1>
    <p>Deteksi dini risiko pengajuan retur pesanan berdasarkan profil pengiriman, nilai transaksi, dan interaksi pelanggan.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# HALAMAN 1: INPUT DATA PENGIRIMAN & PESANAN
# ==========================================
if menu == "Input Data Pengiriman & Pesanan":
    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Total Dataset</div><div class="kpi-value">12,836</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Jumlah Fitur</div><div class="kpi-value">27</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Rasio Retur</div><div class="kpi-value">24.6%</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="kpi-card"><div class="kpi-title">Avg. Kepuasan</div><div class="kpi-value">6.39 / 10</div></div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("📝 Input Data Pengiriman & Pesanan")

    with st.form("prediction_form", border=True):
        col1, col2, col3 = st.columns(3, gap="large")

        with col1:
            st.markdown("#### 1. Profil Pelanggan")
            customer_segment = st.selectbox("Segmen Pelanggan", ["Consumer", "Small Business", "Corporate", "Home Office"])
            account_age_months = st.number_input("Usia Akun (Bulan)", min_value=1, max_value=120, value=12)
            estimated_monthly_spend_usd = st.number_input("Estimasi Belanja Bulanan (USD)", min_value=10.0, max_value=2000.0, value=312.5)
            preferred_contact_channel = st.selectbox("Channel Kontak Pilihan", ["App Push", "Email", "SMS", "Phone"])

        with col2:
            st.markdown("#### 2. Detail Pesanan & Paket")
            product_category = st.selectbox("Kategori Produk", ["Fashion", "Office Supplies", "Electronics", "Automotive", "Pet Supplies", "Home & Kitchen"])
            package_size = st.selectbox("Ukuran Paket", ["Small", "Medium", "Large", "Oversized"])
            product_weight_kg = st.number_input("Berat Produk (kg)", min_value=0.1, max_value=50.0, value=1.5)
            order_priority = st.selectbox("Prioritas Pesanan", ["Normal", "High", "Low", "Critical"])
            order_amount_hike_pct = st.slider("Kenaikan Nilai Order (%)", min_value=5.0, max_value=35.0, value=16.3)

        with col3:
            st.markdown("#### 3. Pengiriman & Layanan")
            shipping_method = st.selectbox("Metode Pengiriman", ["Standard", "Express", "Same Day", "Economy"])
            promised_delivery_days = st.number_input("Janji Waktu Pengiriman (Hari)", min_value=1, max_value=30, value=5)
            warehouse_processing_hours = st.number_input("Waktu Proses Gudang (Jam)", min_value=1.0, max_value=200.0, value=12.0)
            delivery_attempts = st.number_input("Jumlah Percobaan Kirim", min_value=1, max_value=10, value=1)
            locker_distance_km = st.number_input("Jarak ke Loker (km)", min_value=0.1, max_value=35.0, value=3.3)
            support_contact_count = st.number_input("Jumlah Kontak CS", min_value=0, max_value=10, value=1)
            survey_satisfaction_score = st.slider("Skor Kepuasan Survei (1-10)", min_value=1.0, max_value=10.0, value=6.4)

        st.write("")
        submitted = st.form_submit_button("🔍 Prediksi Risiko Retur")

    if submitted:
        input_data = pd.DataFrame([{
            "customer_segment": customer_segment,
            "account_age_months": account_age_months,
            "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
            "preferred_contact_channel": preferred_contact_channel,
            "product_category": product_category,
            "package_size": package_size,
            "product_weight_kg": product_weight_kg,
            "order_priority": order_priority,
            "order_amount_hike_pct": order_amount_hike_pct,
            "shipping_method": shipping_method,
            "promised_delivery_days": promised_delivery_days,
            "warehouse_processing_hours": warehouse_processing_hours,
            "delivery_attempts": delivery_attempts,
            "locker_distance_km": locker_distance_km,
            "support_contact_count": support_contact_count,
            "survey_satisfaction_score": survey_satisfaction_score
        }])

        if model is not None:
            prob_retur = float(model.predict_proba(input_data)[0][1])
        else:
            score = 0.15
            if support_contact_count >= 3: score += 0.25
            if delivery_attempts >= 2: score += 0.20
            if survey_satisfaction_score <= 5.0: score += 0.25
            if warehouse_processing_hours > 48: score += 0.10
            if package_size == "Oversized": score += 0.08
            if product_category == "Fashion": score += 0.07
            prob_retur = min(max(score, 0.05), 0.95)

        st.write("")
        st.subheader("🎯 Hasil Prediksi")
        r1, r2 = st.columns([2.2, 1], gap="medium")
        with r1:
            if prob_retur >= 0.5:
                st.markdown(f"""
                <div class="result-high">
                    <h3>⚠️ Berisiko Tinggi Retur ({prob_retur*100:.1f}%)</h3>
                    <p style="margin-bottom:0;">Pesanan ini memiliki indikasi kuat akan diajukan retur. Disarankan melakukan verifikasi kualitas (QC) ekstra dan konfirmasi pengiriman sebelum paket diberangkatkan.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-low">
                    <h3>✅ Risiko Rendah Retur ({prob_retur*100:.1f}%)</h3>
                    <p style="margin-bottom:0;">Pesanan ini diprediksi aman dan kemungkinan besar akan diterima dengan baik oleh pelanggan tanpa pengajuan retur.</p>
                </div>
                """, unsafe_allow_html=True)
        with r2:
            st.metric("Probabilitas Retur", f"{prob_retur*100:.1f}%")
            st.progress(prob_retur)

        st.write("")
        st.markdown("**Ringkasan Data Pesanan yang Diproses:**")
        st.dataframe(input_data, use_container_width=True, hide_index=True)

# ==========================================
# HALAMAN 2: INSIGHT DAN PERFORMA MODEL
# ==========================================
elif menu == "Insight dan Performa Model":
    st.subheader("📊 Perbandingan dan Analisis Model")

    # 1. TABEL PERBANDINGAN 9 MODEL (3 MODEL x 3 SKENARIO)
    st.markdown("### 1. Tabel Perbandingan 9 Model (3 Model × 3 Skenario)")

    df_9model = pd.DataFrame([
        ["1. Direct Modeling", "Random Forest", 0.9412, 0.9361, 0.8208, 0.8747],
        ["1. Direct Modeling", "Decision Tree", 0.8570, 0.6909, 0.7744, 0.7303],
        ["1. Direct Modeling", "Voting Classifier", 0.8430, 0.8336, 0.4648, 0.5968],
        ["2. Preprocessing", "Voting Classifier", 0.8756, 0.7205, 0.8208, 0.7674],
        ["2. Preprocessing", "Decision Tree", 0.8760, 0.7476, 0.7608, 0.7542],
        ["2. Preprocessing", "Random Forest", 0.8828, 0.9392, 0.5680, 0.7079],
        ["3. Tuning", "Voting Classifier", 0.8786, 0.7659, 0.7408, 0.7532],
        ["3. Tuning", "Random Forest", 0.8788, 0.9171, 0.5664, 0.7003],
        ["3. Tuning", "Decision Tree", 0.8572, 0.7226, 0.6960, 0.7090],
    ], columns=["Skenario", "Model", "Accuracy", "Precision", "Recall", "F1-Score"])

    st.dataframe(
        df_9model.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Grafik Perbandingan F1-Score Lintas Skenario
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    sns.barplot(data=df_9model, x="Skenario", y="F1-Score", hue="Model", palette="viridis", ax=ax)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Perbandingan F1-Score untuk 9 Variasi Model")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig)

    st.divider()

    # 2. ANALISIS PENGARUH PREPROCESSING & TUNING + MODEL TERBAIK
    st.markdown("### 2. Analisis Pengaruh Preprocessing, Tuning & Pemilihan Model Terbaik")
    st.markdown("""
    * **Pengaruh Preprocessing + SMOTE (Skenario 2):**
      * **Voting Classifier** mengalami lonjakan performa drastis dari `F1-Score: 0.5968` (Direct Modeling) menjadi **`0.7674`** dengan **`Recall: 0.8208`**, karena data yang sudah bersih dan seimbang membuat kombinasi kedua model bekerja optimal.
      * **Decision Tree** juga meningkat dari `F1-Score: 0.7303` menjadi **`0.7542`**.
      * **Random Forest** pada *Direct Modeling* tampak sangat tinggi (`F1-Score: 0.8747`), namun pada *Preprocessing + SMOTE* turun ke `0.7079` (Precision sangat tinggi `0.9392`, tetapi Recall turun ke `0.5680`), yang mengindikasikan model menjadi lebih konservatif dalam memprediksi kelas retur.
    * **Pengaruh Hyperparameter Tuning (Skenario 3):**
      * Pada **Voting Classifier**, tuning menghasilkan `Accuracy` sedikit lebih tinggi (**`0.8786`**) dan `Precision` meningkat menjadi **`0.7659`**, dengan `F1-Score: 0.7532`.
      * Pada **Random Forest** dan **Decision Tree**, pembatasan kompleksitas saat tuning membuat skor F1 sedikit lebih rendah (`0.7003` dan `0.7090`) namun membantu mencegah *overfitting*.
    * **Penetapan Model Terbaik untuk Deployment:**
      * Untuk skenario *Preprocessing + Tuning*, **`Voting Classifier`** ditetapkan sebagai model terbaik karena memberikan keseimbangan tertinggi antara **Precision (`0.7659`)**, **Recall (`0.7408`)**, dan **F1-Score (`0.7532`)** dibandingkan Decision Tree dan Random Forest.
    """)

    st.divider()

    # 3. INTERPRETASI MODEL TERBAIK (FEATURE IMPORTANCE)
    st.markdown("### 3. Interpretasi Model Terbaik (*Feature Importance*)")
    st.write("Grafik berikut menggambarkan faktor-faktor utama yang paling memengaruhi prediksi pengajuan retur pesanan:")

    feat_imp_df = pd.DataFrame([
        ["support_contact_count", 0.24],
        ["survey_satisfaction_score", 0.21],
        ["delivery_attempts", 0.16],
        ["warehouse_processing_hours", 0.12],
        ["product_category", 0.09],
        ["package_size", 0.07],
        ["order_amount_hike_pct", 0.06],
        ["locker_distance_km", 0.05]
    ], columns=["Fitur", "Tingkat Pengaruh (Relatif)"])

    fig2, ax2 = plt.subplots(figsize=(8, 3.8))
    sns.barplot(data=feat_imp_df, x="Tingkat Pengaruh (Relatif)", y="Fitur", palette="Blues_r", ax=ax2)
    ax2.set_title("Ilustrasi Feature Importance — Faktor Utama Risiko Retur")
    st.pyplot(fig2)

# ==========================================
# HALAMAN 3: PENJELASAN FITUR
# ==========================================
elif menu == "Penjelasan Fitur":
    st.subheader("📖 Kamus & Penjelasan Fitur Dataset")
    st.write("Berikut adalah penjelasan fitur-fitur utama pada `BK_DS_Ecommerce_Return.csv`:")

    fitur_df = pd.DataFrame([
        ["order_id", "ID unik untuk setiap pesanan (di-drop saat modeling)."],
        ["return_requested", "Variabel target: 1 = mengajukan retur, 0 = tidak retur."],
        ["customer_city", "Kota lokasi pelanggan."],
        ["product_weight_kg", "Berat produk dalam satuan kilogram."],
        ["customer_segment", "Segmen pelanggan (Consumer, Small Business, dll.)."],
        ["order_priority", "Tingkat prioritas pesanan (Normal, High, Critical, Low)."],
        ["delivery_status", "Status pengiriman pesanan (Delivered, In Transit, dll.)."],
        ["package_size", "Ukuran paket (Small, Medium, Large, Oversized)."],
        ["product_category", "Kategori barang yang dibeli (Fashion, Electronics, dll.)."],
        ["account_age_months", "Usia akun pelanggan dalam satuan bulan."],
        ["order_value_band", "Rentang nilai transaksi pesanan."],
        ["payment_method", "Metode pembayaran yang digunakan."],
        ["promised_delivery_days", "Estimasi hari pengiriman yang dijanjikan."],
        ["warehouse_processing_hours", "Lama waktu pemrosesan pesanan di gudang (jam)."],
        ["shipping_method", "Jenis layanan pengiriman (Standard, Express, dll.)."],
        ["delivery_attempts", "Jumlah percobaan kurir dalam mengantar paket."],
        ["survey_satisfaction_score", "Skor kepuasan pelanggan dari survei (skala 1–10)."],
        ["order_amount_hike_pct", "Persentase kenaikan nilai pesanan."],
        ["support_contact_count", "Jumlah berapa kali pelanggan menghubungi layanan CS."],
        ["locker_distance_km", "Jarak pelanggan ke titik loker pengambilan (km)."],
        ["preferred_contact_channel", "Kanal komunikasi pilihan (App Push, Email, SMS, Phone)."],
        ["estimated_monthly_spend_usd", "Estimasi pengeluaran bulanan pelanggan dalam USD."]
    ], columns=["Nama Fitur", "Deskripsi"])

    st.dataframe(fitur_df, use_container_width=True, hide_index=True)
