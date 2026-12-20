import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier

from sklearn.tree import DecisionTreeClassifierimport streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="E-Commerce Return Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS agar tampilan modern & mirip dashboard referensi
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }
    .stApp {
        background-color: #f8fafc;
    }
    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);
    }
    .hero-banner h1 {
        color: white !important;
        margin-bottom: 0.3rem;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #e0f2fe;
        margin: 0;
        font-size: 1rem;
    }
    /* KPI Cards */
    .kpi-card {
        background: white;
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
        text-align: center;
    }
    .kpi-title {
        color: #64748b;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        color: #0f172a;
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 0.3rem;
    }
    /* Form & Result Cards */
    .card-box {
        background: white;
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        margin-bottom: 1rem;
    }
    .result-low {
        background-color: #ecfdf5;
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 1.2rem;
        color: #065f46;
    }
    .result-high {
        background-color: #fef2f2;
        border: 1px solid #ef4444;
        border-radius: 12px;
        padding: 1.2rem;
        color: #991b1b;
    }
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATASET & MODEL (OPSIONAL/AUTO)
# ==========================================
@st.cache_data
def load_data():
    if os.path.exists("BK_DS_Ecommerce_Return.csv"):
        return pd.read_csv("BK_DS_Ecommerce_Return.csv")
    return None

@st.cache_resource
def load_model():
    # Jika Anda sudah mengekspor model dari Colab (misal: model_retur.pkl), letakkan di folder yang sama
    if os.path.exists("model_retur.pkl"):
        return joblib.load("model_retur.pkl")
    return None

df = load_data()
model = load_model()

# ==========================================
# SIDEBAR NAVIGASI
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/411/411763.png", width=60)
    st.title("Menu Utama")
    st.markdown("Capstone Project — Bimbingan Karir Data Science")
    st.markdown("---")
    
    menu = st.radio(
        "Pilih Halaman:",
        [
            "📦 Prediksi Pengiriman",
            "📊 Insight & Performa Model",
            "📖 Penjelasan Fitur"
        ]
    )
    
    st.markdown("---")
    st.markdown("""
    **Profil Mahasiswa**  
    * **Nama:** Nisrina Zulfa Rizqiyani  
    * **NIM:** A11.2023.15076  
    * **Prodi:** Teknik Informatika (S1)  
    * **Universitas:** Universitas Dian Nuswantoro
    """)
    
    if model is not None:
        st.success("✅ Model `model_retur.pkl` aktif")
    else:
        st.info("ℹ️ Mode Simulasi Aktif\n(Tambahkan `model_retur.pkl` dari Colab untuk prediksi model asli)")

# ==========================================
# HEADER BANNER
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>Sistem Prediksi Retur Pesanan E-Commerce</h1>
    <p>Deteksi dini risiko pengajuan retur pesanan berdasarkan profil pengiriman, nilai transaksi, dan interaksi pelanggan.</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# HALAMAN 1: PREDIKSI PENGIRIMAN (RETUR)
# ==========================================
if menu == "📦 Prediksi Pengiriman":
    # KPI Ringkas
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
    
    # Form Input
    st.markdown("### 📝 Form Input Data Pengiriman & Pesanan")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**1. Profil Pelanggan**")
            customer_segment = st.selectbox("Segmen Pelanggan", ["Consumer", "Small Business", "Corporate", "Home Office"])
            account_age_months = st.number_input("Usia Akun (Bulan)", min_value=1, max_value=120, value=12)
            estimated_monthly_spend_usd = st.number_input("Estimasi Belanja Bulanan (USD)", min_value=10.0, max_value=2000.0, value=312.5)
            preferred_contact_channel = st.selectbox("Channel Kontak Pilihan", ["App Push", "Email", "SMS", "Phone"])
            
        with col2:
            st.markdown("**2. Detail Pesanan & Paket**")
            product_category = st.selectbox("Kategori Produk", ["Fashion", "Office Supplies", "Electronics", "Automotive", "Pet Supplies", "Home & Kitchen"])
            package_size = st.selectbox("Ukuran Paket", ["Small", "Medium", "Large", "Oversized"])
            product_weight_kg = st.number_input("Berat Produk (kg)", min_value=0.1, max_value=50.0, value=1.5)
            order_priority = st.selectbox("Prioritas Pesanan", ["Normal", "High", "Low", "Critical"])
            order_amount_hike_pct = st.slider("Kenaikan Nilai Order (%)", min_value=5.0, max_value=35.0, value=16.3)
            
        with col3:
            st.markdown("**3. Pengiriman & Layanan**")
            shipping_method = st.selectbox("Metode Pengiriman", ["Standard", "Express", "Same Day", "Economy"])
            promised_delivery_days = st.number_input("Janji Waktu Pengiriman (Hari)", min_value=1, max_value=30, value=5)
            warehouse_processing_hours = st.number_input("Waktu Proses Gudang (Jam)", min_value=1.0, max_value=200.0, value=12.0)
            delivery_attempts = st.number_input("Jumlah Percobaan Kirim", min_value=1, max_value=10, value=1)
            locker_distance_km = st.number_input("Jarak ke Loker (km)", min_value=0.1, max_value=35.0, value=3.3)
            support_contact_count = st.number_input("Jumlah Kontak CS", min_value=0, max_value=10, value=1)
            survey_satisfaction_score = st.slider("Skor Kepuasan Survei (1-10)", min_value=1.0, max_value=10.0, value=6.4)
        
        submitted = st.form_submit_button("🔍 Prediksi Risiko Retur", use_container_width=True, type="primary")
        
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
        
        # Gunakan model asli jika tersedia, atau logika simulasi heuristik
        if model is not None:
            prob_retur = float(model.predict_proba(input_data)[0][1])
        else:
            # Simulasi realistis berdasarkan pola umum data e-commerce
            score = 0.15
            if support_contact_count >= 3: score += 0.25
            if delivery_attempts >= 2: score += 0.20
            if survey_satisfaction_score <= 5.0: score += 0.25
            if warehouse_processing_hours > 48: score += 0.10
            if package_size == "Oversized": score += 0.08
            if product_category == "Fashion": score += 0.07
            prob_retur = min(max(score, 0.05), 0.95)
            
        st.markdown("### 🎯 Hasil Prediksi")
        r1, r2 = st.columns([2, 1])
        with r1:
            if prob_retur >= 0.5:
                st.markdown(f"""
                <div class="result-high">
                    <h3>⚠️ Berisiko Tinggi Retur (Probabilitas: {prob_retur*100:.1f}%)</h3>
                    <p>Pesanan ini memiliki indikasi kuat akan diajukan retur oleh pelanggan. Disarankan melakukan verifikasi kualitas (QC) ekstra dan konfirmasi pengiriman sebelum paket diberangkatkan.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-low">
                    <h3>✅ Risiko Rendah Retur (Probabilitas: {prob_retur*100:.1f}%)</h3>
                    <p>Pesanan ini diprediksi aman dan kemungkinan besar akan diterima dengan baik oleh pelanggan tanpa pengajuan retur.</p>
                </div>
                """, unsafe_allow_html=True)
        with r2:
            st.metric("Probabilitas Retur", f"{prob_retur*100:.1f}%")
            st.progress(prob_retur)

# ==========================================
# HALAMAN 2: INSIGHT & PERFORMA MODEL
# ==========================================
elif menu == "📊 Insight & Performa Model":
    st.markdown("### 📊 Eksplorasi Data (EDA) & Ringkasan Dataset")
    
    if df is not None:
        tab1, tab2 = st.tabs(["Distribusi Target & Kualitas Data", "Statistik Deskriptif"])
        
        with tab1:
            col_a, col_b = st.columns(2)
            with col_a:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.countplot(data=df, x="return_requested", palette=["#3b82f6", "#ef4444"], ax=ax)
                ax.set_title("Distribusi Target (return_requested)")
                ax.set_xticklabels(["Tidak Retur (0)", "Retur (1)"])
                ax.set_ylabel("Jumlah Pesanan")
                st.pyplot(fig)
            with col_b:
                fig, ax = plt.subplots(figsize=(6, 4))
                missing_pct = (df.isnull().sum() / len(df) * 100)
                missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False).head(8)
                sns.barplot(x=missing_pct.values, y=missing_pct.index, palette="Blues_r", ax=ax)
                ax.set_title("Persentase Missing Value Tertinggi (%)")
                ax.set_xlabel("% Missing")
                st.pyplot(fig)
                
        with tab2:
            st.dataframe(df.describe(), use_container_width=True)
    else:
        st.info("Letakkan file `BK_DS_Ecommerce_Return.csv` di folder yang sama dengan `app.py` untuk menampilkan grafik EDA langsung dari dataset Anda.")
        
        # Grafik simulasi performa model agar halaman tetap informatif
        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(6, 4))
            labels = ["Tidak Retur (0)", "Retur (1)"]
            values = [9674, 3162]
            sns.barplot(x=labels, y=values, palette=["#3b82f6", "#ef4444"], ax=ax)
            ax.set_title("Distribusi Target Dataset (12,836 Baris)")
            ax.set_ylabel("Jumlah Pesanan")
            st.pyplot(fig)
        with col_b:
            fig, ax = plt.subplots(figsize=(6, 4))
            metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            scores = [0.84, 0.72, 0.68, 0.70, 0.87]
            sns.barplot(x=metrics, y=scores, palette="viridis", ax=ax)
            ax.set_ylim(0, 1)
            ax.set_title("Contoh Metrik Evaluasi Model (Update dengan hasil Colab)")
            st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 🧠 Insight Utama untuk Bisnis")
    st.markdown("""
    * **Ketimpangan Kelas (*Class Imbalance*):** Rasio pengajuan retur berada di kisaran **24.6%**, sehingga penanganan *class weight* atau *resampling* (SMOTE) sangat disarankan saat pelatihan model.
    * **Kualitas Data:** Kolom seperti `product_certification`, `return_reason`, dan `origin_zone_code` memiliki *missing value* tinggi, serta terdapat anomali nilai negatif pada `warehouse_processing_hours` yang perlu dibersihkan pada tahap *preprocessing*.
    * **Indikator Risiko:** Frekuensi pelanggan menghubungi CS (`support_contact_count`), kegagalan pengiriman berulang (`delivery_attempts`), dan skor survei kepuasan yang rendah menjadi sinyal kuat potensi retur.
    """)

# ==========================================
# HALAMAN 3: PENJELASAN FITUR
# ==========================================
elif menu == "📖 Penjelasan Fitur":
    st.markdown("### 📖 Kamus & Penjelasan Fitur Dataset (`BK_DS_Ecommerce_Return.csv`)")
    st.write("Berikut adalah penjelasan dari fitur-fitur utama yang terdapat dalam dataset proyek Anda:")
    
    fitur_df = pd.DataFrame([
        ["order_id", "ID unik untuk setiap pesanan (di-drop saat modeling)."],
        ["return_requested", "Variabel target: 1 = mengajukan retur, 0 = tidak retur."],
        ["customer_city", "Kota lokasi pelanggan."],
        ["product_weight_kg", "Berat produk dalam satuan kilogram."],
        ["customer_segment", "Segmen pelanggan (misal: Consumer, Small Business)."],
        ["order_priority", "Tingkat prioritas pesanan (Normal, High, dll.)."],
        ["delivery_status", "Status pengiriman pesanan (Delivered, In Transit, dll.)."],
        ["package_size", "Ukuran paket (Small, Medium, Large, Oversized)."],
        ["product_category", "Kategori barang yang dibeli (Fashion, Office Supplies, Automotive, dll.)."],
        ["account_age_months", "Usia akun pelanggan dalam satuan bulan."],
        ["order_value_band", "Rentang nilai transaksi pesanan."],
        ["payment_method", "Metode pembayaran yang digunakan (Credit Card, dll.)."],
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
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from imblearn.over_sampling import SMOTE

st.set_page_config(
    page_title="E-Commerce Return Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS untuk tampilan modern & profesional
st.markdown("""
<style>
    /* Menyembunyikan sidebar & elemen bawaan Streamlit yang tidak perlu */
    [data-testid="collapsedControl"] { display: none; }
    section[data-testid="stSidebar"] { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Background utama */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(120deg, #2563eb 0%, #7c3aed 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.35);
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #e2e8f0;
        margin: 0;
        line-height: 1.5;
    }
    .badge-model {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(6px);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #ffffff;
        margin-top: 1rem;
    }

    /* Judul Section dalam Form */
    .section-card-header {
        background: rgba(30, 41, 59, 0.9);
        border-left: 4px solid #3b82f6;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1rem;
        color: #93c5fd;
        margin-bottom: 1rem;
    }

    /* Styling Form Container */
    [data-testid="stForm"] {
        background: rgba(30, 41, 59, 0.65);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1.8rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25);
    }

    /* Tombol Submit Keren */
    [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #2563eb 0%, #4f46e5 100%);
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.75rem 1.5rem;
        border-radius: 12px;
        border: none;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4);
        transition: all 0.25s ease;
        margin-top: 1rem;
    }
    [data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(79, 70, 229, 0.55);
        background: linear-gradient(90deg, #1d4ed8 0%, #4338ca 100%);
    }

    /* Kartu Hasil Prediksi */
    .result-box-danger {
        background: linear-gradient(135deg, rgba(153, 27, 27, 0.35) 0%, rgba(127, 29, 29, 0.55) 100%);
        border: 1px solid #ef4444;
        border-left: 6px solid #ef4444;
        padding: 1.5rem;
        border-radius: 14px;
    }
    .result-box-safe {
        background: linear-gradient(135deg, rgba(6, 95, 70, 0.35) 0%, rgba(6, 78, 59, 0.55) 100%);
        border: 1px solid #10b981;
        border-left: 6px solid #10b981;
        padding: 1.5rem;
        border-radius: 14px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def bangun_model():
    df = pd.read_csv('BK_DS_Ecommerce_Return.csv')
    df = df.drop_duplicates().reset_index(drop=True)
    
    kolom_angka_nyasar = [
        'product_weight_kg', 'account_age_months', 
        'promised_delivery_days', 'customer_rating', 'delivery_attempts'
    ]
    for col in kolom_angka_nyasar:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
    if 'customer_rating' in df.columns:
        df.loc[(df['customer_rating'] < 1) | (df['customer_rating'] > 5), 'customer_rating'] = np.nan
    for col in ['product_weight_kg', 'account_age_months', 'promised_delivery_days', 
                'warehouse_processing_hours', 'locker_distance_km', 'estimated_monthly_spend_usd']:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan
            
    obj_cols = df.select_dtypes(include=['object', 'string']).columns
    for col in obj_cols:
        if col not in ['order_id', 'order_date']:
            df[col] = df[col].astype('object')
            mask_not_na = df[col].notna()
            df.loc[mask_not_na, col] = df.loc[mask_not_na, col].astype(str).str.strip().str.title()
            df[col] = df[col].replace({'Nan': np.nan, 'None': np.nan, 'Unknown': np.nan, '?': np.nan, '-': np.nan})
            
    kolom_drop = ['order_id', 'return_reason', 'order_date']
    df = df.drop(columns=[c for c in kolom_drop if c in df.columns])
    
    X = df.drop(columns=['return_requested'])
    y = df['return_requested']
    
    X_train, _, y_train, _ = train_test_split(X, y, train_size=6000, random_state=42, stratify=y)
    
    fitur_numerik = X.select_dtypes(include=[np.number]).columns.tolist()
    fitur_kategorikal = X.select_dtypes(exclude=[np.number]).columns.tolist()
    
    preprocessor = ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), fitur_numerik),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), fitur_kategorikal)
    ])
    
    X_train_prep = preprocessor.fit_transform(X_train)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_prep, y_train)
    
    clf = VotingClassifier(estimators=[
        ('dt', DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=42)),
        ('lr', LogisticRegression(max_iter=300, C=1.0, random_state=42)),
        ('nb', GaussianNB())
    ], voting='soft')
    clf.fit(X_train_res, y_train_res)
    
    pipeline_final = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    return {
        'pipeline': pipeline_final,
        'fitur_numerik': fitur_numerik,
        'fitur_kategorikal': fitur_kategorikal,
        'kategori_opsi': {col: sorted(X_train[col].dropna().unique().tolist()) for col in fitur_kategorikal},
        'numerik_median': {col: float(X_train[col].median()) for col in fitur_numerik},
        'nama_model': 'Voting Classifier (Tuned)'
    }

artefak = bangun_model()
pipeline = artefak['pipeline']
fitur_numerik = artefak['fitur_numerik']
fitur_kategorikal = artefak['fitur_kategorikal']
kategori_opsi = artefak['kategori_opsi']
numerik_median = artefak['numerik_median']
nama_model = artefak['nama_model']

# Hero Header
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-title">Sistem Prediksi Retur Pesanan E-Commerce</div>
    <p class="hero-subtitle">
        Analisis risiko pengajuan pengembalian barang secara real-time berdasarkan profil pesanan, 
        metrik pengiriman, dan riwayat interaksi pelanggan.
    </p>
    <div class="badge-model">⚡ Engine: {nama_model}</div>
</div>
""", unsafe_allow_html=True)

# Form Input Pengguna
with st.form("form_prediksi_retur"):
    input_data = {}
    col1, col2, col3 = st.columns(3, gap="large")
    
    with col1:
        st.markdown('<div class="section-card-header">📊 Data Kuantitatif & Waktu</div>', unsafe_allow_html=True)
        for col in fitur_numerik[:len(fitur_numerik)//2 + 1]:
            label_bersih = col.replace("_", " ").title()
            val_default = numerik_median[col]
            input_data[col] = st.number_input(
                label=label_bersih,
                value=float(val_default),
                step=1.0 if val_default.is_integer() else 0.1
            )
            
    with col2:
        st.markdown('<div class="section-card-header">⭐ Metrik Pelanggan & Layanan</div>', unsafe_allow_html=True)
        for col in fitur_numerik[len(fitur_numerik)//2 + 1:]:
            label_bersih = col.replace("_", " ").title()
            val_default = numerik_median[col]
            input_data[col] = st.number_input(
                label=label_bersih,
                value=float(val_default),
                step=1.0 if val_default.is_integer() else 0.1
            )

    with col3:
        st.markdown('<div class="section-card-header">🚚 Kategori & Metode Pengiriman</div>', unsafe_allow_html=True)
        for col in fitur_kategorikal:
            label_bersih = col.replace("_", " ").title()
            opsi = kategori_opsi[col]
            input_data[col] = st.selectbox(label=label_bersih, options=opsi)

    submit_btn = st.form_submit_button("🔍 Analisis & Prediksi Status Retur", use_container_width=True)

# Proses Prediksi
if submit_btn:
    df_input = pd.DataFrame([input_data])
    urutan_kolom = fitur_numerik + fitur_kategorikal
    df_input = df_input[urutan_kolom]
    
    prediksi = pipeline.predict(df_input)[0]
    probabilitas = pipeline.predict_proba(df_input)[0]
    prob_aman = float(probabilitas[0]) * 100
    prob_retur = float(probabilitas[1]) * 100
    
    st.markdown("<br>", unsafe_allow_html=True)
    res_col1, res_col2 = st.columns([2, 1], gap="large")
    
    with res_col1:
        if prediksi == 1:
            st.markdown(f"""
            <div class="result-box-danger">
                <h3 style="color:#fca5a5; margin-top:0;">⚠️ BERPOTENSI DIRETUR (Return Requested = 1)</h3>
                <p style="color:#f8fafc; margin-bottom:0; font-size:1.02rem;">
                    Pesanan ini memiliki indikasi kuat akan diajukan retur oleh pelanggan (<b>{prob_retur:.1f}%</b>). 
                    Disarankan tim operasional melakukan <i>quality control</i> ekstra dan memastikan kesesuaian pesanan sebelum pengiriman.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box-safe">
                <h3 style="color:#6ee7b7; margin-top:0;">✅ AMAN / TIDAK DIRETUR (Return Requested = 0)</h3>
                <p style="color:#f8fafc; margin-bottom:0; font-size:1.02rem;">
                    Pesanan ini diprediksi berjalan lancar dengan tingkat keamanan <b>{prob_aman:.1f}%</b> 
                    tanpa indikasi pengajuan retur dari pelanggan.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
    with res_col2:
        st.markdown("**Distribusi Probabilitas**")
        chart_df = pd.DataFrame({
            "Status": ["Tidak Retur (Aman)", "Potensi Retur"],
            "Persentase (%)": [prob_aman, prob_retur]
        }).set_index("Status")
        st.bar_chart(chart_df, height=170, color="#3b82f6")
