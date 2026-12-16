import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.tree import DecisionTreeClassifier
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
