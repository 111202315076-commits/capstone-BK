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
    page_title="Prediksi Retur E-Commerce",
    page_icon="📦",
    layout="wide"
)

@st.cache_resource
def bangun_model():
    df = pd.read_csv('BK_DS_Ecommerce_Return.csv')
    df = df.drop_duplicates().reset_index(drop=True)
    
    # Konversi kolom angka yang terbaca string/object
    kolom_angka_nyasar = [
        'product_weight_kg', 'account_age_months', 
        'promised_delivery_days', 'customer_rating', 'delivery_attempts'
    ]
    for col in kolom_angka_nyasar:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
    # Bersihkan nilai tidak wajar
    if 'customer_rating' in df.columns:
        df.loc[(df['customer_rating'] < 1) | (df['customer_rating'] > 5), 'customer_rating'] = np.nan
    for col in ['product_weight_kg', 'account_age_months', 'promised_delivery_days', 
                'warehouse_processing_hours', 'locker_distance_km', 'estimated_monthly_spend_usd']:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan
            
    # Rapikan inkonsistensi teks (kompatibel dengan Pandas 3)
    obj_cols = df.select_dtypes(include=['object', 'string']).columns
    for col in obj_cols:
        if col not in ['order_id', 'order_date']:
            df[col] = df[col].astype('object')
            mask_not_na = df[col].notna()
            df.loc[mask_not_na, col] = df.loc[mask_not_na, col].astype(str).str.strip().str.title()
            df[col] = df[col].replace({'Nan': np.nan, 'None': np.nan, 'Unknown': np.nan, '?': np.nan, '-': np.nan})
            
    # Hapus kolom tidak relevan & anti-data leakage
    kolom_drop = ['order_id', 'return_reason', 'order_date']
    df = df.drop(columns=[c for c in kolom_drop if c in df.columns])
    
    X = df.drop(columns=['return_requested'])
    y = df['return_requested']
    
    # Ambil 6.000 data latih terstratifikasi agar hemat RAM di server cloud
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
