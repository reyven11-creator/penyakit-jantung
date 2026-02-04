import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report, roc_curve, roc_auc_score
import warnings
import pickle
import os

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

# Konfigurasi halaman
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4B4BFF;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 2rem 0;
    }
    .positive {
        background-color: #ffebee;
        color: #c62828;
        border: 2px solid #c62828;
    }
    .negative {
        background-color: #e8f5e9;
        color: #2e7d32;
        border: 2px solid #2e7d32;
    }
    </style>
""", unsafe_allow_html=True)

# Fungsi untuk load dan train model
@st.cache_resource
def load_and_train_model(df):
    """Train model dan simpan ke cache"""
    # Persiapan data
    numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Preprocessor
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train Random Forest (model terbaik)
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42
        ))
    ])
    
    rf_pipeline.fit(X_train, y_train)
    
    # Evaluasi
    y_pred = rf_pipeline.predict(X_test)
    y_prob = rf_pipeline.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }
    
    return rf_pipeline, metrics, X_test, y_test, y_pred, y_prob

# Fungsi untuk load data
@st.cache_data
def load_data(uploaded_file=None):
    """Load dataset"""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # Jika tidak ada file, gunakan data dummy atau path default
        try:
            df = pd.read_csv('datasets/heart_disease.csv')
        except:
            st.error("File dataset tidak ditemukan. Silakan upload file CSV.")
            return None
    return df

# Sidebar untuk navigasi
st.sidebar.title("🔍 Navigasi")
page = st.sidebar.radio(
    "Pilih Halaman:",
    ["🏠 Home", "📊 Exploratory Data Analysis", "🤖 Model Training", "🩺 Prediksi Penyakit Jantung"]
)

# Upload file di sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("📁 Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload file CSV", type=['csv'])

# Load data
df = load_data(uploaded_file)

if df is not None:
    # ==================== HOME PAGE ====================
    if page == "🏠 Home":
        st.markdown('<p class="main-header">❤️ Aplikasi Prediksi Penyakit Jantung</p>', unsafe_allow_html=True)
        
        st.markdown("""
        ### Selamat datang di Aplikasi Prediksi Penyakit Jantung!
        
        Aplikasi ini menggunakan **Machine Learning** untuk membantu memprediksi risiko penyakit jantung 
        berdasarkan data klinis pasien.
        
        #### 📋 Fitur Aplikasi:
        - **Exploratory Data Analysis (EDA)**: Analisis mendalam tentang dataset
        - **Model Training**: Pelatihan dan evaluasi model machine learning
        - **Prediksi**: Prediksi risiko penyakit jantung untuk pasien baru
        
        #### 📊 Tentang Dataset:
        """)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Data", len(df))
        with col2:
            st.metric("Jumlah Fitur", len(df.columns)-1)
        with col3:
            st.metric("Kasus Positif", len(df[df['target']==1]))
        with col4:
            st.metric("Kasus Negatif", len(df[df['target']==0]))
        
        st.markdown("#### 🔍 Preview Dataset:")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.markdown("#### 📈 Informasi Dataset:")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Statistik Deskriptif:**")
            st.dataframe(df.describe(), use_container_width=True)
        
        with col2:
            st.markdown("**Missing Values:**")
            missing_df = pd.DataFrame({
                'Kolom': df.columns,
                'Missing': df.isnull().sum().values,
                'Persentase': (df.isnull().sum().values / len(df) * 100).round(2)
            })
            st.dataframe(missing_df, use_container_width=True)
    
    # ==================== EDA PAGE ====================
    elif page == "📊 Exploratory Data Analysis":
        st.markdown('<p class="main-header">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)
        
        # Distribusi Target
        st.markdown("### 1. Distribusi Kelas Target")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            target_counts = df['target'].value_counts()
            ax.bar(['Negatif', 'Positif'], target_counts.values, color=['#2e7d32', '#c62828'])
            ax.set_ylabel('Jumlah')
            ax.set_title('Distribusi Diagnosis Penyakit Jantung')
            
            # Tambahkan label
            for i, v in enumerate(target_counts.values):
                percentage = v / len(df) * 100
                ax.text(i, v + 5, f'{v}\n({percentage:.1f}%)', ha='center', fontsize=12)
            
            st.pyplot(fig)
        
        with col2:
            st.markdown("#### Interpretasi:")
            st.write(f"- **Negatif**: {target_counts[0]} pasien ({target_counts[0]/len(df)*100:.1f}%)")
            st.write(f"- **Positif**: {target_counts[1]} pasien ({target_counts[1]/len(df)*100:.1f}%)")
            
            if abs(target_counts[0] - target_counts[1]) / len(df) < 0.1:
                st.success("✅ Dataset seimbang")
            else:
                st.warning("⚠️ Dataset tidak seimbang")
        
        # Correlation Matrix
        st.markdown("### 2. Matriks Korelasi")
        fig, ax = plt.subplots(figsize=(12, 10))
        correlation = df.corr()
        mask = np.triu(correlation)
        sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f', mask=mask, ax=ax)
        ax.set_title('Korelasi Antar Fitur')
        st.pyplot(fig)
        
        # Distribusi Fitur Numerik
        st.markdown("### 3. Distribusi Fitur Numerik")
        numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        
        selected_feature = st.selectbox("Pilih Fitur untuk Ditampilkan:", numeric_features)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            for target_val in [0, 1]:
                data = df[df['target'] == target_val][selected_feature]
                ax.hist(data, alpha=0.6, label=f'Target {target_val}', bins=30)
            ax.set_xlabel(selected_feature)
            ax.set_ylabel('Frekuensi')
            ax.set_title(f'Distribusi {selected_feature}')
            ax.legend()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            df.boxplot(column=selected_feature, by='target', ax=ax)
            ax.set_xlabel('Target')
            ax.set_ylabel(selected_feature)
            ax.set_title(f'Boxplot {selected_feature} by Target')
            plt.suptitle('')
            st.pyplot(fig)
        
        # Distribusi Fitur Kategorikal
        st.markdown("### 4. Distribusi Fitur Kategorikal")
        categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        
        selected_cat = st.selectbox("Pilih Fitur Kategorikal:", categorical_features)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        crosstab = pd.crosstab(df[selected_cat], df['target'])
        crosstab.plot(kind='bar', ax=ax, color=['#2e7d32', '#c62828'])
        ax.set_xlabel(selected_cat)
        ax.set_ylabel('Jumlah')
        ax.set_title(f'Distribusi {selected_cat} berdasarkan Target')
        ax.legend(['Negatif', 'Positif'])
        plt.xticks(rotation=0)
        st.pyplot(fig)
    
    # ==================== MODEL TRAINING PAGE ====================
    elif page == "🤖 Model Training":
        st.markdown('<p class="main-header">🤖 Model Training & Evaluation</p>', unsafe_allow_html=True)
        
        with st.spinner('🔄 Training model... Mohon tunggu...'):
            model, metrics, X_test, y_test, y_pred, y_prob = load_and_train_model(df)
        
        st.success('✅ Model berhasil dilatih!')
        
        # Metrics
        st.markdown("### 📈 Performa Model (Random Forest)")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.4f}")
        with col4:
            st.metric("F1 Score", f"{metrics['f1']:.4f}")
        with col5:
            st.metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
        
        # Confusion Matrix
        st.markdown("### 📊 Confusion Matrix")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
            ax.set_title('Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)
        
        with col2:
            st.markdown("#### Interpretasi:")
            tn, fp, fn, tp = cm.ravel()
            st.write(f"- **True Negative**: {tn}")
            st.write(f"- **False Positive**: {fp}")
            st.write(f"- **False Negative**: {fn}")
            st.write(f"- **True Positive**: {tp}")
            
            st.markdown("---")
            st.info(f"**Akurasi**: {((tn+tp)/(tn+fp+fn+tp)*100):.2f}%")
        
        # ROC Curve
        st.markdown("### 📉 ROC Curve")
        fig, ax = plt.subplots(figsize=(10, 6))
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {metrics["roc_auc"]:.4f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # Feature Importance
        st.markdown("### 🎯 Feature Importance")
        
        # Ambil feature names
        numeric_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        
        preprocessor = model.named_steps['preprocessor']
        X_temp = df.drop('target', axis=1)
        preprocessor.fit(X_temp)
        
        ohe_feature_names = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)
        feature_names = numeric_features + list(ohe_feature_names)
        
        rf_model = model.named_steps['classifier']
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]  # Top 10
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(indices)), importances[indices], color='teal')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Importance')
        ax.set_title('Top 10 Feature Importance')
        ax.invert_yaxis()
        st.pyplot(fig)
    
    # ==================== PREDICTION PAGE ====================
    elif page == "🩺 Prediksi Penyakit Jantung":
        st.markdown('<p class="main-header">🩺 Prediksi Penyakit Jantung</p>', unsafe_allow_html=True)
        
        # Train model jika belum
        with st.spinner('🔄 Mempersiapkan model...'):
            model, metrics, _, _, _, _ = load_and_train_model(df)
        
        st.markdown("### 📝 Masukkan Data Pasien")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Usia (tahun)", min_value=20, max_value=100, value=50)
            sex = st.selectbox("Jenis Kelamin", options=[1, 0], format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan")
            cp = st.selectbox("Tipe Nyeri Dada", options=[0, 1, 2, 3], 
                            format_func=lambda x: ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"][x])
            trestbps = st.number_input("Tekanan Darah Istirahat (mm Hg)", min_value=80, max_value=250, value=120)
            chol = st.number_input("Kolesterol Serum (mg/dl)", min_value=100, max_value=600, value=200)
        
        with col2:
            fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl", options=[1, 0], format_func=lambda x: "Ya" if x == 1 else "Tidak")
            restecg = st.selectbox("Hasil EKG Istirahat", options=[0, 1, 2],
                                 format_func=lambda x: ["Normal", "Kelainan ST-T", "Hipertrofi Ventrikel Kiri"][x])
            thalach = st.number_input("Detak Jantung Maksimum", min_value=60, max_value=220, value=150)
            exang = st.selectbox("Angina Akibat Olahraga", options=[1, 0], format_func=lambda x: "Ya" if x == 1 else "Tidak")
        
        with col3:
            oldpeak = st.number_input("Depresi ST", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
            slope = st.selectbox("Kemiringan ST", options=[0, 1, 2],
                               format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])
            ca = st.selectbox("Jumlah Pembuluh Darah Utama (0-3)", options=[0, 1, 2, 3])
            thal = st.selectbox("Status Thalassemia", options=[1, 2, 3],
                              format_func=lambda x: ["Normal", "Fixed Defect", "Reversible Defect"][x-1])
        
        st.markdown("---")
        
        if st.button("🔍 Prediksi Risiko Penyakit Jantung", type="primary", use_container_width=True):
            # Buat dataframe input
            input_data = pd.DataFrame({
                'age': [age],
                'sex': [sex],
                'cp': [cp],
                'trestbps': [trestbps],
                'chol': [chol],
                'fbs': [fbs],
                'restecg': [restecg],
                'thalach': [thalach],
                'exang': [exang],
                'oldpeak': [oldpeak],
                'slope': [slope],
                'ca': [ca],
                'thal': [thal]
            })
            
            # Prediksi
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            # Tampilkan hasil
            st.markdown("### 🎯 Hasil Prediksi")
            
            if prediction == 1:
                st.markdown(f"""
                <div class="prediction-box positive">
                    ⚠️ POSITIF - RISIKO PENYAKIT JANTUNG<br>
                    Probabilitas: {probability*100:.2f}%
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box negative">
                    ✅ NEGATIF - TIDAK ADA RISIKO PENYAKIT JANTUNG<br>
                    Probabilitas Risiko: {probability*100:.2f}%
                </div>
                """, unsafe_allow_html=True)
            
            # Interpretasi
            st.markdown("### 💡 Interpretasi")
            
            if probability >= 0.7:
                st.error("""
                **Risiko Tinggi**: Pasien memiliki risiko tinggi penyakit jantung. 
                Disarankan untuk segera berkonsultasi dengan dokter untuk evaluasi lebih lanjut dan pemeriksaan menyeluruh.
                """)
            elif probability >= 0.3:
                st.warning("""
                **Risiko Sedang**: Pasien memiliki risiko sedang penyakit jantung. 
                Disarankan untuk melakukan pemeriksaan lebih lanjut, mengubah gaya hidup, dan rutin kontrol kesehatan.
                """)
            else:
                st.success("""
                **Risiko Rendah**: Pasien memiliki risiko rendah penyakit jantung. 
                Tetap disarankan untuk menjaga gaya hidup sehat, olahraga teratur, dan pola makan seimbang.
                """)
            
            # Gauge Chart untuk probabilitas
            fig, ax = plt.subplots(figsize=(8, 4))
            
            # Buat gauge
            colors = ['#2e7d32', '#ffa726', '#c62828']
            bounds = [0, 0.3, 0.7, 1.0]
            
            # Background
            for i in range(len(colors)):
                ax.barh(0, bounds[i+1]-bounds[i], left=bounds[i], height=0.3, 
                       color=colors[i], alpha=0.3)
            
            # Pointer
            ax.barh(0, 0.02, left=probability-0.01, height=0.3, color='black')
            ax.plot([probability, probability], [-0.15, 0.15], 'k-', linewidth=3)
            
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.2, 0.2)
            ax.set_yticks([])
            ax.set_xticks([0, 0.3, 0.7, 1.0])
            ax.set_xticklabels(['0%', '30%', '70%', '100%'])
            ax.set_title(f'Probabilitas Risiko: {probability*100:.2f}%', fontsize=14, fontweight='bold')
            
            st.pyplot(fig)
            
            # Rekomendasi
            st.markdown("### 📋 Rekomendasi")
            
            recommendations = []
            
            if age > 55:
                recommendations.append("- Usia di atas 55 tahun meningkatkan risiko. Lakukan pemeriksaan jantung rutin.")
            
            if trestbps > 140:
                recommendations.append("- Tekanan darah tinggi. Konsultasikan dengan dokter untuk pengelolaan hipertensi.")
            
            if chol > 240:
                recommendations.append("- Kolesterol tinggi. Perhatikan pola makan dan pertimbangkan terapi penurun kolesterol.")
            
            if thalach < 100:
                recommendations.append("- Detak jantung maksimum rendah. Tingkatkan aktivitas fisik secara bertahap.")
            
            if fbs == 1:
                recommendations.append("- Gula darah puasa tinggi. Periksa diabetes dan kelola kadar gula darah.")
            
            if exang == 1:
                recommendations.append("- Angina saat olahraga. Hindari aktivitas berat dan konsultasi dokter.")
            
            if recommendations:
                for rec in recommendations:
                    st.write(rec)
            else:
                st.write("- Pertahankan gaya hidup sehat")
                st.write("- Olahraga teratur minimal 30 menit/hari")
                st.write("- Konsumsi makanan bergizi seimbang")
                st.write("- Hindari merokok dan alkohol berlebihan")
                st.write("- Kelola stress dengan baik")

else:
    st.warning("⚠️ Silakan upload file dataset CSV untuk memulai.")
    st.info("""
    **Format CSV yang diharapkan harus memiliki kolom:**
    - age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target
    
    **Contoh struktur dataset:**
    ```
    age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target
    63,1,3,145,233,1,0,150,0,2.3,0,0,1,1
    37,1,2,130,250,0,1,187,0,3.5,0,0,2,1
    ...
    ```
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
    ### ℹ️ Informasi
    
    **Aplikasi Prediksi Penyakit Jantung**
    
    Menggunakan Machine Learning (Random Forest) untuk memprediksi risiko penyakit jantung.
    
    ⚕️ *Disclaimer: Aplikasi ini hanya alat bantu. Konsultasikan dengan dokter untuk diagnosis medis.*
""")