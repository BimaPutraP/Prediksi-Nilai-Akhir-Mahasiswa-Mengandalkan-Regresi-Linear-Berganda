# app.py
import streamlit as st
import pandas as pd
from model_prediksi import predict

# Konfigurasi halaman
st.set_page_config(page_title="Prediksi Nilai Akhir", layout="centered")

# Judul
st.title("🧠 Prediksi Nilai Akhir Mahasiswa")
st.markdown("### Menggunakan Algoritma Regresi Linear")

# Sidebar
st.sidebar.header("Tentang Aplikasi")
st.sidebar.info(
    "Aplikasi ini menggunakan model Regresi Linear yang dilatih dari data nilai "
    "Tugas, Kuis, UTS, dan UAS untuk memprediksi Nilai Akhir mahasiswa."
)
st.sidebar.markdown("**Dibuat dengan:** Python • Scikit-learn • Streamlit")

# Tab menu
tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 Dataset", "📈 Info Model"])

with tab1:
    st.header("Masukkan Nilai Komponen")
    
    col1, col2 = st.columns(2)
    with col1:
        tugas = st.number_input("Nilai Tugas", min_value=0, max_value=100, value=80)
        uts = st.number_input("Nilai UTS", min_value=0, max_value=100, value=85)
    with col2:
        kuis = st.number_input("Nilai Kuis", min_value=0, max_value=100, value=75)
        uas = st.number_input("Nilai UAS", min_value=0, max_value=100, value=90)

    if st.button("🔍 Prediksi Nilai Akhir", type="primary"):
        try:
            hasil = predict(tugas, kuis, uts, uas)
            st.success(f"**Prediksi Nilai Akhir: {hasil}**")
            
            if hasil >= 80:
                st.balloons()
                st.markdown("**Selamat! Prediksi nilai A atau B** 🎉")
            elif hasil >= 70:
                st.markdown("**Bagus, prediksi nilai C** 👍")
            else:
                st.markdown("**Perlu perbaikan, prediksi di bawah C** ⚠️")
        except Exception as e:
            st.error("Error saat prediksi. Pastikan model sudah ada.")

with tab2:
    st.header("Dataset Nilai Mahasiswa")
    try:
        df = pd.read_csv('data_nilai.csv')
        st.dataframe(df, use_container_width=True)
        
        st.download_button(
            label="📥 Download Dataset",
            data=df.to_csv(index=False).encode('utf-8'),
            file_name='data_nilai.csv',
            mime='text/csv'
        )
    except:
        st.warning("File data_nilai.csv tidak ditemukan.")

with tab3:
    st.header("Informasi Model Regresi Linear")
    st.markdown("""
    Model ini menggunakan **Regresi Linear Berganda** dengan rumus:
    
    **Nilai_Akhir = a + b₁×Tugas + b₂×Kuis + b₃×UTS + b₄×UAS**
    
    - Model dilatih menggunakan data historis nilai mahasiswa.
    - Evaluasi dilakukan dengan Mean Squared Error (MSE) dan R² Score.
    - Aplikasi ini sesuai dengan skripsi:  
      **"Prediksi Nilai Akhir Mahasiswa Menggunakan Algoritma Regresi Linear Berbasis Web dengan Streamlit"**
    """)

# Footer
st.markdown("---")
st.caption("Skripsi © Bima Putra Purnomo - 231080200008 - 2026")