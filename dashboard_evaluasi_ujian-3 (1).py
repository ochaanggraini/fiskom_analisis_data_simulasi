import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================================================
# KONFIGURASI
# ==========================================================
st.set_page_config(page_title="Dashboard Evaluasi Ujian", layout="wide")
st.title("📊 Dashboard Evaluasi Hasil Ujian Siswa")
st.markdown("Analisis statistik performa siswa dan kualitas butir soal")

# ==========================================================
# LOAD DATA
# ==========================================================
uploaded_file = st.file_uploader("Upload File Excel Data Ujian", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    
    # Hitung Total Skor
    df["Total_Skor"] = df.sum(axis=1)
    jumlah_soal = df.shape[1] - 1
    skor_maks = jumlah_soal * 4
    
    # ==========================================================
    # 1️⃣ KPI UTAMA
    # ==========================================================
    rata = df["Total_Skor"].mean()
    tertinggi = df["Total_Skor"].max()
    terendah = df["Total_Skor"].min()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("📈 Rata-rata Nilai", f"{rata:.2f}")
    col2.metric("🏆 Nilai Tertinggi", tertinggi)
    col3.metric("📉 Nilai Terendah", terendah)
    
    st.divider()

    # ==========================================================
    # 2️⃣ DISTRIBUSI NILAI
    # ==========================================================
    st.header("2️⃣ Distribusi Nilai Siswa")
    
    fig1, ax1 = plt.subplots()
    ax1.hist(df["Total_Skor"], bins=10)
    ax1.set_title("Histogram Total Skor")
    ax1.set_xlabel("Total Skor")
    ax1.set_ylabel("Jumlah Siswa")
    st.pyplot(fig1)

    # ==========================================================
    # 3️⃣ KATEGORI NILAI
    # ==========================================================
    st.header("3️⃣ Kategori Nilai (A–E)")
    
    df["Persen"] = (df["Total_Skor"] / skor_maks) * 100

    def kategori(x):
        if x >= 85: return "A"
        elif x >= 70: return "B"
        elif x >= 55: return "C"
        elif x >= 40: return "D"
        else: return "E"
    
    df["Grade"] = df["Persen"].apply(kategori)
    
    grade_count = df["Grade"].value_counts().sort_index()
    st.bar_chart(grade_count)

    # ==========================================================
    # 4️⃣ ANALISIS KESUKARAN SOAL
    # ==========================================================
    st.header("4️⃣ Analisis Kesukaran Soal")
    
    mean_soal = df.iloc[:, :jumlah_soal].mean()
    gap = 4 - mean_soal
    
    soal_sulit = gap.idxmax()
    soal_mudah = gap.idxmin()
    
    fig2, ax2 = plt.subplots(figsize=(8,4))
    ax2.bar(mean_soal.index, mean_soal.values)
    ax2.set_title("Rata-rata Skor per Soal")
    ax2.tick_params(axis='x', rotation=90)
    st.pyplot(fig2)
    
    st.info(f"Soal tersulit: {soal_sulit}")
    st.success(f"Soal termudah: {soal_mudah}")

    # ==========================================================
    # 5️⃣ TOP 10 SISWA
    # ==========================================================
    st.header("5️⃣ Top 10 Siswa")
    
    top10 = df.sort_values("Total_Skor", ascending=False).head(10)
    st.dataframe(top10[["Total_Skor", "Grade"]])

    # ==========================================================
    # 6️⃣ SEGMENTASI SISWA
    # ==========================================================
    st.header("6️⃣ Segmentasi Performa Siswa")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df.iloc[:, :jumlah_soal])
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    
    cluster_mean = df.groupby("Cluster")["Total_Skor"].mean()
    st.bar_chart(cluster_mean)
    
    st.success("Dashboard Analisis Versi 2 Selesai ✅")
