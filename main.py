import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import os
from logic import cari_persamaan_dari_teks, hitung_integral_dari_objek, save_memory

try:
    import train_core
    TRAIN_AVAILABLE = True
except ImportError:
    TRAIN_AVAILABLE = False

st.set_page_config(page_title="Smart Math AI", layout="wide")
st.markdown("""<style> .stLatex { font-size: 18px !important; } </style>""", unsafe_allow_html=True)

menu = st.sidebar.radio("Menu Aplikasi", ["🧮 Kalkulator Integral", "🧠 Dashboard Training AI"])

if menu == "🧮 Kalkulator Integral":
    st.title("🧠 AI Integral Calculator")
    st.caption("Masukkan soal cerita. Jika AI bingung, ajari dia.")

    with st.container(border=True):
        default_soal = "Tentukan luas daerah yang dibatasi kurva y = x^2 dan garis y = x + 2"
        soal_user = st.text_input("Soal Cerita / Masalah Integral:", value=default_soal)
        tombol = st.button("🚀 Analisis & Hitung", type="primary")

    if tombol:
        list_fungsi, is_memory, skor_kemiripan = cari_persamaan_dari_teks(soal_user)
        st.session_state['last_soal'] = soal_user
        
        if is_memory:
            st.success(f"🧠 AI Mengerti! (Confidence: {skor_kemiripan*100:.0f}%)")
        elif len(list_fungsi) >= 2:
            st.info("🤖 AI menggunakan Logika Regex.")
        
        if len(list_fungsi) < 2:
            st.warning("⚠️ AI bingung. Silakan ajari AI di menu bawah.")
        else:
            f1, f2 = list_fungsi[0], list_fungsi[1]
            res, err = hitung_integral_dari_objek(f1, f2)
            
            if err:
                st.error(err)
            else:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Luas Area", f"{float(res['luas']):.2f}")
                    st.latex(f"y_1 = {sp.latex(f1)}")
                    st.latex(f"y_2 = {sp.latex(f2)}")
                
                with col2:
                    x_vals = np.linspace(res['a']-1, res['b']+1, 200)
                    f_atas_func = sp.lambdify(sp.symbols('x'), res['y_atas'], "numpy")
                    f_bawah_func = sp.lambdify(sp.symbols('x'), res['y_bawah'], "numpy")
                    y_atas_vals = f_atas_func(x_vals)
                    y_bawah_vals = f_bawah_func(x_vals)

                    if np.ndim(y_atas_vals) == 0: y_atas_vals = np.full_like(x_vals, y_atas_vals)
                    if np.ndim(y_bawah_vals) == 0: y_bawah_vals = np.full_like(x_vals, y_bawah_vals)

                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(x_vals, y_atas_vals, label='Atas', color='blue')
                    ax.plot(x_vals, y_bawah_vals, label='Bawah', color='green')
                    ax.fill_between(x_vals, y_atas_vals, y_bawah_vals, 
                                    where=(x_vals >= res['a']) & (x_vals <= res['b']), 
                                    color='purple', alpha=0.3)
                    ax.legend()
                    st.pyplot(fig)

                # === INI BAGIAN YANG DITAMBAHKAN AGAR LANGKAH MUNCUL ===
                with st.expander("📝 Lihat Langkah Pengerjaan Detil", expanded=True):
                    for step in res['langkah']:
                        if step['judul']: 
                            st.write(f"**{step['judul']}**")
                        
                        if step['tipe'] == 'latex':
                            st.latex(step['isi'])
                        else:
                            st.markdown(step['isi'])
                # =======================================================

    st.divider()
    with st.expander("🛠️ Koreksi & Ajari AI"):
        c1, c2 = st.columns(2)
        with c1: input_eq1 = st.text_input("Persamaan 1", key="t1")
        with c2: input_eq2 = st.text_input("Persamaan 2", key="t2")
        if st.button("💾 Simpan"):
            if input_eq1 and input_eq2:
                save_memory(st.session_state.get('last_soal', soal_user), input_eq1, input_eq2)
                st.success("Tersimpan!")

elif menu == "🧠 Dashboard Training AI":
    st.title("⚙️ Laboratorium AI")
    st.write("Di sini Anda bisa melatih ulang model AI dan melihat evaluasi performanya.")
    
    if st.button("🔥 Mulai Training (Fine-Tuning)"):
        with st.spinner("Sedang melatih model... (Mungkin memakan waktu 1-2 menit)"):
            if TRAIN_AVAILABLE:
                train_core.run_training_pipeline()
                st.success("Training Selesai!")
            else:
                st.error("Modul train_core.py tidak ditemukan.")
    
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📉 Grafik Training Loss")
        if os.path.exists("result_loss_chart.png"):
            st.image("result_loss_chart.png", caption="Loss menurun menandakan AI makin pintar")
        else:
            st.info("Belum ada data training.")     
    with col2:
        st.subheader("🟦 Confusion Matrix")
        if os.path.exists("result_confusion_matrix.png"):
            st.image("result_confusion_matrix.png", caption="Evaluasi Kebenaran Prediksi")
        else:
            st.info("Belum ada data evaluasi.")
            
    st.subheader("📊 Metric Evaluasi")
    if os.path.exists("result_metrics.txt"):
        with open("result_metrics.txt", "r") as f:
            metrics = f.read()
        st.code(metrics)
    else:
        st.text("Data metrics belum tersedia.")