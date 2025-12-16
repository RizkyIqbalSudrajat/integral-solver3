import sympy as sp
import re
import json
import os
import streamlit as st
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application

# === LOAD MODEL DENGAN CACHE (OPTIMASI) ===
@st.cache_resource
def load_ai_model():
    try:
        from sentence_transformers import SentenceTransformer, util
        return SentenceTransformer('all-MiniLM-L6-v2'), util
    except ImportError:
        return None, None

semantic_model, semantic_util = load_ai_model()
AI_AVAILABLE = semantic_model is not None

MEMORY_FILE = "brain_data.json"

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)

def save_memory(soal, eq1_str, eq2_str):
    data = load_memory()
    data[soal] = [eq1_str, eq2_str]
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=4)

def cari_di_memori(soal_user):
    data = load_memory()
    if not data or not AI_AVAILABLE:
        return None, 0

    stored_questions = list(data.keys())
    embeddings_stored = semantic_model.encode(stored_questions, convert_to_tensor=True)
    embedding_user = semantic_model.encode(soal_user, convert_to_tensor=True)

    cosine_scores = semantic_util.cos_sim(embedding_user, embeddings_stored)[0]
    best_score = float(cosine_scores.max())
    best_idx = int(cosine_scores.argmax())

    if best_score > 0.6: 
        matched_question = stored_questions[best_idx]
        return data[matched_question], best_score
    
    return None, best_score

def parse_equation(eq_str):
    x, y = sp.symbols('x y')
    eq_str = eq_str.lower().replace("f(x)", "y").replace("^", "**").replace(":", " ")
    try:
        if "=" in eq_str:
            kiri, kanan = eq_str.split("=")
        else:
            return None
        transformations = (standard_transformations + (implicit_multiplication_application,))
        expr_kiri = parse_expr(kiri, transformations=transformations)
        expr_kanan = parse_expr(kanan, transformations=transformations)
        persamaan = expr_kiri - expr_kanan
        solusi_y = sp.solve(persamaan, y)
        if solusi_y: return solusi_y[0]
        else: return None
    except:
        return None

def cari_persamaan_dari_teks(teks):
    memori_hasil, skor = cari_di_memori(teks)
    if memori_hasil:
        hasil_objek = []
        for eq_str in memori_hasil:
            obj = parse_equation(eq_str)
            if obj is not None: hasil_objek.append(obj)
        if len(hasil_objek) >= 2:
            return hasil_objek, True, skor

    x, y = sp.symbols('x y')
    teks_clean = teks.lower().replace("f(x)", "y").replace("g(x)", "y").replace("^", "**")
    pola = r"([xy0-9\s\.\+\-\*\/\(\)]+=[xy0-9\s\.\+\-\*\/\(\)]+)"
    matches = re.findall(pola, teks_clean)
    
    hasil_manual = []
    for mentah in matches:
        if len(mentah) < 3: continue 
        obj = parse_equation(mentah)
        if obj is not None and obj not in hasil_manual:
            hasil_manual.append(obj)
            
    return hasil_manual, False, 0.0

def hitung_integral_dari_objek(y1, y2):
    x = sp.symbols('x')
    steps = []

    # LANGKAH 1
    steps.append({"judul": "1. Identifikasi Fungsi", "tipe": "text", "isi": "Sistem mendeteksi dua fungsi matematika dari soal:"})
    steps.append({"judul": "", "tipe": "latex", "isi": r"y_1 = " + sp.latex(y1)})
    steps.append({"judul": "", "tipe": "latex", "isi": r"y_2 = " + sp.latex(y2)})

    try:
        # LANGKAH 2
        titik_potong = sp.solve(y1 - y2, x)
        titik_real = [float(p.evalf()) for p in titik_potong if p.is_real]
        titik_real.sort()
    except Exception as e:
        return None, f"Gagal menghitung titik potong: {e}"

    if len(titik_real) < 2:
        return None, "Error: Tidak ditemukan minimal 2 titik potong real."

    a, b = titik_real[0], titik_real[1]
    steps.append({"judul": "2. Menentukan Batas Integral (Titik Potong)", "tipe": "text", "isi": 
                  f"Kita mencari nilai x di mana $y_1 = y_2$. Ditemukan perpotongan di titik:"})
    steps.append({"judul": "", "tipe": "latex", "isi": f"x = {a:.2f} \\quad \\text{{dan}} \\quad x = {b:.2f}"})

    # LANGKAH 3
    mid = (a + b) / 2
    val1 = float(y1.subs(x, mid))
    val2 = float(y2.subs(x, mid))

    if val1 > val2:
        atas, bawah = y1, y2
        ket_atas, ket_bawah = "y_1", "y_2"
    else:
        atas, bawah = y2, y1
        ket_atas, ket_bawah = "y_2", "y_1"

    steps.append({"judul": "3. Menentukan Kurva Atas & Bawah", "tipe": "text", "isi": 
                  f"Uji titik tengah $x = {mid:.2f}$:\n"
                  f"- Nilai $y_1({mid:.2f}) = {val1:.2f}$\n"
                  f"- Nilai $y_2({mid:.2f}) = {val2:.2f}$\n"
                  f"Karena ${ket_atas} > {ket_bawah}$, maka **{ket_atas} kurva atas**."})

    # LANGKAH 4
    integrand = atas - bawah
    steps.append({"judul": "4. Menyusun Integral Luas", "tipe": "text", "isi": 
                  "Rumus Luas $L = \int_{a}^{b} (y_{atas} - y_{bawah}) dx$"})
    steps.append({"judul": "", "tipe": "latex", "isi": r"L = \int_{" + f"{a:.2f}" + r"}^{" + f"{b:.2f}" + r"} (" + sp.latex(integrand) + r") \, dx"})
    
    # LANGKAH 5
    luas = sp.integrate(integrand, (x, a, b))
    steps.append({"judul": "5. Hasil Akhir", "tipe": "text", "isi": f"Luas = **{float(luas):.4f}** satuan luas"})

    return {
        "y_atas": atas, "y_bawah": bawah, "a": a, "b": b, "luas": luas, "langkah": steps
    }, None