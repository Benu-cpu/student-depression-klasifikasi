import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

BASE = Path(__file__).parent
st.set_page_config(page_title="Klasifikasi Depresi Mahasiswa", page_icon="🎓", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(BASE / "model_depresi.pkl")
    meta = json.loads((BASE / "metadata.json").read_text())
    return model, meta


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "Student_Depression_Dataset.csv")


PERINGATAN = ("Hasil hanyalah prediksi model berdasarkan pola pada dataset, bukan penilaian "
              "kondisi kesehatan seseorang dan tidak boleh dipakai untuk diagnosis.")

model, meta = load_model()
df = load_data()
m = meta["metrik_uji"]
KETERBATASAN = f"""
- Precision {m['Precision']:.0%}: sebagian besar prediksi "Yes" keliru.
- Recall {m['Recall']:.0%}: sebagian kasus depresi tidak terdeteksi.
- Akurasi {m['Accuracy']:.0%}, lebih rendah daripada menebak "No" untuk semua data.
- `Health_condition` tidak dipakai karena diduga membocorkan jawaban.
- Hanya berdasarkan satu dataset survei; belum diuji pada kelompok mahasiswa lain.
"""

with st.sidebar:
    menu = option_menu(
        "Menu Utama",
        ["Beranda", "Dataset", "Prediksi", "Evaluasi Model"],
        icons=["house", "table", "activity", "bar-chart"],
        menu_icon="list",
        default_index=0,
    )

if menu == "Beranda":
    st.title("🎓 Klasifikasi Depresi Mahasiswa")
    st.write("Aplikasi data mining dengan tahapan **KDD** untuk mengklasifikasikan "
             "status depresi mahasiswa (Yes/No).")
    a, b, c = st.columns(3)
    a.metric("Jumlah data", f"{len(df):,}")
    b.metric("Model terpilih", meta["model_terbaik"])
    c.metric("F1-score (data uji)", f"{meta['metrik_uji']['F1']:.3f}")
    st.warning("Aplikasi ini untuk pembelajaran. " + PERINGATAN)
    st.subheader("Keterbatasan model")
    st.markdown(KETERBATASAN)

elif menu == "Dataset":
    st.title("Dataset")
    st.dataframe(df)
    kolom = st.selectbox("Lihat hubungan kolom dengan Depression", meta["kategori"].keys())
    st.bar_chart(pd.crosstab(df[kolom], df["Depression"]))

elif menu == "Prediksi":
    st.title("Prediksi Status Depresi")
    st.warning(PERINGATAN)
    with st.form("form"):
        kiri, kanan = st.columns(2)
        data = {}
        for i, fitur in enumerate(meta["fitur"]):
            kotak = kiri if i % 2 == 0 else kanan
            if fitur in meta["kategori"]:
                data[fitur] = kotak.selectbox(fitur, meta["kategori"][fitur])
            else:
                r = meta["rentang"][fitur]
                tipe = float if fitur == "CGPA" else int
                data[fitur] = kotak.number_input(
                    fitur, min_value=tipe(r["min"]), max_value=tipe(r["max"]),
                    value=tipe(r["median"]))
        kirim = st.form_submit_button("Prediksi")

    if kirim:
        x = pd.DataFrame([data])[meta["fitur"]]
        hasil = model.predict(x)[0]
        prob = model.predict_proba(x)[0, 1]
        if hasil == 1:
            st.error("Prediksi model: **kelas Yes (depresi)**")
            st.info("Ini bukan diagnosis. Jika sedang merasa berat, bicarakan dengan konselor "
                    "kampus, psikolog, atau orang yang dipercaya.")
        else:
            st.success("Prediksi model: **kelas No (tidak depresi)**")
        st.progress(float(prob), text=f"Skor model untuk kelas Yes: {prob:.1%}")

else:
    st.title("Evaluasi Model")
    st.subheader("Perbandingan metode (cross-validation pada data latih)")
    tabel = pd.DataFrame(meta["perbandingan"])
    st.dataframe(tabel, hide_index=True)
    st.bar_chart(tabel.set_index("Model")[["CV F1", "CV Recall"]], stack=False)
    st.subheader(f"Evaluasi akhir pada data uji: {meta['model_terbaik']}")
    for kotak, (nama, nilai) in zip(st.columns(5), m.items()):
        kotak.metric(nama, f"{nilai:.3f}")
    st.table(pd.DataFrame(meta["confusion_matrix"],
                          index=["Aktual No", "Aktual Yes"],
                          columns=["Prediksi No", "Prediksi Yes"]))
    st.subheader("Keterbatasan model")
    st.markdown(KETERBATASAN)
