from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve

BASE = Path(__file__).parent
st.set_page_config(page_title="Inspeksi Defek Baja", page_icon="🏭", layout="wide")
st.title("Inspeksi Defek Baja")
st.caption("Evaluasi Precision-Recall menggunakan HOG + Linear SVM")
st.info("Prototipe pembelajaran. Hasil indikatif, bukan sertifikasi inspeksi industri.")

@st.cache_resource
def load_model():
    return joblib.load(BASE / "model_hog_svm.joblib")

model = load_model()
saved = np.load(BASE / "evaluasi_test.npz")
y_test = saved["y_test"]
scores_test = saved["scores_test"]
default_threshold = float(saved["threshold_default"])

st.header("1. Pengaturan threshold")
low, high = float(scores_test.min()), float(scores_test.max())
if high > low:
    default_threshold = float(np.clip(default_threshold, low, high))
    threshold = st.slider("Geser threshold", low, high, default_threshold, step=max((high-low)/200, 0.0001))
else:
    threshold = low
    st.write("Threshold:", threshold)

pred = (scores_test >= threshold).astype(int)
precision = precision_score(y_test, pred, zero_division=0)
recall = recall_score(y_test, pred, zero_division=0)
f1 = f1_score(y_test, pred, zero_division=0)

a, b, c = st.columns(3)
a.metric("Precision", f"{precision:.3f}")
b.metric("Recall", f"{recall:.3f}")
c.metric("F1-score", f"{f1:.3f}")

st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, pred, labels=[0, 1])
fig, ax = plt.subplots()
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["Negatif", "Positif"])
ax.set_yticks([0, 1], ["Negatif", "Positif"])
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
st.pyplot(fig)
plt.close(fig)

st.subheader("Precision-Recall Curve")
p_curve, r_curve, _ = precision_recall_curve(y_test, scores_test)
fig, ax = plt.subplots()
ax.plot(r_curve[::-1], p_curve[::-1], label="PR Curve")
ax.scatter([recall], [precision], color="red", label="Threshold saat ini")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.grid(True)
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.divider()
st.header("2. Unggah dan periksa gambar")
uploaded = st.file_uploader("Pilih gambar baja", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    rgb = np.array(Image.open(uploaded).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (400, 64), interpolation=cv2.INTER_AREA)
    filtered = cv2.GaussianBlur(resized, (3, 3), 0)
    normalized = filtered.astype(np.float32) / 255.0
    features, hog_image = hog(
        normalized, orientations=9, pixels_per_cell=(8, 16),
        cells_per_block=(2, 2), block_norm="L2-Hys",
        visualize=True, feature_vector=True
    )

    score = float(model.decision_function(features.reshape(1, -1))[0])
    prediction = int(score >= threshold)

    cols = st.columns(4)
    for col, image, caption in zip(
        cols, [rgb, resized, filtered, hog_image],
        ["Gambar asli", "Resize", "Filtering", "Visualisasi HOG"]
    ):
        col.image(image, caption=caption, use_container_width=True)

    st.subheader("Hasil prediksi")
    if prediction == 1:
        st.warning("Diprediksi mengandung kelas defek target.")
    else:
        st.success("Diprediksi tidak mengandung kelas defek target.")

    st.write(f"Skor keputusan SVM: {score:.4f}")
    st.caption("Skor keputusan bukan probabilitas. Model mengklasifikasikan gambar secara keseluruhan, bukan menunjukkan lokasi piksel defek.")

    if "history" not in st.session_state:
        st.session_state.history = []

    if st.button("Simpan hasil pengujian"):
        st.session_state.history.append({
            "Nama gambar": uploaded.name,
            "Prediksi": "Positif" if prediction == 1 else "Negatif",
            "Skor SVM": score,
            "Threshold": threshold
        })
        st.success("Hasil disimpan ke histori sesi ini.")

st.divider()
st.header("3. Histori pengujian")
history = pd.DataFrame(st.session_state.get("history", []))
if not history.empty:
    st.dataframe(history, use_container_width=True)
    st.download_button(
        "Unduh histori CSV",
        history.to_csv(index=False).encode("utf-8"),
        file_name="histori_pengujian.csv",
        mime="text/csv"
    )
else:
    st.write("Belum ada gambar baru yang diuji pada sesi ini.")

st.caption("Mask pada dataset adalah anotasi asli. Aplikasi ini tidak menghasilkan mask prediksi.")
