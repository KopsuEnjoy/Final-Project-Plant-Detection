import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image
from gradcam import get_gradcam_heatmap, superposition_gradcam

# Page configuration
st.set_page_config(
    page_title="Plant Leaf Disease Classifier",
    page_icon="🍃",
    layout="centered"
)

# Multi-environment path resolver: first existing candidate wins.
# Local paths are resolved relative to this file, so the app works from any working directory
# (laptop, Hugging Face Space, or Colab).
APP_DIR = os.path.dirname(os.path.abspath(__file__))

def resolve_existing_path(*candidates):
    for path in candidates:
        full = path if os.path.isabs(path) else os.path.join(APP_DIR, path)
        if os.path.exists(full):
            return full
    first = candidates[0]
    return first if os.path.isabs(first) else os.path.join(APP_DIR, first)

MODEL_PATH = resolve_existing_path(
    "Model/efficientnet_adapted_v4_noleak.keras",
    "efficientnet_adapted_v4_noleak.keras",
    "Dataset_finpro_AI/outputs/models/efficientnet_adapted_v4_noleak.keras",
    "/content/drive/MyDrive/Dataset_finpro_AI/outputs/models/efficientnet_adapted_v4_noleak.keras",
)

CLASS_NAMES_PATH = resolve_existing_path(
    "Model/class_names.json",
    "class_names.json",
    "Dataset_finpro_AI/outputs/class_names.json",
    "/content/drive/MyDrive/Dataset_finpro_AI/outputs/class_names.json",
)

# Nested backbone layer inside the EfficientNetB0 model, used as the Grad-CAM target
GRADCAM_LAYER = "efficientnet_base"

CONFIDENCE_THRESHOLD = 0.60


def show_full_width_image(img, caption):
    # Newer Streamlit uses width="stretch"; older versions (e.g. a hosted
    # Streamlit SDK pinned to an earlier release) only know use_container_width.
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:
        st.image(img, caption=caption, use_container_width=True)

@st.cache_resource
def load_classifier_model():
    if os.path.exists(MODEL_PATH):
        try:
            return tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None

@st.cache_data
def load_class_names():
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

# App Header
st.title("🍃 Plant Leaf Disease Classification System")
st.markdown(
    "Aplikasi Single-Stage Deep Learning (**EfficientNetB0 Transfer Learning**) "
    "untuk mendeteksi penyakit daun tanaman **Jagung, Anggur, Kentang, dan Tomat**."
)

model = load_classifier_model()
classes = load_class_names()

if model is None or not classes:
    st.error(
        f"Model atau class_names.json tidak ditemukan!\n"
        f"- Target Model: `{MODEL_PATH}`\n"
        f"- Target Classes: `{CLASS_NAMES_PATH}`\n"
        f"Pastikan file model telah tersedia."
    )
else:
    st.success("✅ Model Klasifikasi Penyakit Daun Berhasil Dimuat!")

    # File uploader
    uploaded_file = st.file_uploader(
        "Unggah Gambar Daun (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        show_full_width_image(image, caption="Gambar Daun yang Diunggah")

        # Preprocessing for 224x224. EfficientNetB0 rescales internally,
        # so the model takes raw 0-255 float32 pixels.
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_tensor = np.expand_dims(img_array, axis=0)

        with st.spinner("Menganalisis kondisi daun..."):
            preds = model.predict(img_tensor, verbose=0)
            pred_idx = int(np.argmax(preds[0]))
            confidence = float(preds[0][pred_idx])
            predicted_class = classes[pred_idx] if pred_idx < len(classes) else f"Class {pred_idx}"

        st.markdown("---")

        # Confidence Threshold Check
        if confidence < CONFIDENCE_THRESHOLD:
            st.warning("⚠️ **Gambar Tidak Didukung atau Kurang Jelas**")
            st.write(
                f"Tingkat keyakinan model terlalu rendah (**{confidence:.2%}** < {CONFIDENCE_THRESHOLD:.0%}). "
                "Sistem menolak memberikan diagnosa pasti untuk menghindari kesalahan prediksi. "
                "Silakan unggah foto daun tunggal yang lebih fokus dan jelas (Jagung, Anggur, Kentang, atau Tomat)."
            )
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    label="Kondisi / Penyakit Terdeteksi",
                    value=predicted_class.replace("___", " - ")
                )
            with col2:
                st.metric(
                    label="Tingkat Keyakinan (Confidence)",
                    value=f"{confidence:.2%}"
                )

            # Grad-CAM Visualization
            st.subheader("🎯 Visualisasi Area Deteksi (Grad-CAM)")
            st.caption(
                "Peta panas (heatmap) menunjukkan area daun yang paling diperhatikan "
                "oleh model dalam mengambil keputusan klasifikasi."
            )

            try:
                heatmap = get_gradcam_heatmap(
                    img_tensor,
                    model,
                    last_conv_layer_name=GRADCAM_LAYER,
                    pred_index=pred_idx
                )
                superimposed = superposition_gradcam(image, heatmap)
                show_full_width_image(
                    superimposed,
                    caption=f"Grad-CAM Heatmap: {predicted_class.replace('___', ' - ')}"
                )
            except Exception as e:
                st.info(f"Visualisasi Grad-CAM tidak dapat dimuat: {e}")

        # Agricultural Advisory Disclaimer
        st.info(
            "ℹ️ **Disclaimer:** Hasil analisis sistem ini merupakan indikasi medis/pertanian awal. "
            "Untuk penanganan dan verifikasi diagnosis tanaman yang akurat, konsultasikan dengan penyuluh atau ahli pertanian setempat."
        )
