import json
import os

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

from gradcam import get_gradcam_heatmap, superposition_gradcam

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "efficientnet_adapted_v4_noleak.keras"
# Look in this folder first (for a Hugging Face Space), then in the repo's github_streamlit/Model
MODEL_DIRS = [
    os.path.join(APP_DIR, "Model"),
    os.path.join(APP_DIR, "..", "github_streamlit", "Model"),
]
MODEL_DIR = next(d for d in MODEL_DIRS if os.path.exists(os.path.join(d, MODEL_NAME)))
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

# Nested EfficientNetB0 backbone, used as the Grad-CAM target
GRADCAM_LAYER = "efficientnet_base"
CONFIDENCE_THRESHOLD = 0.60

model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    classes = json.load(f)


def pretty(name):
    return name.replace("___", " - ").replace("_", " ")


def analyze(image):
    if image is None:
        return None, None, "Unggah gambar daun terlebih dahulu."

    image = image.convert("RGB")
    # EfficientNetB0 rescales internally, so feed raw 0-255 float32 pixels at 224x224
    arr = np.array(image.resize((224, 224)), dtype=np.float32)
    tensor = np.expand_dims(arr, axis=0)

    preds = model.predict(tensor, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    confidence = float(preds[pred_idx])
    scores = {pretty(c): float(p) for c, p in zip(classes, preds)}

    if confidence < CONFIDENCE_THRESHOLD:
        msg = (
            f"⚠️ **Gambar tidak didukung atau kurang jelas.** Keyakinan model terlalu rendah "
            f"({confidence:.2%} < {CONFIDENCE_THRESHOLD:.0%}), jadi sistem tidak memberi diagnosis. "
            "Unggah foto satu daun yang lebih fokus dan jelas (Jagung, Anggur, Kentang, atau Tomat)."
        )
        return scores, None, msg

    heatmap = get_gradcam_heatmap(
        tensor, model, last_conv_layer_name=GRADCAM_LAYER, pred_index=pred_idx
    )
    overlay = superposition_gradcam(image, heatmap)
    msg = (
        f"### {pretty(classes[pred_idx])}\n"
        f"Tingkat keyakinan: **{confidence:.2%}**\n\n"
        "ℹ️ Hasil ini hanya indikasi awal. Untuk diagnosis yang akurat, konsultasikan dengan "
        "penyuluh atau ahli pertanian setempat."
    )
    return scores, overlay, msg


demo = gr.Interface(
    fn=analyze,
    inputs=gr.Image(type="pil", label="Unggah Gambar Daun"),
    outputs=[
        gr.Label(num_top_classes=3, label="Prediksi"),
        gr.Image(label="Grad-CAM (area yang diperhatikan model)"),
        gr.Markdown(),
    ],
    title="🍃 Plant Leaf Disease Classification System",
    description=(
        "Deteksi penyakit daun **Jagung, Anggur, Kentang, dan Tomat** dengan "
        "EfficientNetB0 Transfer Learning. Peta panas Grad-CAM menunjukkan area daun "
        "yang paling diperhatikan model."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
