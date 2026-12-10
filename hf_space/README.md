---
title: Plant Leaf Disease Classifier
emoji: 🍃
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# Plant Leaf Disease Classifier

Single-stage, 12-class leaf disease classifier (Corn, Grape, Potato, Tomato) built on an
ImageNet-adapted EfficientNetB0, with Grad-CAM heatmaps.

Predictions below 60% confidence are rejected as unsupported or unclear. Results are an early
indication only; confirm diagnoses with a local agricultural extension officer.

## Running it

The app loads `Model/efficientnet_adapted_v4_noleak.keras` from this folder, or from
`../github_streamlit/Model/` when run inside the repo. For a Hugging Face Space, copy the
`Model/` folder from `github_streamlit/` next to `app.py` before uploading.

```bash
pip install -r requirements.txt gradio
python app.py
```
