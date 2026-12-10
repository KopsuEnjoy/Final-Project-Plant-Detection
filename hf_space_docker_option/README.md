---
title: Plant Leaf Disease Classifier
emoji: 🍃
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 8501
pinned: false
---

# Plant Leaf Disease Classifier

Streamlit prototype for a single-stage, 12-class leaf disease classifier
(Corn, Grape, Potato, Tomato) built on an ImageNet-adapted EfficientNetB0.

- Model: `Model/efficientnet_adapted_v4_noleak.keras`
- Labels: `Model/class_names.json`
- Predictions below 60% confidence are rejected as unsupported or unclear.
- Grad-CAM heatmaps show which parts of the leaf the model focused on.

Results are an early indication only. Confirm diagnoses with a local agricultural extension officer.

## How to use

This folder holds only the Docker wrapper. To deploy, copy `Dockerfile` and `requirements.txt`
into a folder together with `github_streamlit/app.py`, `github_streamlit/gradcam.py` and
`github_streamlit/Model/`, then push that folder to a Docker Space.
