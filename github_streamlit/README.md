# Plant Leaf Disease Classifier

Streamlit prototype: 12-class leaf disease classifier (Corn, Grape, Potato, Tomato)
on an ImageNet-adapted EfficientNetB0, with Grad-CAM heatmaps.

Model: `Model/efficientnet_adapted_v4_noleak.keras` (V4, retrained after removing 48 training
photos that duplicated PlantDoc test photos). It was saved with Keras 3.15.1, so it needs
`keras>=3.15` (older Keras fails to load it).

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`
