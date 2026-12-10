# Plant Leaf Disease Detection (Final Project)

A 12-class leaf disease classifier for corn, grape, potato and tomato leaves (healthy plus two
diseases each), built with transfer learning on EfficientNetB0, with Grad-CAM heatmaps and a 60%
confidence threshold that refuses unclear photos.

## What is in this repo

| Folder | Contents |
|---|---|
| `github_streamlit/` | Streamlit app (`app.py`, `gradcam.py`) and the final model `Model/efficientnet_adapted_v4_noleak.keras` |
| `web_app/` | The same model running fully in the browser (ONNX Runtime Web). Open `index.html`; photos never leave the device |
| `notebooks/CodeV2.1 (Current).ipynb` | Original experiments: MobileNetV2 baseline and EfficientNetB0 models up to V3 |
| `notebooks/Retrain_V4_NoLeak.ipynb` | Final model (V4): duplicate check, retraining and evaluation |
| `notebooks/archive/` | Earlier notebooks and the V3 training script, kept for history (see its README) |
| `hf_space/` | Gradio version of the app for a Hugging Face Space (uses the same V4 model) |
| `hf_space_docker_option/` | Dockerfile to run the Streamlit app as a Docker Space |

## Results (model V4)

| Test set | Photos | Accuracy | 95% interval (Wilson) |
|---|---|---|---|
| Lab photos (internal test) | 2,006 | 95.5% | 94.5–96.3% |
| Central Java potato field photos | 1,102 | 77.6% | 75.0–80.0% |
| PlantDoc web photos (original labels) | 102 | 46.1% | 36.7–55.7% |

For comparison, the MobileNetV2 baseline trained on lab photos only scored about 96.6% on lab
photos but 35.3% on the Central Java photos.

## Why V4

The earlier model (V3) was trained with 48 PlantDoc photos that were also in the PlantDoc test set.
Roboflow had renamed, resized and sometimes colour-inverted the test copies, so a filename check
missed them; a perceptual-hash comparison found them. V4 removes those photos and is retrained.
PlantDoc accuracy went from 51.0% (V3) to 46.1% (V4); the other test sets were barely affected.

## Known limitations

- The model cannot say "none of these": leaves from other plants are often answered with high
  confidence, and a confidence threshold alone does not fix this.
- Results come from a single training run (one seed) and small external test sets.
- PlantDoc labels are the dataset's original labels and some look wrong.

The datasets are not included in this repo.

## Rebuilding the browser model

After retraining, run from the repo root:

```
python web_app/tools/export_to_browser.py github_streamlit/Model/efficientnet_adapted_v4_noleak.keras
```
