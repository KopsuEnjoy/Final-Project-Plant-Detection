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
| `notebooks/Uji_Luar_Cakupan_V4.ipynb` | Out-of-scope test: 147 leaves from plants/diseases outside the 12 classes |
| `results/` | Outputs of the V4 notebooks: summary CSV, reports, confusion matrices, predictions, out-of-scope results, and `leak_check/` (the duplicate photos found) |
| `tools/` | Colab cell that compares the external test photos with the lab folders |
| `models/` | The earlier EfficientNetB0 V1 model that CodeV2.1 evaluates but does not train |
| `hf_space/` | Gradio version of the app for a Hugging Face Space (uses the same V4 model) |
| `hf_space_docker_option/` | Dockerfile to run the Streamlit app as a Docker Space |

## Where to start (for reviewers)

1. `notebooks/CodeV2.1 (Current).ipynb`: the original full pipeline (MobileNetV2 baseline, EfficientNetB0 up to V3).
2. `notebooks/Retrain_V4_NoLeak.ipynb`: the final model. Finds and removes the leaked PlantDoc photos, retrains, evaluates on 3 test sets, and runs the out-of-scope test (section 13).
3. `results/`: every number in the tables below comes from these files.

The notebooks were run on Google Colab (GPU) with the dataset on Google Drive. The datasets are not in this repo.

## Results (model V4)

| Test set | Photos | Accuracy | 95% interval (Wilson) |
|---|---|---|---|
| Lab photos (internal test) | 2,006 | 95.5% | 94.5–96.3% |
| Central Java potato field photos | 1,102 | 77.6% | 75.0–80.0% |
| PlantDoc web photos (original labels) | 90 | 43.3% | 33.6–53.6% |

PlantDoc is scored on 90 of its 102 test photos: the other 12 turned out to also be in the lab
folders (see "Why V4"). With those 12 included the score is 46.1% (47/102). Clean confusion matrix:
`results/plantdoc_v4_confusion_matrix_90_clean.png`; per-class report:
`results/efficientnet_v4_plantdoc_90_clean_report.txt`.

For comparison, the MobileNetV2 baseline trained on the lab folders only (whose training split includes 563
of the 877 PlantWildV2 field photos) scored about 96% on lab
photos (95.6–96.6% over 3 seeds) but only 21–35% on the Central Java photos.

![Accuracy of every model on the 3 test sets](results/all_versions_comparison_chart.png)

The chart (last cell of `CodeV2.1 (Current).ipynb`) compares all four models. Read it with these caveats:
MobileNetV2 was tested on all 1,296 Central Java photos (it never saw any of them); V1 was trained on
15 of the 102 PlantDoc test photos, so its PlantDoc bar uses the other 87; V3's PlantDoc result is
inflated by the leak described below. The chart's PlantDoc bars use all 102 test photos (V4: 46.1%),
not the 90 clean ones. On the Central Java photos V1 (77.9%) and V4 (77.6%) are
practically equal.

## Data

| Data | Photos | Used for |
|---|---|---|
| Lab folders (12 classes): PlantVillage plus 877 PlantWildV2 field photos in the 6 disease classes PlantWildV2 shares with us | 13,382: 9,376 train / 2,000 val / 2,006 test (PlantWildV2: 563 / 264 / 50) | Training, validation, internal test. The split is the dataset's own `Train`/`Val`/`Test` folders (about 70/15/15), listed in `split_dataset.csv` |
| Central Java potato photos ([Mendeley](https://data.mendeley.com/datasets/ptz377bwb8)) | 1,296 (Fungi 748, Phytopthora 347, Healthy 201) | 194 (15%, stratified, `random_state=42`) for training, 1,102 for testing |
| PlantDoc web photos | 674 extra training photos (722 minus 48 duplicates) + 90 test photos (102 minus 12 also found in the lab folders) | Training and external test |

Class mapping for the Central Java photos: `Phytopthora` → Potato Late blight, `Healthy` → Potato
healthy, `Fungi` → Potato Early blight. The last one is an assumption: the dataset's "Fungi" class
covers fungal diseases in general, and early blight is only one of them.

## Training (V4)

EfficientNetB0 with ImageNet weights, input 224×224, augmentation (flip, rotation, zoom, contrast,
shift), dropout 0.3, balanced class weights, batch 32. Phase 1 trains only the new head (up to 10
epochs, learning rate 1e-3, early stopping patience 3). Phase 2 unfreezes the top 60 layers except
BatchNorm (up to 10 epochs, learning rate 1e-5, patience 4). One run, seed 123. The checkpoint with
the lowest validation loss (lab photos) is kept.

## Why V4

The earlier model (V3) was trained with 48 PlantDoc photos that were also in the PlantDoc test set.
Roboflow had renamed, resized and sometimes colour-inverted the test copies, so a filename check
missed them; a perceptual-hash comparison found them. V4 removes those photos and is retrained.
PlantDoc accuracy went from 51.0% (V3) to 46.1% (V4); the other test sets were barely affected.

A second check (`tools/check_test_vs_lab_overlap_colab.py`, same perceptual hash, distance ≤ 6)
compared every external test photo with all 13,382 lab photos:

- Central Java: 0 of 1,102 test photos have a copy in the lab folders.
- PlantDoc: 12 of 102 test photos do (7 in lab train, 4 in lab val, 1 in lab test), listed in
  `results/leak_check/plantdoc_test_vs_lab_overlap.csv`. All 12 lab copies are among the 877 PlantWildV2 photos
  (in this copy of PlantWildV2 most files are named like `corn_rust_google_0018.jpg`). The most likely
  reason is that PlantDoc and PlantWildV2 were both collected from the web.

The model was not retrained: 11 photos out of about 10,000 training photos would not change it
measurably. Instead the 12 photos are left out of the PlantDoc test, giving 43.3% (39/90).

## Out-of-scope test (V4)

147 photos of leaves the model was never trained on (apple, cherry, strawberry, other tomato diseases, ...):

| | V4 | V3 |
|---|---|---|
| Rejected by the 60% threshold | 59 (40%) | 46 (31%) |
| Still answered | 88 (60%) | 101 (69%) |
| Answered with at least 90% confidence | 39 (27%) | 44 (30%) |

The 95% intervals overlap, so V4 is not clearly better here. The threshold is not an out-of-scope detector.

## Known limitations

- The model cannot say "none of these": leaves from other plants are often answered with high
  confidence, and a confidence threshold alone does not fix this.
- Results come from a single training run (one seed) and small external test sets.
- PlantDoc labels are the dataset's original labels and some look wrong. Two photos labelled healthy
  have file names that name a disease (septoria leaf spot, bacterial leaf streak).
- The Central Java "Fungi" photos are labelled Early blight (see Data), which may not hold for every photo.
- The best checkpoint is chosen on lab validation photos, not on field photos.
- The perceptual-hash checks cover PlantDoc train vs test and both external test sets vs the lab
  folders. Lab train vs lab test and the 194 vs 1,102 Central Java photos have not been checked for
  near-duplicates.

The datasets are not included in this repo.

## Rebuilding the browser model

After retraining, run from the repo root:

```
python web_app/tools/export_to_browser.py github_streamlit/Model/efficientnet_adapted_v4_noleak.keras
```
