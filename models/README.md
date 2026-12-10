# Earlier EfficientNetB0 models

These are the two intermediate models that `notebooks/CodeV2.1 (Current).ipynb` loads and evaluates
but does not train. They were trained in an earlier notebook (CodeV2 Old, not included in this repo).
The final model is `github_streamlit/Model/efficientnet_adapted_v4_noleak.keras`.

| File | Original name on Drive | Saved | Used in CodeV2.1 |
|---|---|---|---|
| `efficientnet_v1_adapted_final.keras` | `outputs/models/efficientnet_adapted_final.keras` | 21 Nov 2026 | V1 evaluation (lab, Central Java, PlantDoc) |
| `efficientnet_extra_trained.keras` | `outputs/models/efficientnet_extra_trained.keras` | 20 Nov 2026 | "Extra Trained" evaluation on PlantDoc |

Both were saved with Keras 3.13.2 and load with Keras 3.13 to 3.16.

## V1 on the same Central Java test photos as V3 and V4

CodeV2.1 evaluates V1 on all 1,296 Central Java photos, while V3 and V4 are evaluated on the 1,102
photos they never trained on. Using V1's saved predictions, restricted to those same 1,102 photos:

| Photos | V1 accuracy |
|---|---|
| All 1,296 | 78.0% (1,011/1,296) |
| The 1,102 test photos used for V3/V4 | 77.9% (858/1,102), 95% CI 75.3–80.2% |
| The other 194 photos | 78.9% (153/194) |

V1 was trained with 15% of the Central Java photos. Re-running the notebook's split
(`train_test_split(test_size=0.85, random_state=42, stratify=label)`) on the photo order from V1's evaluation
gives exactly the same 1,102 test photos that V3 and V4 use, so V1's 15% is almost certainly these 194 photos.
V1 is no more accurate on them than on the 1,102 it never saw, so including them barely changes its score.
The fair comparison on Central Java is V1 77.9%, V3 74.4%, V4 77.6%.
