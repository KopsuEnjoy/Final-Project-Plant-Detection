# Archive: earlier versions

These are kept for the project history only. They are **not** the final results.

| File | What it is |
|---|---|
| `CodeV2 (Old).ipynb` | Earlier V2 pipeline (saves `efficientnet_adapted_v2.keras`). |
| `CodeV2.1 Refined.ipynb` | A cleaned-up draft of V2.1 that was never run end to end. |
| `CodeV3 (claude).ipynb` | Variant of the V2 pipeline, edited with AI assistance. |
| `CodeV4_combined.ipynb` | Experiment combining V2, V3 (Keras) and a PyTorch model in one notebook. This "V4" is **not** the final V4 no-leak model. |
| `TestCode.ipynb` | Test copy of the V2 pipeline. |
| `train_adapted.py` | Warm-start script that trained the V3 adapted model. |

**Warning:** V3 (and `train_adapted.py`) trained on 722 PlantDoc images, 48 of which were
renamed / resized / colour-inverted copies of PlantDoc *test* photos. Its PlantDoc score
(51.0%) is inflated by that leak. The final model is V4, trained in
`../Retrain_V4_NoLeak.ipynb` with those 48 photos removed (PlantDoc 46.1%).
The submitted notebooks are `../CodeV2.1 (Current).ipynb` and `../Retrain_V4_NoLeak.ipynb`.
