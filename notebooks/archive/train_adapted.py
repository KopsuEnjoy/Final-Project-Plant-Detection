"""
train_adapted.py
================
Warm-Start Joint Domain Adaptation for EfficientNetB0.

Warm-starts from 'outputs/models/efficientnet_extra_trained.keras' (already trained
on Internal Train + Extra PlantDoc data), and performs deep fine-tuning on the 
joint multi-domain dataset:
  1. Internal Train Split (9,376 images)
  2. Extra PlantDoc Training Set (722 images)
  3. 15% Central Java Potato Split (194 images)
Total: 10,292 images.

Features:
  - Bulletproof Checkpointing & Atomic Auto-Resume:
      * Saves last_model.keras at every epoch end.
      * Saves best_model.keras whenever val_loss improves.
      * Saves training_state.json atomically via temporary file replacement.
      * Automatically resumes from exact epoch if interrupted.
  - Multi-Environment Support (Google Colab vs. Local Workspace).
  - Evaluates on unseen 85% Central Java Potato (1,102 images) and 100% PlantDoc (102 images).
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. MULTI-ENVIRONMENT PATH RESOLVER
# ==============================================================================
if os.path.exists("/content/dataset"):
    DATASET_PATH = "/content/dataset"
    CSV_PATH = "/content/split_dataset.csv"
    OUTPUT_BASE = "/content/drive/MyDrive/Dataset_finpro_AI/outputs"
else:
    DATASET_PATH = os.path.abspath("Dataset_finpro_AI")
    CSV_PATH = os.path.join(DATASET_PATH, "split_dataset.csv")
    OUTPUT_BASE = os.path.join(DATASET_PATH, "outputs")

MODEL_DIR = os.path.join(OUTPUT_BASE, "models")
RESULT_DIR = os.path.join(OUTPUT_BASE, "results")
EFFNET_EVAL_DIR = os.path.join(RESULT_DIR, "efficientnet_evaluation")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "efficientnet_adapted_checkpoint")
CLASS_NAMES_PATH = os.path.join(OUTPUT_BASE, "class_names.json")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(EFFNET_EVAL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR = 1e-5
DROPOUT_RATE = 0.3
AUTOTUNE = tf.data.AUTOTUNE

def resolve_image_path(p):
    if os.path.exists(p):
        return p
    if str(p).startswith("/content/dataset/"):
        rel = str(p)[len("/content/dataset/"):].replace("/", os.sep)
        cand = os.path.join(DATASET_PATH, rel)
        if os.path.exists(cand):
            return cand
    if str(p).startswith("/content/drive/MyDrive/Dataset_finpro_AI/"):
        rel = str(p)[len("/content/drive/MyDrive/Dataset_finpro_AI/"):].replace("/", os.sep)
        cand = os.path.join(DATASET_PATH, rel)
        if os.path.exists(cand):
            return cand
    return p

# ==============================================================================
# 2. LOAD DATASET & CANONICAL CLASSES
# ==============================================================================
print("Loading canonical classes and dataset splits...")
if not os.path.exists(CSV_PATH):
    fallback_csv = os.path.join(DATASET_PATH, "split_dataset(2).csv")
    if os.path.exists(fallback_csv):
        CSV_PATH = fallback_csv

df = pd.read_csv(CSV_PATH)
df['split'] = df['split'].astype(str).str.lower().str.strip()
df['canonical_label'] = df['canonical_label'].astype(str).str.strip().str.rstrip('0123456789')
df['canonical_label'] = df['canonical_label'].replace({'Tomato___early_blight': 'Tomato___Early_blight'})
df['image_path'] = df['image_path'].apply(resolve_image_path)

if os.path.exists(CLASS_NAMES_PATH):
    with open(CLASS_NAMES_PATH, "r") as f:
        classes = json.load(f)
else:
    classes = sorted(df['canonical_label'].unique())
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(classes, f, indent=4)

num_classes = len(classes)
class_to_idx = {name: i for i, name in enumerate(classes)}
idx_to_class = {i: name for name, i in class_to_idx.items()}
df['label_idx'] = df['canonical_label'].map(class_to_idx)

train_df = df[df['split'] == 'train'].copy()
val_df = df[df['split'] == 'val'].copy()
test_df = df[df['split'] == 'test'].copy()

print(f"Internal Dataset: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

# ==============================================================================
# 3. EXTERNAL DATASETS PREPARATION (Strictly Leakage-Free)
# ==============================================================================
# A. Central Java Potato (ExternalTest/Phytopthora, Fungi, Healthy)
cj_records = []
ext_base = os.path.join(DATASET_PATH, "ExternalTest")
potato_folders = {
    "Phytopthora": "Potato___Late_blight",
    "Fungi": "Potato___Early_blight",
    "Healthy": "Potato___healthy"
}
for folder, label in potato_folders.items():
    fp = os.path.join(ext_base, folder)
    if os.path.exists(fp):
        for img in os.listdir(fp):
            if img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                full_img_p = os.path.join(fp, img)
                cj_records.append({
                    "image_path": full_img_p,
                    "canonical_label": label,
                    "source": "central_java_potato",
                    "label_idx": class_to_idx[label]
                })

df_central_java = pd.DataFrame(cj_records)
print(f"Central Java Potato Found: {len(df_central_java)} images.")

# Stratified Split: 15% Train, 85% Eval
cj_train, cj_eval = train_test_split(
    df_central_java,
    test_size=0.85,
    random_state=42,
    stratify=df_central_java['canonical_label']
)
cj_train = cj_train.copy()
cj_train['split'] = 'train'
cj_eval = cj_eval.copy()
cj_eval['split'] = 'eval'

# B. PlantDoc Extra Training Data (Extra dataset For training (plant doc))
extra_records = []
extra_train_dir = None
for item in os.listdir(DATASET_PATH):
    p = os.path.join(DATASET_PATH, item)
    if os.path.isdir(p) and "extra" in item.lower():
        extra_train_dir = p
        break

extra_class_mapping = {
    'Corn rust leaf': 'Corn___Common_rust',
    'Corn Gray leaf spot': 'Corn___Gray_leaf_spot',
    'grape leaf black rot': 'Grape___Black_rot',
    'grape leaf': 'Grape___healthy',
    'Potato leaf early blight': 'Potato___Early_blight',
    'Potato leaf late blight': 'Potato___Late_blight',
    'Tomato Early blight leaf': 'Tomato___Early_blight',
    'Tomato leaf': 'Tomato___healthy',
    'Tomato leaf late blight': 'Tomato___Late_blight'
}

if extra_train_dir and os.path.exists(extra_train_dir):
    for root, dirs, files in os.walk(extra_train_dir):
        images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        if images:
            folder_name = os.path.basename(root)
            if folder_name in extra_class_mapping:
                can_lbl = extra_class_mapping[folder_name]
                for img in images:
                    extra_records.append({
                        "image_path": os.path.join(root, img),
                        "canonical_label": can_lbl,
                        "split": "train",
                        "label_idx": class_to_idx[can_lbl]
                    })

df_extra_mapped = pd.DataFrame(extra_records)
print(f"Extra PlantDoc Training Images Mapped: {len(df_extra_mapped)} images.")

# C. PlantDoc Evaluation Data (ExternalTest/Test eksternal) - 100% UNTOUCHED for testing
plantdoc_eval_dir = os.path.join(DATASET_PATH, "ExternalTest", "Test eksternal")
def map_plantdoc_filename_to_class(filename):
    fn = filename.lower()
    if "corn" in fn or "maize" in fn:
        if "rust" in fn: return "Corn___Common_rust"
        elif "gray" in fn or "grey" in fn or "spot" in fn: return "Corn___Gray_leaf_spot"
        else: return "Corn___healthy"
    if "grape" in fn:
        if "black" in fn or "rot" in fn: return "Grape___Black_rot"
        elif "esca" in fn or "measles" in fn or "isariopsis" in fn: return "Grape___Esca_(Black_Measles)"
        else: return "Grape___healthy"
    if "potato" in fn:
        if "early" in fn or "fungi" in fn: return "Potato___Early_blight"
        elif "late" in fn or "blight" in fn or "phytopthora" in fn: return "Potato___Late_blight"
        else: return "Potato___healthy"
    if "tomato" in fn:
        if "early" in fn: return "Tomato___Early_blight"
        elif "late" in fn: return "Tomato___Late_blight"
        else: return "Tomato___healthy"
    return "Tomato___healthy"

pd_eval_records = []
if os.path.exists(plantdoc_eval_dir):
    for f in os.listdir(plantdoc_eval_dir):
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            c_lbl = map_plantdoc_filename_to_class(f)
            pd_eval_records.append({
                "image_path": os.path.join(plantdoc_eval_dir, f),
                "canonical_label": c_lbl,
                "source": "plantdoc",
                "label_idx": class_to_idx[c_lbl]
            })

df_plantdoc = pd.DataFrame(pd_eval_records)
print(f"PlantDoc Evaluation Images: {len(df_plantdoc)} images.")

# D. Form Unified Joint Training Set
train_df_adapted = pd.concat([train_df, cj_train, df_extra_mapped], ignore_index=True)
print("\n" + "=" * 60)
print(f"TOTAL ADAPTED TRAINING DATASET: {len(train_df_adapted)} images")
print(f"  - Internal Train      : {len(train_df)}")
print(f"  - Central Java (15%)  : {len(cj_train)}")
print(f"  - PlantDoc Extra      : {len(df_extra_mapped)}")
print(f"EVALUATION DATASETS:")
print(f"  - Internal Test       : {len(test_df)}")
print(f"  - Central Java Unseen : {len(cj_eval)} (85%)")
print(f"  - PlantDoc External   : {len(df_plantdoc)} (100%)")
print("=" * 60 + "\n")

# Compute class weights
y_train_all = train_df_adapted['label_idx'].values
classes_present = np.unique(y_train_all)
weights = compute_class_weight('balanced', classes=classes_present, y=y_train_all)
class_weight_dict = {cls: float(w) for cls, w in zip(classes_present, weights)}

# ==============================================================================
# 4. TENSORFLOW DATA GENERATORS
# ==============================================================================
def load_image(image_path, label):
    img = tf.io.read_file(image_path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    return img, label

def create_dataset(dataframe, training=False, seed=42):
    paths = dataframe["image_path"].values
    labels = dataframe["label_idx"].values.astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(dataframe), 10000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(AUTOTUNE)
    return ds

# ==============================================================================
# 5. ATOMIC CHECKPOINT CALLBACK
# ==============================================================================
state_path = os.path.join(CHECKPOINT_DIR, "training_state.json")
last_model_path = os.path.join(CHECKPOINT_DIR, "last_model.keras")
best_model_path = os.path.join(CHECKPOINT_DIR, "best_model.keras")

class AtomicCheckpointCallback(tf.keras.callbacks.Callback):
    def __init__(self, state_file, last_path, best_path, initial_epoch=0, best_val_loss=np.inf):
        super().__init__()
        self.state_file = state_file
        self.last_path = last_path
        self.best_path = best_path
        self.initial_epoch = initial_epoch
        self.best_val_loss = best_val_loss

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get("val_loss")
        total_epoch = self.initial_epoch + epoch + 1

        # 1. Save last epoch model
        self.model.save(self.last_path)

        # 2. Save best model if validation loss improved
        improved = False
        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = float(val_loss)
            self.model.save(self.best_path)
            improved = True
            print(f"\n[CHECKPOINT] ⭐ Val Loss improved to {self.best_val_loss:.4f}! Best model saved.")

        # 3. Atomically write JSON state
        state_data = {
            "epoch": total_epoch,
            "best_val_loss": self.best_val_loss,
            "completed": False
        }
        tmp_file = self.state_file + ".tmp"
        with open(tmp_file, "w") as f:
            json.dump(state_data, f, indent=4)
        os.replace(tmp_file, self.state_file)

def load_checkpoint_state():
    if os.path.exists(state_path):
        try:
            with open(state_path, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning reading state: {e}")
    return {"epoch": 0, "best_val_loss": float("inf"), "completed": False}

# ==============================================================================
# 6. WARM-START MODEL INITIALIZATION & TRAINING
# ==============================================================================
def get_warm_start_model():
    # If checkpoint exists, resume from last_model.keras
    if os.path.exists(last_model_path):
        print(f"[RESUME] Found existing checkpoint model at '{last_model_path}'")
        return tf.keras.models.load_model(last_model_path)
    
    # Warm-start from extra-trained EfficientNetB0
    extra_trained_path = os.path.join(MODEL_DIR, "efficientnet_extra_trained.keras")
    if os.path.exists(extra_trained_path):
        print(f"[WARM-START] Initializing from '{extra_trained_path}'...")
        model = tf.keras.models.load_model(extra_trained_path)
    else:
        print("[INIT] Building EfficientNetB0 backbone from ImageNet...")
        inputs = tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.20),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.20),
            tf.keras.layers.RandomTranslation(height_factor=0.1, width_factor=0.1)
        ], name="heavy_data_augmentation")
        x = aug(inputs)
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            include_top=False,
            weights="imagenet"
        )
        feat_extractor = tf.keras.Model(inputs=backbone.input, outputs=backbone.output, name="efficientnet_base")
        feat_extractor.trainable = False
        x = feat_extractor(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(DROPOUT_RATE)(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="plant_disease_efficientnet")

    # Unfreeze the top 60 layers for deep fine-tuning (except BatchNormalization)
    try:
        base_model = model.get_layer("efficientnet_base")
        base_model.trainable = True
        for layer in base_model.layers:
            layer.trainable = False
        for layer in base_model.layers[-60:]:
            if not isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True
    except Exception as e:
        print(f"Notice on layer unfreezing: {e}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ==============================================================================
# 7. EVALUATION HELPER
# ==============================================================================
def evaluate_model(model, dataframe, output_dir, experiment_name):
    os.makedirs(output_dir, exist_ok=True)
    dataset = create_dataset(dataframe, training=False)
    y_true = dataframe["label_idx"].values
    
    probabilities = model.predict(dataset, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n[{experiment_name.upper()}] Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")

    report = classification_report(
        y_true, y_pred,
        labels=list(range(num_classes)),
        target_names=classes,
        zero_division=0
    )
    report_file = os.path.join(output_dir, f"{experiment_name}_report.txt")
    with open(report_file, "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix - {experiment_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{experiment_name}_confusion_matrix.png"), dpi=200)
    plt.close()

    # Save predictions CSV
    pred_df = dataframe.copy()
    pred_df["predicted_idx"] = y_pred
    pred_df["predicted_label"] = [idx_to_class[i] for i in y_pred]
    pred_df["confidence"] = np.max(probabilities, axis=1)
    pred_df.to_csv(os.path.join(output_dir, f"{experiment_name}_predictions.csv"), index=False)

    return {"experiment": experiment_name, "accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1}

# ==============================================================================
# 8. MAIN TRAINING & EVALUATION PIPELINE
# ==============================================================================
def main():
    state = load_checkpoint_state()
    current_epoch = state.get("epoch", 0)
    best_loss = state.get("best_val_loss", float("inf"))
    is_completed = state.get("completed", False)

    final_model_path = os.path.join(MODEL_DIR, "efficientnet_adapted_final.keras")

    if is_completed and os.path.exists(final_model_path):
        print(f"\n[STATUS] Training already marked as completed. Loading '{final_model_path}'...")
        model = tf.keras.models.load_model(final_model_path)
    else:
        print(f"\n=== STARTING / RESUMING ADAPTED EFFICIENTNET TRAINING ===")
        print(f"Current Epoch   : {current_epoch} / {FINE_TUNE_EPOCHS}")
        print(f"Best Val Loss   : {best_loss:.4f}")

        model = get_warm_start_model()

        adapted_train_ds = create_dataset(train_df_adapted, training=True, seed=123)
        adapted_val_ds = create_dataset(val_df, training=False)

        checkpoint_cb = AtomicCheckpointCallback(
            state_file=state_path,
            last_path=last_model_path,
            best_path=best_model_path,
            initial_epoch=current_epoch,
            best_val_loss=best_loss
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        )

        remaining_epochs = max(0, FINE_TUNE_EPOCHS - current_epoch)
        if remaining_epochs > 0:
            model.fit(
                adapted_train_ds,
                validation_data=adapted_val_ds,
                epochs=FINE_TUNE_EPOCHS,
                initial_epoch=current_epoch,
                class_weight=class_weight_dict,
                callbacks=[checkpoint_cb, early_stopping]
            )

        # Save as final adapted model
        if os.path.exists(best_model_path):
            best_model = tf.keras.models.load_model(best_model_path)
            best_model.save(final_model_path)
            model = best_model
        else:
            model.save(final_model_path)

        # Mark completed
        with open(state_path, "w") as f:
            json.dump({"epoch": FINE_TUNE_EPOCHS, "best_val_loss": checkpoint_cb.best_val_loss, "completed": True}, f, indent=4)
        print(f"\n[SUKSES] Training complete! Final model saved at '{final_model_path}'")

    # ==========================================================================
    # 9. COMPREHENSIVE UNBIASED EVALUATION
    # ==========================================================================
    print("\n" + "=" * 60)
    print("RUNNING UNBIASED EVALUATION ACROSS ALL DOMAINS")
    print("=" * 60)

    # 1. Internal Test Set
    res_int = evaluate_model(model, test_df, EFFNET_EVAL_DIR, "efficientnet_internal")

    # 2. Central Java Potato Unseen 85% Split
    res_cj = evaluate_model(model, cj_eval, EFFNET_EVAL_DIR, "efficientnet_central_java")

    # 3. PlantDoc External 100% Test Set
    res_pd = evaluate_model(model, df_plantdoc, EFFNET_EVAL_DIR, "efficientnet_plantdoc")

    # Summary table
    summary_df = pd.DataFrame([res_int, res_cj, res_pd])
    summary_csv = os.path.join(EFFNET_EVAL_DIR, "efficientnet_evaluation_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("\n=== FINAL EVALUATION SUMMARY ===")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
