"""
Edge AI Prototype: train small image classifier -> convert to TFLite -> quick on-device instructions.

This version loads a real dataset of recyclable items from folders:
dataset/
    plastic/
    metal/
    paper/
"""

import tensorflow as tf
import numpy as np
from pathlib import Path

# === CONFIG ===
IMG_SIZE = 96
BATCH_SIZE = 64
EPOCHS = 8
OUT_DIR = Path("edge_ai_demo_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# === DATA LOADING ===
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    labels="inferred",
    label_mode="int",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=123
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    labels="inferred",
    label_mode="int",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=123
)

# Add normalization: rescale to [0,1]
normalization = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization(x), y))
val_ds = val_ds.map(lambda x, y: (normalization(x), y))

# Prefetch for performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

print("Number of training batches:", len(train_ds))
print("Number of validation batches:", len(val_ds))

# === MODEL (lightweight MobileNetV2 head) ===
num_classes = len(train_ds.class_names)
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights=None,  # No pre-trained weights
    pooling='avg'
)
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.08)(x)
x = base(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# === TRAIN ===
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# === EVALUATE ===
loss, acc = model.evaluate(val_ds)
print("Validation accuracy:", acc)

# === SAVE KERAS MODEL ===
keras_path = OUT_DIR / "model_keras.h5"
model.save(keras_path)
print("Saved Keras model to:", keras_path)

# === TFLite conversion (float32) ===
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
float32_path = OUT_DIR / "model_float32.tflite"
with open(float32_path, "wb") as f: f.write(tflite_model)
print("Saved float32 TFLite:", float32_path)

# === INT8 QUANTIZATION (post-training) ===
def representative_gen():
    for images, _ in train_ds.unbatch().batch(100).take(10):
        yield [tf.cast(images * 255.0, tf.uint8)]

converter_q = tf.lite.TFLiteConverter.from_keras_model(model)
converter_q.optimizations = [tf.lite.Optimize.DEFAULT]
converter_q.representative_dataset = representative_gen
converter_q.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_q.inference_input_type = tf.uint8
converter_q.inference_output_type = tf.uint8

try:
    tflite_int8 = converter_q.convert()
    int8_path = OUT_DIR / "model_int8.tflite"
    with open(int8_path, "wb") as f: f.write(tflite_int8)
    print("Saved INT8 model:", int8_path)
except Exception as e:
    print("INT8 conversion failed:", e)
    int8_path = None

# === QUICK INFERENCE CHECK ===
for images, labels in val_ds.take(1):
    preds = model.predict(images)
    preds = np.argmax(preds, axis=1)
    print("true:", labels.numpy()[:12])
    print("pred:", preds[:12])

# === WRITE REPORT ===
report = f"""# Edge AI Prototype Report
Dataset: Custom dataset loaded from 'dataset/' folder.
Classes: {', '.join(train_ds.class_names)}
Model: MobileNetV2 (feature extractor) + Dense head
Input size: {IMG_SIZE}x{IMG_SIZE}, epochs={EPOCHS}
Validation accuracy: {acc:.4f}

Files:
- {keras_path.name}
- {float32_path.name}
- {int8_path.name if int8_path else 'INT8_CONVERSION_FAILED'}
"""
report_path = OUT_DIR / "report.md"
with open(report_path, "w") as f: f.write(report)
print("Report written to:", report_path)

print("Done. Check the folder:", OUT_DIR)
