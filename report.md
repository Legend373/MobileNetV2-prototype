# Edge AI Prototype — Recyclables Classifier

**Project goal:** Train a lightweight classifier for recyclable items, convert to TensorFlow Lite, and test on an edge device (Raspberry Pi).

## Dataset
- Source: *Your own photos* (or demo used: CIFAR-10 subset mapped to 3 demo classes).
- Classes: plastic, metal, paper (3 classes).
- Train samples: <TRAIN_SAMPLES>
- Test samples: <TEST_SAMPLES>
- Preprocessing: resize to 96x96, normalize to [0,1], simple augmentations (flip, rotation).

## Model
- Architecture: MobileNetV2 (feature extractor, no pre-trained weights in demo) + Dropout + Dense softmax.
- Input size: 96x96x3
- Epochs: 8
- Optimizer: Adam 1e-3

## Training results
- Final training accuracy: <TRAIN_ACC>
- Final validation accuracy: <VAL_ACC>
- Test accuracy: <TEST_ACC>
- Confusion matrix: (attach after evaluation)

## TFLite artifacts
- Keras model: model_keras.h5
- TFLite float32: model_float32.tflite
- TFLite int8 quantized: model_int8.tflite
- Sizes: float32 = <BYTES_FLOAT>, int8 = <BYTES_INT8>

## On-device performance (Raspberry Pi 4, 4GB) — measured
- Average inference time (float32): <MS_FLOAT32> ms/image
- Average inference time (int8): <MS_INT8> ms/image

## Deployment steps
1. Convert model to TFLite (script included).
2. Copy `model_int8.tflite` to the Pi (SCP/USB).
3. Install tflite runtime: `pip install tflite-runtime` (use appropriate wheel if needed).
4. Run `infer_pi.py` to test single images or camera stream.
5. For production: wrap inference in a service (systemd) or lightweight Flask API for networked devices.

## Recommendations & next steps
- Collect a larger, balanced dataset for each recyclable category (several hundred images per class).
- Use quantization-aware training to preserve accuracy after INT8 quantization.
- Consider model distillation or smaller backbones (MobileNetV3 small) if you need <50ms inference.
- Add on-device logging and an easy method to re-label misclassifications for future re-training.

