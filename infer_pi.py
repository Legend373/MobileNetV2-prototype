import tflite_runtime.interpreter as tflite
import numpy as np
import cv2

# load model
interpreter = tflite.Interpreter("model_int8.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# capture or load image -> preprocess
img = cv2.imread("test.jpg")
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
input_type = input_details[0]['dtype']
if input_type == np.uint8:
    input_data = (img).astype(np.uint8)
else:
    input_data = (img.astype(np.float32) / 255.0).astype(np.float32)

input_data = np.expand_dims(input_data, axis=0)
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
pred = np.argmax(output, axis=1)
print("Predicted class:", pred[0])
