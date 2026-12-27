import argparse
import numpy as np
import tensorflow as tf

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--model", default="outputs/face_mask_cnn.keras")
args = p.parse_args()

model = tf.keras.models.load_model(args.model)
img = tf.keras.utils.load_img(args.image, target_size=(128, 128))
x = tf.keras.utils.img_to_array(img)[None, ...]
prob = float(model.predict(x, verbose=0)[0][0])
# Keras directory labels are alphabetically ordered: with_mask is class 0,
# without_mask is class 1. The sigmoid probability represents class index 1.
label = "without_mask" if prob >= 0.5 else "with_mask"
confidence = prob if prob >= 0.5 else 1 - prob
print(f"Prediction: {label} | confidence: {confidence:.2%}")
