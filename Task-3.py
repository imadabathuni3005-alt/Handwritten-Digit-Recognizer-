import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

import numpy as np
from tensorflow.keras.datasets import mnist # pyright: ignore[reportMissingImports]
from tensorflow.keras.preprocessing import image # pyright: ignore[reportMissingImports]
import matplotlib.pyplot as plt

print("=" * 50)
print("HANDWRITTEN DIGIT RECOGNIZER")
print("=" * 50)

# Load Dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0

# Build Model
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

# Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining Model...\n")

# Train Model
model.fit(
    X_train,
    y_train,
    epochs=5,
    validation_split=0.1,
    verbose=1
)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)
print(f"Test Accuracy : {accuracy*100:.2f}%")

# Random Test
sample = np.random.randint(0, len(X_test))

prediction = model.predict(
    X_test[sample].reshape(1, 28, 28),
    verbose=0
)

predicted_digit = np.argmax(prediction)

print("\nDIGIT ANALYSIS")
print("-" * 25)
print(f"Actual Digit    : {y_test[sample]}")
print(f"Predicted Digit : {predicted_digit}")

if predicted_digit == y_test[sample]:
    print("Result          : CORRECT")
else:
    print("Result          : WRONG")

# Test Custom Image
try:
    img = image.load_img(
        "digit.png",
        color_mode="grayscale",
        target_size=(28, 28)
    )

    img_array = image.img_to_array(img)
    img_array = 255 - img_array
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28)

    prediction = model.predict(img_array, verbose=0)

    digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    print("\n" + "=" * 50)
    print("NEW HANDWRITTEN DIGIT TEST")
    print("=" * 50)
    print(f"Predicted Digit : {digit}")
    print(f"Confidence      : {confidence:.2f}%")
    print("=" * 50)

except FileNotFoundError:
    print("\nNo handwritten image found.")
    print("Save your image as 'digit.png'")

# Save Model
model.save("digit_recognizer.keras")

print("\nModel Saved : digit_recognizer.keras")
print("=" * 50)