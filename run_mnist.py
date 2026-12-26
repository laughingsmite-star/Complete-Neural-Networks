# -*- coding: utf-8 -*-
"""Execute the exact TensorFlow MNIST model and persist real measured results."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

tf.random.set_seed(42)
np.random.seed(42)
print("TensorFlow version:", tf.__version__)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1,
    verbose=2,
)

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
predictions = model.predict(x_test[:10], verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print(f"TEST_LOSS={test_loss:.4f}")
print(f"TEST_ACC={test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
print("PREDICTED:", predicted_labels.tolist())
print("ACTUAL:   ", y_test[:10].tolist())

out_path = Path(__file__).resolve().parents[1] / "assets" / "data" / "mnist_results.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "tf_version": tf.__version__,
    "train_count": int(len(x_train)),
    "test_count": int(len(x_test)),
    "val_count": int(len(x_train) * 0.1),
    "param_count": int(model.count_params()),
    "epochs": 5,
    "batch_size": 32,
    "history": {
        "loss": [float(v) for v in history.history["loss"]],
        "accuracy": [float(v) for v in history.history["accuracy"]],
        "val_loss": [float(v) for v in history.history["val_loss"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
    },
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "samples": [
        {
            "index": int(i),
            "actual": int(y_test[i]),
            "predicted": int(predicted_labels[i]),
            "probs": [float(p) for p in predictions[i]],
            "image": [[float(px) for px in row] for row in x_test[i]],
        }
        for i in range(10)
    ],
}
out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print("Saved verified results to", out_path)
