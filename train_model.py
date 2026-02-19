import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import pickle
import os
import matplotlib.pyplot as plt

DATA_PATH = "data/dataset.csv"
MODEL_PATH = "gesture_model.h5"
LABEL_PATH = "data/labels.pkl"

os.makedirs("model", exist_ok=True)

data = pd.read_csv(DATA_PATH, header=None)

data = data.sample(frac=1).reset_index(drop=True)

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

print("Total Samples:", len(X))
print("Gestures:", np.unique(y))

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

with open(LABEL_PATH, "wb") as f:
    pickle.dump(encoder, f)

num_classes = len(np.unique(y_encoded))

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation="relu", input_shape=(63,)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(128, activation="elu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64,activation="gelu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=60,
    batch_size=32,
    validation_data=(X_test, y_test)
)

loss, acc = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", acc)

y_pred = np.argmax(model.predict(X_test), axis=1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

model.save(MODEL_PATH)

print("\nModel Saved at:", MODEL_PATH)
print(data.iloc[:, -1].value_counts())

plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.legend()
plt.title("Training Accuracy")
plt.show()
