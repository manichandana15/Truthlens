import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATASET_PATH = "audio_dataset"
N_MFCC = 40
EPOCHS = 10
BATCH_SIZE = 16

X, y = [], []
classes = ["real", "fake"]

print("📥 Loading Audio Dataset...")

for label, cls in enumerate(classes):
    class_path = os.path.join(DATASET_PATH, cls)
    for file in os.listdir(class_path):
        path = os.path.join(class_path, file)
        audio, sr = librosa.load(path, sr=22050, duration=3)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        mfcc = np.mean(mfcc.T, axis=0)
        X.append(mfcc)
        y.append(label)

X = np.array(X)[..., np.newaxis, np.newaxis]
y = np.array(y)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    Conv2D(32, (3,1), activation="relu", input_shape=(N_MFCC,1,1)),
    MaxPooling2D((2,1)),
    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

print("🚀 Training Audio CNN...")
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS)

# Evaluation
print("\n📊 Evaluating Audio CNN...")
y_pred = (model.predict(X_val) > 0.5).astype(int).flatten()

accuracy = accuracy_score(y_val, y_pred)
cm = confusion_matrix(y_val, y_pred)
report = classification_report(y_val, y_pred, target_names=["Real", "Fake"])

print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report)
print(f"Accuracy: {accuracy * 100:.2f}%")

os.makedirs("models", exist_ok=True)
model.save("models/audio_fake_model.h5")
print("✅ Audio Model Saved")