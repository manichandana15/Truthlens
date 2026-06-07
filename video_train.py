import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    Flatten, TimeDistributed, GlobalAveragePooling1D
)
from tensorflow.keras.utils import Sequence
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ===============================
# CONFIG
# ===============================
DATASET_PATH = "video_dataset"
IMG_SIZE = 224
FRAMES_PER_VIDEO = 8
EPOCHS = 10
BATCH_SIZE = 1
MODEL_PATH = "models/video_deepfake_model.h5"
THRESHOLD = 0.5

# ===============================
# COLLECT VIDEO FOLDERS
# ===============================
def collect_video_folders(dataset_path):
    data = []
    classes = ["real", "fake"]

    for label, cls in enumerate(classes):
        cls_path = os.path.join(dataset_path, cls)

        if not os.path.exists(cls_path):
            continue

        for source in os.listdir(cls_path):
            source_path = os.path.join(cls_path, source)
            if not os.path.isdir(source_path):
                continue

            for video in os.listdir(source_path):
                video_path = os.path.join(source_path, video)
                if os.path.isdir(video_path):
                    data.append((video_path, label))

    return data

# ===============================
# DATA GENERATOR
# ===============================
class VideoFrameGenerator(Sequence):
    def __init__(self, video_paths, batch_size=BATCH_SIZE, shuffle=True):
        self.video_paths = video_paths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.video_paths) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.video_paths)

    def __getitem__(self, idx):
        batch = self.video_paths[idx * self.batch_size:(idx + 1) * self.batch_size]
        X, y = [], []

        for video_path, label in batch:
            frames = sorted([
                f for f in os.listdir(video_path)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))
            ])

            if len(frames) == 0:
                continue

            step = max(len(frames) // FRAMES_PER_VIDEO, 1)
            selected = frames[::step][:FRAMES_PER_VIDEO]

            video_frames = []
            for f in selected:
                img_path = os.path.join(video_path, f)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype(np.float32) / 255.0
                video_frames.append(img)

            if len(video_frames) == 0:
                continue

            while len(video_frames) < FRAMES_PER_VIDEO:
                video_frames.append(video_frames[-1])

            X.append(video_frames)
            y.append(label)

        return np.array(X, dtype=np.float32), np.array(y)

# ===============================
# PREPARE DATA
# ===============================
print("📥 Preparing dataset paths...")
data = collect_video_folders(DATASET_PATH)

if len(data) == 0:
    raise ValueError("❌ No video data found. Check dataset structure.")

train_data, val_data = train_test_split(
    data, test_size=0.2, random_state=42
)

train_gen = VideoFrameGenerator(train_data)
val_gen = VideoFrameGenerator(val_data, shuffle=False)

print("Training videos:", len(train_data))
print("Validation videos:", len(val_data))

# ===============================
# MODEL
# ===============================
model = Sequential([
    TimeDistributed(
        Conv2D(32, (3, 3), activation="relu"),
        input_shape=(FRAMES_PER_VIDEO, IMG_SIZE, IMG_SIZE, 3)
    ),
    TimeDistributed(MaxPooling2D()),

    TimeDistributed(Conv2D(64, (3, 3), activation="relu")),
    TimeDistributed(MaxPooling2D()),

    TimeDistributed(Flatten()),
    GlobalAveragePooling1D(),

    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# TRAIN MODEL
# ===============================
print("🚀 Training started...")
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS
)

# ===============================
# EVALUATION METRICS
# ===============================
print("\n📊 Evaluating Model...")

y_true = []
y_pred = []
y_prob = []

for i in range(len(val_gen)):
    X_batch, y_batch = val_gen[i]
    if len(X_batch) == 0:
        continue

    probs = model.predict(X_batch, verbose=0).flatten()
    preds = (probs > THRESHOLD).astype(int)

    y_true.extend(y_batch)
    y_pred.extend(preds)
    y_prob.extend(probs)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

# Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
cm = confusion_matrix(y_true, y_pred)

confidence = np.mean(np.maximum(y_prob, 1 - y_prob)) * 100

print("\n📌 Confusion Matrix:")
print(cm)

print("\n📌 Classification Report:")
print(classification_report(y_true, y_pred, target_names=["Real", "Fake"]))

print("\n📌 Performance Metrics:")
print(f"Accuracy   : {accuracy * 100:.2f}%")
print(f"Precision  : {precision * 100:.2f}%")
print(f"Recall     : {recall * 100:.2f}%")
print(f"F1-Score   : {f1 * 100:.2f}%")
print(f"Confidence : {confidence:.2f}%")

# ===============================
# SAVE MODEL
# ===============================
os.makedirs("models", exist_ok=True)
model.save(MODEL_PATH)
print("\n✅ Model saved:", MODEL_PATH)

# ===============================
# PREDICT FROM VIDEO
# ===============================
def predict_from_video(video_path):
    model = load_model(MODEL_PATH)
    frames = extract_frames_from_video(video_path)
    frames = np.expand_dims(frames, axis=0)

    score = model.predict(frames, verbose=0)[0][0]
    result = "FAKE" if score > THRESHOLD else "REAL"
    confidence = max(score, 1 - score) * 100

    print(f"{result} ({confidence:.2f}%)")
    return result, confidence

# ===============================
# FRAME EXTRACTION FOR TESTING
# ===============================
def extract_frames_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total // FRAMES_PER_VIDEO, 1)

    for i in range(FRAMES_PER_VIDEO):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frame = frame.astype(np.float32) / 255.0
        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise ValueError("❌ Unable to extract frames from video.")

    while len(frames) < FRAMES_PER_VIDEO:
        frames.append(frames[-1])

    return np.array(frames, dtype=np.float32)

# ===============================
# TEST
# ===============================
"""
predict_from_video("sample.mp4")
"""