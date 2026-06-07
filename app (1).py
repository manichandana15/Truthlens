from flask import Flask, request, jsonify, session, redirect, render_template
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import tensorflow as tf
import numpy as np
import cv2
import os
import uuid
import librosa
from datetime import datetime

# ================= APP =================
app = Flask(__name__)
app.secret_key = "truthlens-secret"

# ================= CONFIG =================
UPLOAD_FOLDER = "uploads"
IMG_SIZE = 224
FRAMES_PER_VIDEO = 20
THRESHOLD = 0.5
N_MFCC = 40

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================= DATABASE =================
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///truthlens.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# ================= MODELS =================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80))
    email = db.Column(db.String(120), unique=True)
    password = db.Column(db.String(200))
    xp = db.Column(db.Integer, default=0)

class Detection(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer)
    filename = db.Column(db.String(200))
    file_type = db.Column(db.String(20))
    result = db.Column(db.String(10))
    confidence = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# ================= LOAD MODELS =================
image_model = tf.keras.models.load_model("models/image_model.h5", compile=False)
audio_model = tf.keras.models.load_model("models/audio_fake_model.h5", compile=False)

# ================= HELPERS =================
def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def extract_frames(path):
    cap = cv2.VideoCapture(path)
    frames, count = [], 0

    while len(frames) < FRAMES_PER_VIDEO:
        ret, frame = cap.read()
        if not ret:
            break

        if count % 5 == 0:
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = frame.astype("float32") / 255.0
            frames.append(frame)

        count += 1

    cap.release()
    return np.array(frames)

def preprocess_audio(path):
    audio, sr = librosa.load(path, sr=22050, duration=3)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    mfcc = np.mean(mfcc.T, axis=0)
    return mfcc.reshape(1, N_MFCC, 1, 1)

# ================= AUTH =================
@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json()

    if not data:
        return jsonify(error="Invalid request")

    if User.query.filter_by(email=data.get("email")).first():
        return jsonify(error="User already exists")

    user = User(
        username=data.get("username"),
        email=data.get("email"),
        password=generate_password_hash(data.get("password"))
    )

    db.session.add(user)
    db.session.commit()

    return jsonify(success=True)

@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json()

    user = User.query.filter_by(email=data.get("email")).first()

    if not user or not check_password_hash(user.password, data.get("password")):
        return jsonify(error="Invalid credentials")

    session["user_id"] = user.id
    session["username"] = user.username

    return jsonify(success=True)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

# ================= UI ROUTES (UNCHANGED) =================
@app.route("/")
def login_ui():
    if "user_id" in session:
        return redirect("/dashboard")
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect("/")
    return render_template("dashboard.html", username=session["username"])

@app.route("/history-ui")
def history_ui():
    if "user_id" not in session:
        return redirect("/")
    records = Detection.query.filter_by(user_id=session["user_id"]).order_by(Detection.created_at.desc()).all()
    return render_template("history.html", records=records, username=session["username"])

@app.route("/admin-ui")
def admin_ui():
    if "user_id" not in session:
        return redirect("/")
    total = Detection.query.count()
    real = Detection.query.filter_by(result="REAL").count()
    fake = Detection.query.filter_by(result="FAKE").count()
    return render_template("admin.html", total=total, real=real, fake=fake, username=session["username"])

@app.route("/leaderboard")
def leaderboard():
    users = User.query.order_by(User.xp.desc()).limit(10).all()
    return render_template("leaderboard.html", users=users, username=session.get("username", "Guest"))

# ================= PREDICTIONS (FROM CODE 1) =================

@app.route("/predict-image", methods=["POST"])
def predict_image():
    if "user_id" not in session:
        return jsonify(error="Unauthorized")

    file = request.files.get("image")
    if not file:
        return jsonify(error="No file")

    path = os.path.join(UPLOAD_FOLDER, str(uuid.uuid4()) + ".jpg")
    file.save(path)

    p = float(image_model.predict(preprocess_image(path))[0][0])
    result = "REAL" if p > THRESHOLD else "FAKE"
    confidence = round(max(p, 1 - p) * 100, 2)

    db.session.add(Detection(
        user_id=session["user_id"],
        filename=os.path.basename(path),
        file_type="image",
        result=result,
        confidence=confidence
    ))
    db.session.commit()

    os.remove(path)
    return jsonify(result=result, confidence=confidence)


@app.route("/predict-video", methods=["POST"])
def predict_video():
    if "user_id" not in session:
        return jsonify(error="Unauthorized")

    file = request.files.get("video")
    if not file:
        return jsonify(error="No file")

    path = os.path.join(UPLOAD_FOLDER, str(uuid.uuid4()) + ".mp4")
    file.save(path)

    frames = extract_frames(path)
    score = float(np.mean(image_model.predict(frames)))

    result = "REAL" if score > THRESHOLD else "FAKE"
    confidence = round(max(score, 1 - score) * 100, 2)

    db.session.add(Detection(
        user_id=session["user_id"],
        filename=os.path.basename(path),
        file_type="video",
        result=result,
        confidence=confidence
    ))
    db.session.commit()

    os.remove(path)
    return jsonify(result=result, confidence=confidence)


@app.route("/predict-audio", methods=["POST"])
def predict_audio():
    if "user_id" not in session:
        return jsonify(error="Unauthorized")

    file = request.files.get("audio")
    if not file:
        return jsonify(error="No file")

    path = os.path.join(UPLOAD_FOLDER, str(uuid.uuid4()) + ".wav")
    file.save(path)

    p = float(audio_model.predict(preprocess_audio(path))[0][0])
    result = "FAKE" if p > THRESHOLD else "REAL"
    confidence = round(max(p, 1 - p) * 100, 2)

    db.session.add(Detection(
        user_id=session["user_id"],
        filename=os.path.basename(path),
        file_type="audio",
        result=result,
        confidence=confidence
    ))
    db.session.commit()

    os.remove(path)
    return jsonify(result=result, confidence=confidence)


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)