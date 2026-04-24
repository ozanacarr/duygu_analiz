import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import tempfile
import os
import yt_dlp
import whisper
from transformers import pipeline
import subprocess
import json

# ======================
# ffmpeg PATH
# ======================
FFMPEG_DIR = r"C:\Users\MONSTER\Downloads\ffmpeg-master-latest-win64-gpl-shared\bin"
os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")

# ======================
# MODEL YÜKLEME
# ======================
@st.cache_resource
def load_models():
    # --- Yüz modeli (PyTorch ResNet50) ---
    with open("model_info.json", "r") as f:
        model_info = json.load(f)

    num_classes = model_info["num_classes"]

    face_model = models.resnet50(pretrained=False)
    in_features = face_model.fc.in_features
    face_model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.4),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )
    face_model.load_state_dict(
        torch.load("emotion_model_FINAL.pth", map_location="cpu")
    )
    face_model.eval()

    # --- Whisper ---
    whisper_model = whisper.load_model("base")

    # --- Text emotion ---
    text_emotion = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base"
    )

    return face_model, model_info["classes"], whisper_model, text_emotion


# ======================
# TRANSFORM (inference için)
# ======================
face_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ======================
# VALENCE HARİTALARI
# RAF-DB sınıf sırası: 01=surprise,02=fear,03=disgust,04=happy,05=sad,06=angry,07=neutral
# model_info.json'daki "classes" listesine göre otomatik eşleşir
# ======================
EMOTION_VALENCE = {
    'surprise': 'neutral',  'fear':    'negative',
    'disgust':  'negative', 'happy':   'positive',
    'sad':      'negative', 'angry':   'negative',
    'neutral':  'neutral'
}

TEXT_VALENCE = {
    'anger':   'negative', 'disgust':  'negative',
    'fear':    'negative', 'joy':      'positive',
    'neutral': 'neutral',  'sadness':  'negative',
    'surprise':'neutral'
}

# ======================
# YOUTUBE İNDİR
# ======================
def download_youtube(url):
    tmp_video = tempfile.mktemp(suffix=".mp4")
    ydl_opts = {'format': 'best[ext=mp4]/best', 'outtmpl': tmp_video, 'quiet': True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    if not os.path.exists(tmp_video):
        raise Exception("Video indirilemedi!")
    return tmp_video

# ======================
# SES ÇIKAR
# ======================
def extract_audio(video_path):
    audio_path = tempfile.mktemp(suffix=".wav")
    ffmpeg_exe = os.path.join(FFMPEG_DIR, "ffmpeg.exe")
    cmd = [ffmpeg_exe, "-y", "-i", video_path, "-ar", "16000", "-ac", "1", audio_path]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise Exception(result.stderr.decode())
    return audio_path

# ======================
# YÜZ ANALİZİ — PyTorch
# ======================
def analyze_face(video_path, face_model, class_names):
    cap = cv2.VideoCapture(video_path)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    emotion_counts = {name: 0 for name in class_names}
    frame_count = 0

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % 5 == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in faces:
                    # Yüzü BGR → RGB PIL Image olarak al (ResNet RGB bekler)
                    face_bgr = frame[y:y+h, x:x+w]
                    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
                    face_pil = Image.fromarray(face_rgb)

                    # Transform uygula
                    tensor = face_transform(face_pil).unsqueeze(0)  # [1,3,224,224]

                    # Tahmin
                    outputs = face_model(tensor)
                    pred_idx = outputs.argmax(dim=1).item()
                    pred_class = class_names[pred_idx]
                    emotion_counts[pred_class] += 1

            frame_count += 1

    cap.release()

    total = sum(emotion_counts.values())
    if total == 0:
        return None, None

    dominant = max(emotion_counts, key=emotion_counts.get)
    return dominant, emotion_counts

# ======================
# METİN ANALİZİ
# ======================
def analyze_text(audio_path, whisper_model, text_emotion_pipeline):
    if not os.path.exists(audio_path):
        st.warning("Ses dosyası oluşturulamadı.")
        return None, None

    if os.path.getsize(audio_path) < 4096:
        st.warning("Ses dosyası çok küçük.")
        return None, None

    try:
        import soundfile as sf
        audio_data, sr = sf.read(audio_path)
        if len(audio_data) / sr < 0.5:
            st.warning("Ses çok kısa.")
            return None, None
    except Exception as e:
        st.warning(f"Ses okunamadı: {e}")
        return None, None

    try:
        result = whisper_model.transcribe(audio_path)
        text = result["text"]
    except RuntimeError as e:
        st.warning(f"Transkripsiyon başarısız: {e}")
        return None, None

    if not text.strip():
        return None, None

    emotion_result = text_emotion_pipeline(text[:512])[0]
    return text, emotion_result['label'].lower()

# ======================
# SKOR
# ======================
def calculate_consistency(face_emotion, text_emotion):
    face_val = EMOTION_VALENCE.get(face_emotion, "neutral")
    text_val = TEXT_VALENCE.get(text_emotion, "neutral")

    if face_val == text_val:
        score = 90
    elif "neutral" in [face_val, text_val]:
        score = 60
    else:
        score = 15

    return score, face_val, text_val

# ======================
# UI
# ======================
st.title("🎭 Duygu Tutarlılık Analizi")

tab1, tab2 = st.tabs(["📁 Video Yükle", "🎥 YouTube"])

video_path = None

with tab1:
    file = st.file_uploader("Video yükle", type=["mp4", "avi", "mov"])
    if file:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(file.read())
        video_path = tmp.name

with tab2:
    url = st.text_input("YouTube URL")
    if st.button("Analiz Et"):
        video_path = download_youtube(url)

# ======================
# ANA AKIŞ
# ======================
if video_path:
    if not os.path.exists(video_path):
        st.error("Video bulunamadı!")
        st.stop()

    # 3 değer unpack et (face_model, class_names, whisper, text_emotion)
    face_model, class_names, whisper_model, text_emotion_pipe = load_models()

    col1, col2 = st.columns(2)

    with col1:
        with st.spinner("Yüz analiz ediliyor..."):
            face_emotion, face_counts = analyze_face(video_path, face_model, class_names)

    with col2:
        with st.spinner("Ses analiz ediliyor..."):
            audio_path = extract_audio(video_path)
            transcript, text_emotion_result = analyze_text(
                audio_path, whisper_model, text_emotion_pipe
            )
            if os.path.exists(audio_path):
                os.remove(audio_path)

    st.divider()

    if face_emotion and text_emotion_result:
        score, face_val, text_val = calculate_consistency(face_emotion, text_emotion_result)

        st.subheader("🎯 Tutarlılık Skoru")
        st.progress(score / 100)
        st.write(f"Skor: **{score}%**")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Yüz Duygu", face_emotion)
            st.caption(face_val)
        with col2:
            st.metric("Metin Duygu", text_emotion_result)
            st.caption(text_val)

        if transcript:
            with st.expander("📝 Transkript"):
                st.write(transcript)

        if face_counts:
            with st.expander("📊 Yüz Duygu Dağılımı"):
                total = sum(face_counts.values())
                for k, v in sorted(face_counts.items(), key=lambda x: -x[1]):
                    if total > 0:
                        st.write(f"{k}: {(v/total)*100:.1f}%")
    else:
        if not face_emotion:
            st.warning("⚠️ Videoda yüz tespit edilemedi.")
        if not text_emotion_result:
            st.warning("⚠️ Ses analiz edilemedi.")