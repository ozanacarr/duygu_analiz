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
# SAYFA AYARI
# ======================
st.set_page_config(
    page_title="Duygu Tutarlılık Analizi",
    page_icon="🎭",
    layout="wide"
)

# ======================
# ffmpeg PATH
# ======================
FFMPEG_DIR = r"C:\Users\MONSTER\Downloads\ffmpeg-master-latest-win64-gpl-shared\bin"
os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")

# ======================
# RAF-DB LABEL MAPPING
# Klasörler sıralı: 01=surprise, 02=fear, 03=disgust, 04=happy, 05=sad, 06=angry, 07=neutral
# ======================
RAFDB_MAP = {
    "01": "surprise", "02": "fear",    "03": "disgust",
    "04": "happy",    "05": "sad",     "06": "angry",
    "07": "neutral",
    # Alternatif format (model_info.json'da "1","2"... olabilir)
    "1": "surprise",  "2": "fear",     "3": "disgust",
    "4": "happy",     "5": "sad",      "6": "angry",
    "7": "neutral"
}

# ======================
# VALENCE / AROUSAL HARİTASI
# Her duygu için (valence, arousal) — Russell's Circumplex Model
# valence: -1 (negatif) → +1 (pozitif)
# arousal: -1 (düşük)   → +1 (yüksek)
# ======================
FACE_VA = {
    "surprise": ( 0.2,  0.8),
    "fear":     (-0.6,  0.7),
    "disgust":  (-0.7,  0.3),
    "happy":    ( 0.8,  0.5),
    "sad":      (-0.7, -0.5),
    "angry":    (-0.6,  0.8),
    "neutral":  ( 0.0,  0.0),
}

TEXT_VA = {
    "anger":    (-0.6,  0.8),
    "disgust":  (-0.7,  0.3),
    "fear":     (-0.6,  0.7),
    "joy":      ( 0.8,  0.5),
    "neutral":  ( 0.0,  0.0),
    "sadness":  (-0.7, -0.5),
    "surprise": ( 0.2,  0.8),
}

# ======================
# MODEL YÜKLEME
# ======================
@st.cache_resource
def load_models():
    with open("model_info.json", "r") as f:
        model_info = json.load(f)

    num_classes = model_info["num_classes"]
    class_names = [RAFDB_MAP.get(c, c) for c in model_info["classes"]]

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

    whisper_model = whisper.load_model("base")

    text_emotion = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base"
    )

    return face_model, class_names, whisper_model, text_emotion


# ======================
# TRANSFORM — eğitimle birebir aynı
# Eğitimde: Resize(244,244) → RandomCrop(224)
# Inference: Resize(244,244) → CenterCrop(224)
# ======================
face_transform = transforms.Compose([
    transforms.Resize((244, 244)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ======================
# YOUTUBE İNDİR
# ======================
def download_youtube(url):
    tmp_video = tempfile.mktemp(suffix=".mp4")
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': tmp_video,
        'quiet': True
    }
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
    cmd = [
        ffmpeg_exe, "-y", "-i", video_path,
        "-ar", "16000", "-ac", "1", audio_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise Exception(result.stderr.decode())
    return audio_path

# ======================
# YÜZ TESPİT + CROP (RAF-DB uyumlu padding)
# ======================
def detect_and_crop_face(frame, face_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,   # 1.3'ten düşürüldü — küçük yüzleri kaçırmıyoruz
        minNeighbors=4,
        minSize=(60, 60)
    )
    crops = []
    for (x, y, w, h) in faces:
        # RAF-DB tarzı tight crop — hafif padding
        pad = int(0.15 * min(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)
        face_bgr = frame[y1:y2, x1:x2]
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        crops.append(Image.fromarray(face_rgb))
    return crops

# ======================
# BELİRLİ ZAMAN ARALIĞINDA YÜZ DUYGUSUNU AL
# Soft voting: prob toplamı → daha kararlı sonuç
# ======================
def get_face_emotion_in_range(cap, fps, start_sec, end_sec, face_model, class_names, face_cascade):
    start_frame = int(start_sec * fps)
    end_frame   = int(end_sec   * fps)

    emotion_scores = {name: 0.0 for name in class_names}
    face_found = False

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_idx = start_frame
    sample_interval = max(1, int(fps / 3))  # saniyede ~3 frame

    with torch.no_grad():
        while frame_idx <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (frame_idx - start_frame) % sample_interval == 0:
                crops = detect_and_crop_face(frame, face_cascade)
                for face_pil in crops:
                    tensor  = face_transform(face_pil).unsqueeze(0)
                    outputs = face_model(tensor)
                    probs   = torch.softmax(outputs, dim=1)[0]
                    for i, name in enumerate(class_names):
                        emotion_scores[name] += probs[i].item()
                    face_found = True

            frame_idx += 1

    if not face_found:
        return None, None

    total = sum(emotion_scores.values())
    emotion_probs = {k: v / total for k, v in emotion_scores.items()}
    dominant = max(emotion_probs, key=emotion_probs.get)
    return dominant, emotion_probs

# ======================
# VALENcE-AROUSAL UZAKLIĞINDAN TUTARLILIK SKORU
# İki duygunun VA uzayındaki Öklid uzaklığı → 0-100 skor
# Maksimum mümkün uzaklık: sqrt(4+4) ≈ 2.83
# ======================
def va_consistency_score(face_emotion, text_emotion):
    fv, fa = FACE_VA.get(face_emotion, (0.0, 0.0))
    tv, ta = TEXT_VA.get(text_emotion, (0.0, 0.0))

    distance = np.sqrt((fv - tv)**2 + (fa - ta)**2)
    max_dist  = np.sqrt(8)  # teorik maksimum

    score = max(0, 100 - (distance / max_dist) * 100)
    return round(score, 1), distance

# ======================
# SEGMENT BAZLI ANALİZ
# ======================
def analyze_segments(video_path, whisper_model, text_pipeline, face_model, class_names):
    # --- Ses çıkar ve transkript al ---
    audio_path = extract_audio(video_path)

    try:
        import soundfile as sf
        audio_data, sr = sf.read(audio_path)
        if len(audio_data) / sr < 0.5:
            st.warning("Ses çok kısa.")
            return None
    except Exception as e:
        st.warning(f"Ses okunamadı: {e}")
        return None

    result = whisper_model.transcribe(audio_path, word_timestamps=False)
    segments = result.get("segments", [])

    if os.path.exists(audio_path):
        os.remove(audio_path)

    if not segments:
        st.warning("Transkript segmenti bulunamadı.")
        return None

    # --- Video için cap ve fps ---
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    segment_results = []

    progress = st.progress(0)
    status   = st.empty()

    for i, seg in enumerate(segments):
        start = seg["start"]
        end   = seg["end"]
        text  = seg["text"].strip()

        if not text:
            continue

        status.text(f"Segment {i+1}/{len(segments)} analiz ediliyor... ({start:.1f}s - {end:.1f}s)")
        progress.progress((i + 1) / len(segments))

        # Metin duygusu
        try:
            text_result   = text_pipeline(text[:512])[0]
            text_emotion  = text_result["label"].lower()
            text_conf     = text_result["score"]
        except Exception:
            text_emotion  = "neutral"
            text_conf     = 0.0

        # Yüz duygusu (o zaman aralığındaki frame'ler)
        face_emotion, face_probs = get_face_emotion_in_range(
            cap, fps, start, end, face_model, class_names, face_cascade
        )

        if face_emotion is None:
            face_emotion = "neutral"
            face_probs   = {name: 0.0 for name in class_names}
            face_probs["neutral"] = 1.0

        # Tutarlılık skoru
        score, distance = va_consistency_score(face_emotion, text_emotion)

        segment_results.append({
            "start":        start,
            "end":          end,
            "text":         text,
            "face_emotion": face_emotion,
            "face_probs":   face_probs,
            "text_emotion": text_emotion,
            "text_conf":    text_conf,
            "score":        score,
            "distance":     distance,
        })

    cap.release()
    progress.empty()
    status.empty()

    return segment_results

# ======================
# GENEL SKOR HESAPLA
# ======================
def compute_overall_score(segment_results):
    if not segment_results:
        return 0.0

    # Segment uzunluğuna göre ağırlıklı ortalama
    total_weight = 0.0
    weighted_sum = 0.0
    for seg in segment_results:
        weight = seg["end"] - seg["start"]
        weighted_sum += seg["score"] * weight
        total_weight += weight

    if total_weight == 0:
        return 0.0

    return round(weighted_sum / total_weight, 1)

# ======================
# RENK — skor → renk
# ======================
def score_color(score):
    if score >= 70:
        return "#2ecc71"   # yeşil
    elif score >= 40:
        return "#f39c12"   # turuncu
    else:
        return "#e74c3c"   # kırmızı

# ======================
# UI
# ======================
st.title("🎭 Duygu Tutarlılık Analizi")
st.caption("Video'daki yüz ifadesi ile konuşma metninin duygusal tutarlılığını segment bazlı analiz eder.")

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
    if st.button("İndir ve Analiz Et"):
        with st.spinner("Video indiriliyor..."):
            video_path = download_youtube(url)

# ======================
# ANA AKIŞ
# ======================
if video_path:
    if not os.path.exists(video_path):
        st.error("Video bulunamadı!")
        st.stop()

    face_model, class_names, whisper_model, text_emotion_pipe = load_models()

    st.divider()
    st.subheader("🔍 Analiz Yapılıyor...")

    segment_results = analyze_segments(
        video_path, whisper_model, text_emotion_pipe, face_model, class_names
    )

    if not segment_results:
        st.error("Analiz tamamlanamadı. Videoda ses veya yüz bulunamadı.")
        st.stop()

    overall = compute_overall_score(segment_results)

    st.divider()

    # --- Genel Skor ---
    st.subheader("🎯 Genel Tutarlılık Skoru")
    col_score, col_info = st.columns([1, 2])

    with col_score:
        color = score_color(overall)
        st.markdown(
            f"""
            <div style="
                background: {color}22;
                border: 3px solid {color};
                border-radius: 16px;
                padding: 24px;
                text-align: center;
            ">
                <div style="font-size: 3rem; font-weight: 800; color: {color};">
                    {overall}%
                </div>
                <div style="font-size: 0.9rem; color: #888; margin-top: 4px;">
                    Tutarlılık Skoru
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_info:
        consistent   = sum(1 for s in segment_results if s["score"] >= 70)
        inconsistent = sum(1 for s in segment_results if s["score"] <  40)
        mixed        = len(segment_results) - consistent - inconsistent

        st.metric("Toplam Segment",   len(segment_results))
        st.metric("✅ Tutarlı",       consistent,   help="Skor ≥ 70")
        st.metric("⚠️ Karışık",      mixed,         help="40 ≤ Skor < 70")
        st.metric("❌ Tutarsız",      inconsistent,  help="Skor < 40")

    st.divider()

    # --- Segment Detayları ---
    st.subheader("📋 Segment Bazlı Analiz")

    for i, seg in enumerate(segment_results):
        sc    = seg["score"]
        color = score_color(sc)

        with st.expander(
            f"[{seg['start']:.1f}s – {seg['end']:.1f}s]  "
            f"Yüz: **{seg['face_emotion']}** | "
            f"Metin: **{seg['text_emotion']}** | "
            f"Skor: **{sc}%**",
            expanded=(sc < 40)   # tutarsız segmentler açık başlar
        ):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**💬 Metin**")
                st.write(seg["text"])
                st.caption(f"Duygu: `{seg['text_emotion']}` ({seg['text_conf']*100:.0f}% güven)")

            with col2:
                st.markdown("**😐 Yüz İfadesi**")
                st.metric("Dominant", seg["face_emotion"])
                # Top 3 yüz duygusu
                top3 = sorted(
                    seg["face_probs"].items(),
                    key=lambda x: -x[1]
                )[:3]
                for emotion, prob in top3:
                    st.caption(f"{emotion}: {prob*100:.1f}%")

            with col3:
                st.markdown("**🎯 Tutarlılık**")
                st.markdown(
                    f"""
                    <div style="
                        background: {color}22;
                        border-left: 4px solid {color};
                        border-radius: 8px;
                        padding: 12px 16px;
                        font-size: 1.8rem;
                        font-weight: 700;
                        color: {color};
                    ">{sc}%</div>
                    """,
                    unsafe_allow_html=True
                )
                st.caption(f"VA uzaklığı: {seg['distance']:.3f}")

    st.divider()

    # --- Zaman Serisi Grafik ---
    st.subheader("📈 Tutarlılık Zaman Serisi")

    times  = [f"{s['start']:.1f}s" for s in segment_results]
    scores = [s["score"] for s in segment_results]

    chart_data = {"Segment": times, "Skor": scores}
    st.line_chart(
        data={"Tutarlılık Skoru (%)": scores},
        use_container_width=True,
        height=200
    )

    # --- Tam Transkript ---
    with st.expander("📝 Tam Transkript"):
        for seg in segment_results:
            st.markdown(
                f"`{seg['start']:.1f}s` **{seg['text']}**  "
                f"→ metin: `{seg['text_emotion']}` | yüz: `{seg['face_emotion']}`"
            )