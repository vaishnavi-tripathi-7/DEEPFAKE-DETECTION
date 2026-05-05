import streamlit as st
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Deepfake Detector", layout="centered")

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
body {
    background-color: #0f172a;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: white;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #94a3b8;
    margin-bottom: 30px;
}

.upload-box {
    border: 2px dashed #6366f1;
    padding: 35px;
    border-radius: 15px;
    text-align: center;
    background-color: #020617;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    margin-top: 25px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

.real {
    background-color: #022c22;
    color: #4ade80;
}

.fake {
    background-color: #450a0a;
    color: #f87171;
}

.stButton>button {
    background-color: #6366f1;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #4f46e5;
}
</style>
""", unsafe_allow_html=True)

# -------------------- DEVICE --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

    model.load_state_dict(torch.load("best_deepfake_model (1).pth", map_location=device))
    model = model.to(device)
    model.eval()
    return model

model = load_model()

# -------------------- CROP FACE --------------------
def crop_face(img_pil, face_coords):
    x, y, w, h = face_coords
    pad = 20
    iw, ih = img_pil.size
    return img_pil.crop((max(0, x-pad), max(0, y-pad),
                         min(iw, x+w+pad), min(ih, y+h+pad)))

# -------------------- DRAW FACE BOX --------------------
def draw_faces(img_cv, faces):
    img_copy = img_cv.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
    return img_copy

# -------------------- PREDICTION --------------------
def predict(image):

    img_pil = image.convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # Face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

    if len(faces) == 0:
        st.error("❌ No face detected. Upload a clear face image.")
        return

    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Select largest face
    largest_face = max(faces, key=lambda f: f[2] * f[3])
    face_crop = crop_face(img_pil, largest_face)

    face_tensor = transform(face_crop).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(face_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred = torch.argmax(probs).item()

    face_is_fake = (pred == 0)
    confidence = probs[pred].item() * 100

    # ---------------- DISPLAY ----------------
    st.subheader("🔍 Analysis Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(draw_faces(img_cv, faces), caption="Detected Face", channels="BGR")

    with col2:
        st.image(face_crop, caption=f"{'FAKE' if face_is_fake else 'REAL'} ({confidence:.1f}%)")

    # ---------------- RESULT ----------------
    if face_is_fake:
        st.markdown('<div class="result-box fake">🚨 FAKE DETECTED</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="result-box real">✅ REAL IMAGE</div>', unsafe_allow_html=True)



# -------------------- HEADER --------------------
st.markdown('<div class="title">🧠 Deepfake Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Face-based Deepfake Detection</div>', unsafe_allow_html=True)

# -------------------- UPLOAD --------------------
st.markdown('<div class="upload-box">', unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Drag & Drop or Click to Upload", type=["jpg", "jpeg", "png"])

st.markdown('</div>', unsafe_allow_html=True)

# -------------------- MAIN FLOW --------------------
if uploaded_file:
    image = Image.open(uploaded_file)

    st.markdown("### 🖼️ Uploaded Image")
    st.image(image, width="stretch")   # ✅ fixed (no deprecation)

    if st.button("🔍 Analyze Image"):
        with st.spinner("Analyzing... Please wait ⏳"):
            predict(image)
