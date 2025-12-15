# ------------------------------------------------------------
# Image Captioning Streamlit App
# ------------------------------------------------------------

import os
import json
import random
import io

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import keras
from keras.preprocessing.text import tokenizer_from_json
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# Import your modules
from captioning import extract_feature, generate_caption
from evaluation import compute_metrics

# --------------------------------------------------------
# CONFIG
# --------------------------------------------------------

IMAGE_DIR = r"C:\Users\KARTHIKEYAN\Downloads\Flickr\Images"
CAPTIONS_FILE = r"C:\Users\KARTHIKEYAN\Downloads\Flickr\captions.txt"
TOKENIZER_PATH = "models/tokenizer.json"
MODEL_PATH = "models/image_captioning.h5"
MAX_LEN = 37

st.set_page_config(page_title="Image Captioning", layout="wide")
st.title("📸 Image Captioning System")

# --------------------------------------------------------
# LOAD MODELS & DATA
# --------------------------------------------------------

@st.cache_resource
def load_tokenizer(path):
    with open(path, "r", encoding="utf8") as f:
        return tokenizer_from_json(json.load(f))

@st.cache_resource
def load_model_file(path):
    return keras.models.load_model(path)

@st.cache_resource
def load_captions(path):
    df = pd.read_csv(path)
    return df.groupby("image")["caption"].apply(list).to_dict()

tokenizer = load_tokenizer(TOKENIZER_PATH)
model = load_model_file(MODEL_PATH)
captions_dict = load_captions(CAPTIONS_FILE)

# --------------------------------------------------------
# FIX: REMOVE IMAGES NOT PRESENT IN FOLDER (IMPORTANT)
# --------------------------------------------------------

existing_images = set(os.listdir(IMAGE_DIR))
captions_dict = {img: caps for img, caps in captions_dict.items() if img in existing_images}

st.write(f"🟢 {len(captions_dict)} valid images loaded from dataset.")

# --------------------------------------------------------
# PICK RANDOM IMAGE
# --------------------------------------------------------

def pick_random_image():
    img_list = list(captions_dict.keys())
    return random.choice(img_list)

# --------------------------------------------------------
# DARK THEME METRICS CHART
# --------------------------------------------------------

def plot_metrics(metrics):
    names = list(metrics.keys())
    values = list(metrics.values())

    fig, ax = plt.subplots(figsize=(2, 1.3), dpi=200)

    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    bars = ax.bar(
        names,
        values,
        color="#00b4d8",
        edgecolor="white",
        linewidth=0.4
    )

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.005,
            f"{val:.3f}",
            ha="center",
            color="white",
            fontsize=5
        )

    ax.set_ylim(0, max(values) * 1.2)
    ax.set_title("Evaluation Metrics", color="white", fontsize=7, pad=2)

    ax.tick_params(colors="white", labelsize=5)
    plt.xticks(rotation=30, fontsize=5)

    plt.tight_layout(pad=0.2)

    buf = io.BytesIO()
    canvas = FigureCanvas(fig)
    canvas.print_png(buf)
    plt.close(fig)
    buf.seek(0)
    return buf

# --------------------------------------------------------
# UI WORKFLOW (UPDATED WITH IMAGE ID OPTION)
# --------------------------------------------------------

st.subheader("Select Image Input Method")

choice = st.radio(
    "Choose image source:",
    ["🎲 Random Image", "🔢 Enter Image ID"],
    horizontal=True
)

chosen = None

# ---------------- RANDOM IMAGE OPTION ----------------
if choice == "🎲 Random Image":
    if st.button("Pick Random Image"):
        chosen = pick_random_image()

# ---------------- IMAGE ID OPTION ----------------
else:
    user_input_id = st.text_input("Enter Image ID (example: 1001773457_577c3a7d70.jpg)")

    if st.button("Load This Image"):
        if user_input_id in captions_dict:
            chosen = user_input_id
        else:
            st.error("❌ Image ID not found or file missing!")

# --------------------------------------------------------
# DISPLAY SELECTED IMAGE + CAPTION + METRICS
# --------------------------------------------------------

if chosen:
    img_path = os.path.join(IMAGE_DIR, chosen)
    st.subheader(f"Image: {chosen}")

    col1, col2 = st.columns([1.5, 2])

    # -------- Display image --------
    with col1:
        st.image(Image.open(img_path), width=500)

    # -------- Ground-truth captions --------
    with col2:
        st.write("### Ground Truth Captions")
        gt_list = captions_dict[chosen]
        for c in gt_list:
            st.write(f"- {c}")
        gt_caption = gt_list[0]

    # -------- Generate caption --------
    feature = extract_feature(img_path)
    generated = generate_caption(model, tokenizer, MAX_LEN, feature)

    st.write("### 🧠 Generated Caption")
    st.success(generated)

    # -------- Metrics section --------
    metrics = compute_metrics(gt_caption, generated)

    st.write("### 📊 Evaluation Results")

    img_buf = plot_metrics(metrics)
    st.image(img_buf, width=800)
