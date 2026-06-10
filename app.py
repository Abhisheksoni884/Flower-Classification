import os
import sys
import warnings
import io

# ── Suppress ALL GPU / CUDA / absl noise before any TF import ───────────────
os.environ["CUDA_VISIBLE_DEVICES"]   = "-1"   # force CPU-only
os.environ["TF_CPP_MIN_LOG_LEVEL"]   = "3"    # suppress C++ TF logs
os.environ["TF_ENABLE_ONEDNN_OPTS"]  = "0"    # suppress oneDNN messages
os.environ["GRPC_VERBOSITY"]         = "ERROR"
os.environ["GLOG_minloglevel"]       = "3"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "false"

warnings.filterwarnings("ignore")

# Redirect stderr during TF import to swallow absl/cudart messages
_real_stderr = sys.stderr
sys.stderr = io.StringIO()
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow import keras
    import numpy as np
    from PIL import Image
finally:
    sys.stderr = _real_stderr  # restore stderr

import streamlit as st

# Configure Streamlit page
st.set_page_config(
    page_title="🌸 Flower Classification",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🌸 Flower Classification")
st.markdown("### Classify flowers using Transfer Learning (MobileNetV2)")
st.markdown("---")

# ── Constants (match notebook exactly) ──────────────────────────────────────
# Use the patched .keras file (quantization_config stripped for Keras 3.12 compat)
MODEL_PATH  = "model_credentials/flowers_mobilenetv2_patched.keras"
CLASS_NAMES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
IMG_SIZE    = (224, 224)

# ── Model loading ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the pre-trained flower classification model (CPU-only)."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model not found at `{MODEL_PATH}`")
        st.stop()
    try:
        # Suppress any remaining stderr noise during model load
        _stderr = sys.stderr
        sys.stderr = io.StringIO()
        try:
            model = keras.models.load_model(MODEL_PATH)
        finally:
            sys.stderr = _stderr
        return model
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        st.stop()

# ── Prediction — mirrors notebook's predict_image() exactly ─────────────────
def predict_flower(pil_img: Image.Image):
    """
    Predict flower class from a PIL Image.

    Matches notebook predict_image():
      1. Resize to 224×224.
      2. img_to_array  → shape (224, 224, 3), values in [0, 255].
      3. np.expand_dims → shape (1, 224, 224, 3).
      4. model.predict() — preprocess_input baked in the model handles [-1, 1] scaling.
    """
    model = load_model()

    img_rgb   = pil_img.convert("RGB").resize(IMG_SIZE)
    img_array = keras.utils.img_to_array(img_rgb)          # (224, 224, 3)
    img_batch = np.expand_dims(img_array, axis=0)          # (1, 224, 224, 3)

    # Suppress any absl/cuda noise during inference
    _stderr = sys.stderr
    sys.stderr = io.StringIO()
    try:
        predictions = model.predict(img_batch, verbose=0)  # (1, 5)
    finally:
        sys.stderr = _stderr

    predicted_idx   = int(np.argmax(predictions[0]))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence      = float(predictions[0][predicted_idx]) * 100
    all_predictions = {
        CLASS_NAMES[i]: float(predictions[0][i]) * 100
        for i in range(len(CLASS_NAMES))
    }

    return predicted_class, confidence, all_predictions, predictions[0]

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📋 About")
    st.markdown("""
    ### Model Details
    - **Architecture**: MobileNetV2 (Transfer Learning)
    - **Base Model**: Pre-trained on ImageNet
    - **Classes**: 5 flower types
    - **Input Size**: 224×224 pixels
    - **Running on**: CPU

    ### Supported Flowers
    1. 🌼 Daisy
    2. 🌻 Dandelion
    3. 🌹 Rose
    4. 🌻 Sunflower
    5. 🌷 Tulip

    ### How to Use
    1. Upload a flower image
    2. The model will classify it
    3. View predictions & confidence scores
    """)

# ── Main interface ───────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🖼️ Upload Image", "📊 Model Info"])

with tab1:
    st.subheader("Upload a Flower Image")

    uploaded_file = st.file_uploader(
        "Choose a flower image...",
        type=["jpg", "jpeg", "png", "gif", "bmp"],
        help="Upload an image of a flower for classification"
    )

    if uploaded_file is not None:
        img = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📸 Uploaded Image")
            st.image(img, use_container_width=True)

        with col2:
            st.subheader("🔮 Prediction")

            with st.spinner("🔄 Analyzing image..."):
                try:
                    predicted_class, confidence, all_predictions, _ = predict_flower(img)

                    # Main prediction
                    st.success(f"## {predicted_class.title()}")
                    st.metric("Confidence", f"{confidence:.2f}%")

                    # Bar chart
                    st.subheader("📊 All Predictions")
                    st.bar_chart(all_predictions)

                    # Detailed table
                    st.markdown("#### Detailed Scores")
                    pred_table = sorted(
                        [{"Flower": name.title(), "Confidence": f"{score:.2f}%", "Score": score}
                         for name, score in all_predictions.items()],
                        key=lambda x: x["Score"],
                        reverse=True
                    )
                    for item in pred_table:
                        cols = st.columns([2, 2, 1])
                        cols[0].write(f"**{item['Flower']}**")
                        cols[1].write(item["Confidence"])
                        cols[2].progress(min(item["Score"] / 100.0, 1.0))

                except Exception as e:
                    st.error(f"❌ Error during prediction: {e}")
    else:
        st.info("👆 Upload an image to get started!")

        st.markdown("#### Example Flowers")
        st.markdown("""
        - **Daisy** 🌼: White petals with yellow center
        - **Dandelion** 🌻: Yellow flower, common in fields
        - **Rose** 🌹: Classic flower with layered petals
        - **Sunflower** 🌻: Large yellow flower with dark center
        - **Tulip** 🌷: Cup-shaped flower in various colors
        """)

with tab2:
    st.subheader("📊 Model Information")

    st.markdown("""
    ### Architecture
    This model uses **Transfer Learning** with MobileNetV2 as the backbone:

    - **Pre-trained Base**: MobileNetV2 (trained on ImageNet)
    - **Training Strategy**:
      1. Phase 1: Train only the classification head (10 epochs)
      2. Phase 2: Fine-tune top layers (10 epochs)
    - **Input Preprocessing**: Images resized to 224×224; pixel scaling to [-1, 1]
      is handled **inside** the model via `preprocess_input`.

    ### Why Transfer Learning?
    - Limited training data (~3,300 images)
    - MobileNetV2 learns general features applicable to flowers
    - Reduces training time significantly
    - Better generalization on small datasets

    ### Model Performance
    - **Classes**: 5 flower types
    - **Framework**: TensorFlow/Keras
    - **Model Format**: `.keras`
    - **Inference device**: CPU
    """)

    if os.path.exists(MODEL_PATH):
        model_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        st.metric("Model File Size", f"{model_size:.2f} MB")

    st.markdown("---")
    st.markdown("### Dataset Classes")
    for i, flower in enumerate(CLASS_NAMES, 1):
        st.write(f"{i}. **{flower.title()}**")
