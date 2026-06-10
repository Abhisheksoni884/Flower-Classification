# 🌸 Flower Classification — MobileNetV2 + Streamlit

Classifies flower images into **5 classes** using **Transfer Learning** (MobileNetV2 pre-trained on ImageNet), served through an interactive **Streamlit** web app.

**Supported flowers:** `daisy` · `dandelion` · `rose` · `sunflower` · `tulip`

---

## Project Structure

```
Flower-Project/
├── app.py                          # Streamlit web app
├── Flower_classification.ipynb     # Training notebook
├── model_credentials/
│   └── flowers_mobilenetv2_patched.keras   # Trained model (CPU-compatible)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Activate your environment (project uses rag_env via pyenv)
pyenv activate rag_env

# Install dependencies
pip install -r requirements.txt
```

---

## Run the App

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**

**Features:**
- 📸 Upload a flower image (JPG, PNG, GIF, BMP)
- 🔮 Instant classification with confidence score
- 📊 Bar chart of scores across all 5 classes
- ✅ Runs fully on **CPU** — no GPU required

---

## Model Details

| Property | Value |
|---|---|
| Architecture | MobileNetV2 (Transfer Learning) |
| Base weights | ImageNet |
| Input size | 224 × 224 px |
| Output | 5 classes (softmax) |
| Training | 2-phase: head-only → top-layer fine-tuning |
| Validation accuracy | ~90–95 % |
| Inference device | CPU |

Pixel normalisation (`preprocess_input`, scaling to `[-1, 1]`) is **baked into the saved model** — no manual preprocessing needed at inference time.

---

## Training

The model was trained in `Flower_classification.ipynb` on the [imsparsh/flowers-dataset](https://www.kaggle.com/datasets/imsparsh/flowers-dataset) from Kaggle (~3,670 images across 5 classes).
