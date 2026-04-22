# 🫁 Pneumonia Detection from Chest X-Rays

A deep learning system for automated pneumonia detection using chest X-ray images, built with TensorFlow/Keras and deployed via FastAPI.

---

## 📌 Project Overview

This project fine-tunes **MobileNetV2** (pretrained on ImageNet) to classify chest X-ray images as either **Normal** or **Pneumonia**. It includes threshold optimization using ROC curve analysis to better suit medical diagnostic requirements.

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| AUC (ROC) | **0.969** |
| Optimal Threshold (Youden Index) | **0.959** |
| Dataset Split | 5,216 train / 16 val / 624 test |

> ⚠️ **Known Limitation — High False Positive Rate on Normal Cases**
>
> The model currently tends to classify some **Normal X-rays as Pneumonia** with high confidence scores. This is a known issue under active investigation. Likely causes include:
> - The validation set is very small (only 16 images), making it unreliable for threshold tuning
> - Class imbalance in the training data (more Pneumonia samples than Normal)
> - MobileNetV2 feature space may not generalize perfectly to this domain without deeper fine-tuning
>
> **This model is NOT intended for clinical use.** It is a learning/portfolio project demonstrating end-to-end ML engineering workflow.

---

## 🏗️ Architecture

```
Input (224×224×3)
    ↓
Data Augmentation (RandomFlip, RandomRotation, RandomZoom)
    ↓
MobileNetV2 (ImageNet pretrained, frozen → then fine-tuned)
    ↓
GlobalAveragePooling2D
    ↓
Dropout (0.3)
    ↓
Dense(1, sigmoid)
```

**Training strategy:**
1. **Phase 1 — Feature extraction:** Base model frozen, train top layers only (`lr=1e-4`, 10 epochs)
2. **Phase 2 — Fine-tuning:** Full model unfrozen (`lr=1e-5`, 5 epochs)

---

## 🎯 Threshold Optimization

Rather than using the default 0.5 threshold, this project analyzes the full ROC curve to select a clinically-informed threshold.

```python
# Youden Index: maximize TPR - FPR
best_idx = np.argmax(tpr - fpr)
best_threshold = thresholds[best_idx]  # → 0.959
```

**Why not use 0.5?**
In medical diagnosis, a **False Negative** (missing real pneumonia) is far more dangerous than a False Positive. The chosen threshold prioritizes **recall (sensitivity)** over precision.

| Threshold Strategy | Threshold | Trade-off |
|--------------------|-----------|-----------|
| Default | 0.50 | Balanced, but not medically informed |
| Youden Index | 0.959 | Best TPR-FPR balance on this dataset |
| Recall ≥ 0.90 | 0.977 | Forces high sensitivity |

---

## 📁 Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Kermany et al., Kaggle

```
chest_xray/
├── train/     # 5,216 images (NORMAL + PNEUMONIA)
├── val/       # 16 images
└── test/      # 624 images
```

---

## 🚀 Deployment

The model is served via a **FastAPI** REST API.

```bash
# Install dependencies
pip install -r requirements.txt

# Run API
uvicorn app:app --reload
```

**Endpoint:**
```
POST /predict
Content-Type: multipart/form-data
Body: image file (JPEG/PNG chest X-ray)

Response:
{
  "prediction": "PNEUMONIA",
  "confidence": 0.987,
  "threshold_used": 0.959
}
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| TensorFlow / Keras | Model training & fine-tuning |
| MobileNetV2 | Pretrained backbone |
| scikit-learn | ROC curve, metrics |
| FastAPI | REST API deployment |
| NumPy / Matplotlib / Seaborn | Analysis & visualization |

---

## 📂 Project Structure

```
pneumonia-detection/
├── notebooks/
│   └── training.ipynb        # Full training pipeline
├── app/
│   └── app.py                # FastAPI application
├── pneumonia_model/          # Saved TF model
├── requirements.txt
└── README.md
```

---

## 🔬 Known Issues & Next Steps

- [ ] **Fix high FPR on Normal cases** — investigate class weighting and augmentation strategy
- [ ] **Expand validation set** — 16 images is insufficient for reliable threshold selection
- [ ] **Try DenseNet121 / EfficientNet** — architectures proven on chest X-ray tasks (CheXNet)
- [ ] **Add Grad-CAM visualization** — to highlight regions influencing the prediction
- [ ] **Cloud deployment** — containerize with Docker and deploy to GCP/AWS

---

## ⚠️ Disclaimer

This project is developed for **educational and portfolio purposes only**. It is not validated for clinical use and should not be used to make medical decisions.

---

## 👩‍💻 Author

**Aya Elsadek** — ML & Data Science Engineer
[LinkedIn](https://linkedin.com/in/aya-elsadek-b4080a164) · [GitHub](https://github.com/ayaelsadek)
