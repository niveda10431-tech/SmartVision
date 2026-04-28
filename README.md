# SmartVision AI — Streamlit Evaluation Suite

## Overview

A multi-page Streamlit dashboard for evaluating computer vision models trained on the MS-COCO dataset (26 classes). Supports real-time image classification across four CNN backbones and multi-object detection via YOLOv8.

---

## 📥 Pre-Trained Models

All trained model weights are hosted on Google Drive. Download and place them in the `Models/` folder as shown in the folder structure below.

**[⬇️ Download Models from Google Drive](https://drive.google.com/drive/folders/1wgFRdOvMxMa0VDeznPS1ObC1M13Rgo8K?usp=drive_link)**

| File | Model | Size |
|------|-------|------|
| `VGG16_best.keras` | VGG16 classifier | ~528 MB |
| `resnet50_best.keras` | ResNet50 classifier | ~92 MB |
| `mobilenetv2_best.keras` | MobileNetV2 classifier | ~10 MB |
| `efficientnetb0_best.keras` | EfficientNetB0 classifier | ~17 MB |
| `best.pt` | YOLOv8n detector | ~6 MB |

---

## 📁 Folder Structure

```
SmartVision-AI/
├── app.py                          # Main Streamlit application
├── README.md
├── requirements.txt
│
├── Notebooks/                      # Training notebooks (Google Colab)
│   ├── Smartvision_VGG16.ipynb
│   ├── Smartvision_ResNet50.ipynb
│   ├── Smartvision_MobileNetV2.ipynb
│   ├── Smartvision_EfficientNetB0.ipynb
│   └── SmartVision_YOLO.ipynb
│
├── Models/                         # ← Download from Google Drive
│   ├── Classification/
│   │   ├── VGG16_best.keras
│   │   ├── resnet50_best.keras
│   │   ├── mobilenetv2_best.keras
│   │   └── efficientnetb0_best.keras
│   └── Detection/
│       └── best.pt
│
└── smartvisiondataset/             # Auto-generated during training
    ├── models/
    └── classification/
        ├── train/
        ├── val/
        └── test/
```

> **Note:** The `smartvisiondataset/` directory is created automatically when you run any training notebook. You do not need to create it manually.

---

## Pages

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview, KPIs, class grid, key features |
| 🔍 Classification | Upload image → run 1–4 CNNs → top-N predictions with confidence bars |
| 📦 Object Detection | Upload image → YOLOv8 bounding boxes → confidence threshold slider |
| 📊 Model Performance | Test/val accuracy, inference speed, parameter counts, YOLO mAP metrics |
| ℹ️ About | Dataset info, architecture overview, technical stack |

---

## Models

| Model | Params | Test Acc | Inference Time |
|-------|--------|----------|----------------|
| **EfficientNetB0** | 4.4M | **61.15%** | ~80 ms |
| **ResNet50** | 24.1M | 60.30% | ~100 ms |
| **VGG16** | 138.4M | 58.11% | ~150 ms |
| **MobileNetV2** | 2.6M | 56.50% | ~50 ms |
| **YOLOv8n** | — | mAP@0.5: 56.0% | 30–50 FPS (GPU) |

---

## Dataset

- **Source:** MS-COCO 2017 via HuggingFace `detection-datasets/coco`
- **Classes:** 26 selected COCO categories
- **Images/class:** 150–200 (bounding-box crops, 224×224)
- **Split:** 70% train / 15% val / 15% test
- **Normalisation:** Backbone-specific `preprocess_input` per model

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/SmartVision-AI.git
cd SmartVision-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download model weights from Google Drive (link above)
#    and place them in Models/Classification/ and Models/Detection/

# 4. Run the app
streamlit run app.py
```

---

## Notes

- If model files are not found, the app falls back to **simulated inference** (random predictions) so the UI remains fully functional for demo purposes.
- To override model paths at runtime, set environment variables:
  ```bash
  export SMARTVISION_MODEL_PATH=/path/to/classification_model.keras
  export SMARTVISION_YOLO_PATH=/path/to/best.pt
  ```
- YOLO model path can also be a Windows absolute path — the app checks all candidate paths in order.

---

## Technical Stack

TensorFlow 2.20 · Ultralytics YOLOv8 · Hugging Face Datasets · scikit-learn · Streamlit · Pillow · Google Colab (T4 GPU)
