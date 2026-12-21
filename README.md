
# 🍅 Tomato Leaf Disease Detection using YOLO26n

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO-26n-blue)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-5-C51A4A?logo=raspberrypi)
![Hailo](https://img.shields.io/badge/Hailo-8L-green)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## 📌 Project Overview

This project focuses on developing an efficient deep learning-based object detection system for identifying tomato leaf diseases using YOLO26n and Edge AI hardware.

The primary objective is to train a lightweight object detection model and deploy it on a Raspberry Pi 5 equipped with a Hailo-8L AI accelerator for real-time agricultural disease monitoring.

The project covers the complete machine learning workflow, from dataset preparation and GPU-accelerated training to INT8 model export and custom hardware-accelerated inference development.

## 🎯 Project Objectives

- Detect and localize diseases affecting tomato leaves.
- Train an efficient YOLO26n object detection model.
- Evaluate model accuracy using standard object detection metrics.
- Export the trained model to Hailo Executable Format (HEF).
- Develop a custom inference pipeline using the HailoRT Python API.
- Enable real-time disease detection on low-power edge devices.
- Investigate practical applications in precision agriculture.

## 🚀 Features

- Multi-class tomato leaf disease detection.
- Automated dataset preparation.
- GPU-accelerated model training.
- Bounding box localization and disease classification.
- INT8 quantized model export.
- Hailo-8L hardware compatibility.
- Custom YOLO26n output decoding under development.
- Edge AI deployment using Raspberry Pi 5.

## 🛠️ Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Object Detection Framework | Ultralytics |
| Model Architecture | YOLO26n |
| GPU Acceleration | NVIDIA CUDA |
| Training GPU | NVIDIA GeForce RTX 4050 |
| Edge Computing Device | Raspberry Pi 5 |
| AI Accelerator | Hailo-8L AI HAT+ |
| Edge AI Runtime | HailoRT |
| Model Quantization | INT8 |
| Compiled Model Format | HEF |
| Image Resolution | 640 × 640 |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Tomato Leaf Dataset] --> B[Dataset Preparation]
    B --> C[YOLO26n GPU Training]
    C --> D[Model Validation and Evaluation]
    D --> E[Best PyTorch Model]
    E --> F[INT8 Quantization and Export]
    F --> G[Hailo HEF Model]
    G --> H[Hailo-8L AI Accelerator]
    I[Camera Input] --> J[Raspberry Pi 5]
    J --> K[Image Preprocessing]
    K --> H
    H --> L[Raw Detection Output Tensors]
    L --> M[Custom YOLO26n Post-processing]
    M --> N[Disease Classification and Bounding Boxes]
```

## 📂 Repository Structure

```text
YOLO26-Tomato-Leaf-Disease-Detection/
├──datasets/
├──runs/
├    └──detect/
├        └──Leaf_Disease_Detection/
├            └──YOLO26n/
├                └──weights/
├                    └──best_hailo_model/
├                       ├──  best.hef
├                       └──  metadata.yaml
├                                                                
├── load_data.py
├── train.py
├── labels.json
├── .gitignore
└── README.md
```

### File Description

| File | Description |
|---|---|
| `load_data.py` | Dataset loading and preparation |
| `train.py` | YOLO26n model training |
| `labels.json` | Disease class labels |
| `best.hef` | Compiled AI model|
| `metadata.yaml` | Model information |
| `.gitignore` | Excludes datasets, logs and large model files |
| `README.md` | Project documentation |


Large datasets, training outputs and compiled model files are excluded from the repository to keep it lightweight.

## 📚 Dataset

The project uses an annotated tomato leaf disease dataset for multi-class object detection.

The dataset taken from Ultralytics

Refer to the dataset documentation and `labels.json` for the dataset information and class mappings.

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/Satya-Pallavarjula/YOLO26-Tomato-Leaf-Disease-Detection.git

cd YOLO26-Tomato-Leaf-Disease-Detection
```

### Create a Virtual Environment

```bash
python3 -m venv yolo

source yolo/bin/activate
```

### Install Dependencies

```bash
pip install --upgrade pip
pip install ultralytics
```

For GPU-accelerated training, install a compatible CUDA-enabled version of PyTorch and any additional dependencies required by the Python scripts.

## 🧠 Model Training

### Dataset Preparation

Download the original dataset and update the dataset paths in the Python scripts.

```bash
python load_data.py
```

### Start Training

```bash
python train.py
```

### Training Configuration

| Hyperparameter | Configuration |
|---|---|
| Model | YOLO26n |
| Epochs | 15 |
| Image Size | 640 × 640 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Workers | 4 |
| Patience | 30 |
| Cosine Learning Rate | Enabled |
| GPU Device | CUDA:0 |

The configuration above reflects a development training run. Refer to `train.py` for the current training parameters.

## 📊 Model Evaluation

The trained model is evaluated using standard object detection performance metrics.

- Precision
- Recall
- Mean Average Precision (mAP@50)
- Mean Average Precision (mAP@50–95)
- F1-score
- Confusion Matrix
- Precision-Recall Curve
- Training and Validation Loss

Training results and model checkpoints are generated by the Ultralytics training framework.

Detailed benchmark results will be added following final model validation.

## 🔄 Model Export

The trained YOLO26n model is exported to Hailo Executable Format (HEF) for deployment on the Hailo-8L AI accelerator.

### Export Pipeline

```mermaid
flowchart LR
    A[YOLO26n PyTorch Model] --> B[Model Conversion]
    B --> C[INT8 Quantization]
    C --> D[Hardware Compilation]
    D --> E[Hailo HEF]
```

The HEF model must be compiled specifically for the HAILO8L hardware architecture.

## 🍓 Raspberry Pi 5 and Hailo-8L Deployment

### Hardware Configuration

| Component | Specification |
|---|---|
| Edge Device | Raspberry Pi 5 |
| AI Accelerator | Hailo-8L AI HAT+ |
| AI Performance | 13 TOPS (rated) |
| Camera | Raspberry Pi-compatible camera |
| Inference Runtime | HailoRT |
| Model Format | HEF |

### Verify Hailo Hardware

```bash
hailortcli scan
```

### Inspect the Compiled Model

```bash
hailortcli parse-hef best.hef
```

### Compiled HEF Model Specifications

| Parameter | Value |
|---|---|
| Target Architecture | HAILO8L |
| Network Contexts | 6 |
| Input Resolution | 640 × 640 × 3 |
| Input Data Type | UINT8 |
| Input Layout | NHWC |
| Output Data Type | UINT16 |
| Output Tensors | 6 |

### Raw Output Tensors

| Output Layer | Tensor Dimensions | Layout |
|---|---|---|
| conv61 | 80 × 80 × 4 | NHWC |
| conv77 | 40 × 40 × 4 | NHWC |
| conv91 | 20 × 20 × 4 | FCR |
| conv64 | 80 × 80 × 10 | FCR |
| conv80 | 40 × 40 × 10 | FCR |
| conv94 | 20 × 20 × 10 | FCR |

The six output tensors represent regression and classification outputs across three detection scales.

## 🔬 Custom HailoRT Inference Pipeline

The exported YOLO26n HEF provides raw detection tensors rather than fully post-processed detection results.

The standard `hailo-detect` application does not currently produce correct detections with this exported model.

To address this limitation, a custom inference pipeline is being developed using the HailoRT Python API.

### Inference Workflow

run this command in one terminal

```bash
rpicam-vid -n -t 0 \
    --width 1280 \
    --height 720 \
    --framerate 30 \
    --inline \
    --listen \
    -o tcp://127.0.0.1:8888
```

In other terminal run 
```bash
yolo predict \
    model=location_of_your_hef&matadata.yaml file \
    source=tcp://127.0.0.1:8888 \
    imgsz=640 \
    conf=0.5 \
    show=True \
    device=cpu
```

## 📈 Project Status

| Task | Status |
|---|---|
| Dataset Preparation | ✅ Completed |
| YOLO26n Model Training | ✅ Completed |
| Model Validation | ✅ Completed |
| HEF Model Export | ✅ Completed |
| Hailo-8L Architecture Verification | ✅ Completed |
| Real-Time Detection Validation | ✅ Completed |
| Edge Performance Benchmarking | ✅ Completed |
| Sony IMX500 Deployment | ✅ Completed |

## 🌱 Potential Applications

- Precision agriculture
- Smart farming systems
- Automated tomato crop monitoring
- Early plant disease detection
- Portable agricultural inspection devices
- Low-power computer vision systems
- Intelligent agricultural robotics
- Edge AI research

## 🔮 Future Work

- Extend the system to additional crops and diseases.
- Conduct real-world agricultural field testing.

## 👨‍💻 Author

### Pallavarjula Chiranjeevi Venkat Satya Raman

**M.Sc. Artificial Intelligence and Data Science**

Deggendorf Institute of Technology (THD), Germany

Research Interests:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Edge AI
- Embedded Machine Learning
- Hardware-Accelerated Inference

[GitHub Profile](https://github.com/Satya-Pallavarjula)

## 🙏 Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [PyTorch](https://pytorch.org/)
- [Raspberry Pi](https://www.raspberrypi.com/)
- [Hailo](https://hailo.ai/)
- The original tomato leaf disease dataset contributors.

## 📜 License

Third-party datasets, software and models are subject to their respective licenses. Users must comply with the applicable dataset, Ultralytics and Hailo licensing requirements.

---

If you find this project useful, consider giving the repository a ⭐.
