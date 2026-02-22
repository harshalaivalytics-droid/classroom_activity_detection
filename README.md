# 🎓 Classroom Activity Detection System

> Real-time classroom engagement monitoring for up to 60 students using state-of-the-art computer vision and deep learning.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red?logo=pytorch)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)](https://ultralytics.com)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-green?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-Research%20Use-orange)](LICENSE)

---

## 📌 Overview

This system combines **multi-person identification** with **pose-based engagement modeling** to provide real-time insights into student activity and attention in classroom environments.

| Component | Technology |
|-----------|-----------|
| Person Detection | YOLOv8-M |
| Multi-Object Tracking | ByteTrack |
| Person Re-ID | MobileNetV3-Large (1280-dim embeddings) |
| SVM Optimization | SSA (Sparrow Search Algorithm) |
| Pose Estimation | YOLOv8x-Pose (17 keypoints) |
| Engagement Features | 24-dimensional feature vector |
| Data Security | AES-256 encryption |

---

## ✨ Features

### 🔍 Multi-Person Identification
- **YOLOv8-M** real-time person detection
- **MobileNetV3-Large** 1280-dimensional Re-ID embeddings
- **SSA-SVM Classifier** — Bio-inspired Sparrow Search Algorithm for SVM hyperparameter optimization
- **AES-256 Encrypted** student face embedding storage
- **ByteTrack** multi-object tracking with ReID

### 🧍 Pose-Based Engagement Analysis
- **YOLOv8x-Pose** — 17-keypoint skeleton estimation
- **24-Dimensional Features**:
  - Head pose (pitch, yaw, attention direction)
  - Body posture (lean, slouching, engagement indicators)
  - Hand activity (raised hand, writing, phone usage)
  - Temporal dynamics (movement patterns, stability)
- **5 Engagement Categories**: `highly_engaged`, `moderately_engaged`, `distracted`, `disengaged`, `phone_usage`

### 📷 Camera Support
- Webcam (built-in or USB)
- Mobile IP Camera (IP Webcam for Android / DroidCam for iOS)
- Video files (`.mp4`, `.avi`, `.mov`, `.mkv`)

---

## 📋 Requirements

| Requirement | Details |
|-------------|---------|
| Python | 3.8+ |
| GPU | NVIDIA RTX 3050 or better (recommended) |
| VRAM | 4GB+ |
| CUDA | 11.8+ |
| RAM | 8GB+ |

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/classroom_activity_detection.git
cd classroom_activity_detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **GPU Users**: Install PyTorch with CUDA support first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

### 3. Download Model Weights

The YOLOv8 models are tracked with Git LFS. Pull them with:

```bash
git lfs pull
```

Or download manually from [Ultralytics](https://github.com/ultralytics/assets/releases):
- `yolov8m.pt` → place in project root
- `yolov8x-pose.pt` → place in project root

### 4. Enroll Students

```bash
python scripts/enroll_students.py
```

**Via Webcam:**
1. Select option 1 (Webcam)
2. Enter student ID and name
3. Press `SPACE` to capture photos (5 recommended per student)

**Via Mobile Camera:**
1. Install **IP Webcam** (Android) or **DroidCam** (iOS/Android)
2. Start the server, note the IP (e.g., `http://192.168.1.5:8080`)
3. Select option 2 and enter the URL

### 5. Train the SSA-SVM Classifier

```bash
python scripts/train_svm.py
```

This will:
- Load enrolled student embeddings
- Run SSA optimization (~80 iterations)
- Train SVM with optimized hyperparameters
- Save model to `data/models/svm_classifier.pkl`

### 6. Run the System

```bash
python scripts/run_system.py
```

---

## 📂 Project Structure

```
classroom_activity_detection/
├── config/
│   └── config.yaml               # System configuration
├── data/
│   ├── students/                 # Student enrollment photos (gitignored)
│   ├── models/                   # Trained classifiers (gitignored)
│   └── database/                 # SQLite student database (gitignored)
├── src/
│   ├── detection/
│   │   └── detection_module.py   # YOLOv8-M person detection
│   ├── identification/
│   │   ├── mobilenet_feature_extractor.py  # MobileNetV3 embeddings
│   │   ├── ssa_optimizer.py               # Sparrow Search Algorithm
│   │   ├── svm_classifier.py              # SSA-SVM classifier
│   │   └── student_database.py            # Encrypted student DB
│   ├── engagement/
│   │   ├── pose_estimator.py              # YOLOv8x-Pose wrapper
│   │   ├── pose_features.py               # 24-dim feature extraction
│   │   └── activity_classifier.py         # Engagement classification
│   ├── utils/
│   │   ├── utils.py                       # Helper functions
│   │   └── camera_utils.py                # Camera support
│   └── __init__.py
├── scripts/
│   ├── enroll_students.py        # Student enrollment script
│   ├── train_svm.py              # Train SSA-SVM classifier
│   ├── manage_students.py        # Student management
│   └── run_system.py             # Main system entry point
├── yolov8m.pt                    # Detection model (Git LFS)
├── yolov8x-pose.pt               # Pose model (Git LFS)
├── requirements.txt
├── check_gpu.py
└── README.md
```

---

## ⚙️ Configuration

Edit `config/config.yaml` to customize the system:

```yaml
detection:
  model: yolov8m.pt
  confidence: 0.5
  device: 0           # GPU ID (use 'cpu' for CPU-only)

identification:
  mobilenet_version: mobilenet_v3_large
  svm_threshold: 0.7
  ssa:
    population_size: 25
    max_iterations: 80

engagement:
  pose_model: yolov8x-pose.pt
  categories:
    - highly_engaged
    - moderately_engaged
    - distracted
    - disengaged
    - phone_usage

privacy:
  local_only: true
  encrypt_embeddings: true
  auto_delete_sessions: false
  retention_days: 30
```

---

## 📊 Performance Targets (RTX 3050)

| Metric | Target |
|--------|--------|
| FPS (60 students) | 15–20 |
| Detection Accuracy | >95% |
| Re-ID Accuracy | >90% |
| Engagement Accuracy | >80% |
| VRAM Usage | <3.5 GB |
| Latency | <100 ms |

---

## 🔒 Privacy & Security

- **Local-Only Processing** — No data leaves the machine
- **AES-256 Encryption** — Face embeddings are encrypted at rest
- **No Raw Video Storage** — Only processed metadata is saved
- **GDPR/FERPA Aligned** — Designed for educational data protection
- **Configurable Retention** — Auto-delete old sessions

---

## 🧠 Algorithm Details

### SSA-SVM (Sparrow Search Algorithm)

Optimizes SVM hyperparameters (C, gamma, kernel):

1. **Population**: 25 sparrows (candidate parameter sets)
2. **Producers (20%)**: Explore the parameter search space
3. **Scroungers (80%)**: Exploit the best known solutions
4. **Anti-Predation**: Random jumps to escape local optima
5. **Fitness Function**: Cross-validation accuracy

### Pose Engagement Features (24-D)

| Group | Dims | Features |
|-------|------|---------|
| Head Pose | 4 | pitch, yaw, looking_down, looking_up |
| Body Posture | 4 | shoulder_angle, torso_lean, forward_lean, slouching |
| Hand Activity | 8 | hand_raised, writing, phone_usage, hand_on_face, ... |
| Temporal | 8 | pose_stability, movement_freq, fidgeting, activity_level, ... |

---

## 🐛 Troubleshooting

<details>
<summary><b>GPU Not Detected</b></summary>

```bash
python check_gpu.py
# or
python -c "import torch; print(torch.cuda.is_available())"
```

Install CUDA-enabled PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
</details>

<details>
<summary><b>Mobile Camera Not Connecting</b></summary>

- Ensure phone and PC are on the **same Wi-Fi network**
- Check Windows Firewall isn't blocking the port
- Use `http://` not `https://`
- Try appending `/shot.jpg` to the URL
</details>

<details>
<summary><b>Low FPS</b></summary>

- Reduce detection confidence threshold in `config.yaml`
- Use `yolov8s.pt` instead of `yolov8m.pt`
- Set `frame_skip > 1` to skip frames
- Enable TensorRT optimization
</details>

<details>
<summary><b>Model Download Issues</b></summary>

YOLOv8 models auto-download on first run (requires internet). Alternatively, pull via Git LFS:
```bash
git lfs pull
```
</details>

---

## 📖 References

- **Fan et al. (2025)** — *Large-Scale Multi-Person Identification in Classroom via MobileNet+SSA-SVM*
- **Wang (2025)** — *Pose-based Student Engagement Modeling in Classroom Environments*
- **JAIEA (2025)** — *Multimodal Engagement Analysis using Body Language and Temporal Dynamics*

---

## 🚀 Roadmap

- [ ] TensorRT optimization for faster inference
- [ ] LSTM for temporal engagement modeling
- [ ] Attention heatmap visualization
- [ ] Multi-camera support
- [ ] Real-time alert system for teachers
- [ ] Detailed analytics dashboard export

---

## 📝 License

This project is intended for **educational and research purposes**.

---

*Built with ❤️ using state-of-the-art computer vision and machine learning*
