<div align="center">

<!-- BANNER -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0f0c29,50:302b63,100:24243e&height=200&section=header&text=CIS%20v2&fontSize=80&fontColor=00f5ff&fontAlignY=38&desc=Criminal%20Identification%20System&descAlignY=60&descColor=ffffff&animation=fadeIn"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org)
[![License](https://img.shields.io/badge/License-Research%20Only-red?style=for-the-badge)](LICENSE)
[![Team](https://img.shields.io/badge/Team-BioFuse-00f5ff?style=for-the-badge)](https://github.com)
[![Event](https://img.shields.io/badge/IGNISIA-2026-ff6b35?style=for-the-badge)](https://github.com)

<br/>

> ### 🔍 Real-time multi-modal biometric identification  
> ### fusing **Face · Gait · Behavior** analysis in a single pipeline

<br/>

</div>

---

## ⚡ What is CIS v2?

**CIS v2** is an AI-powered public safety tool built for the **Techathon** competition by **Team Runtime Error**. It fuses three independent computer-vision engines — face recognition, gait analysis, and behavioral detection — into a single adaptive verdict pipeline.

```
 Live Camera / Video / Image
         │
         ▼
 ┌───────────────────────────────────────────┐
 │              FUSION ENGINE                │
 │                                           │
 │  👁 Face Analyzer      (weight: 45%)      │
 │  🚶 Gait Analyzer      (weight: 30%)      │
 │  🧠 Behavior Analyzer  (weight: 25%)      │
 └───────────────────────────────────────────┘
         │
         ▼
  🚨 CRIMINAL  |  ⚠️ WATCH LIST  |  ✅ CLEAR
```

---

## 🎯 Verdict System

| Score | Verdict |
|:---:|:---|
| `> 62%` | 🚨 **CRIMINAL** — High-confidence match |
| `45% – 62%` | ⚠️ **WATCH LIST** — Monitor subject |
| `< 45%` | ✅ **CLEAR** — No threat detected |

Weights **auto-redistribute** if a module fails (e.g. face hidden). A **+8% consensus bonus** is applied when 2+ modules independently agree on high suspicion.

---

## 🧠 How It Works

<details>
<summary><b>👁 Face Analyzer</b> — click to expand</summary>

<br/>

- **Detection**: Viola-Jones Haar Cascade (`haarcascade_frontalface_default.xml`) with profile fallback
- **Eye Detection**: Haar cascade on upper face ROI → inter-ocular distance + eye count
- **Feature Extraction**: Brightness, contrast, sharpness (Laplacian variance), face symmetry, head tilt, face ratio
- **32-dim Feature Vector**: 8×4 px normalized face thumbnail + 4 biometric scalars
- **Suspicion Scoring**: Penalizes masking, extreme head tilt, overexposure, low sharpness, asymmetry

</details>

<details>
<summary><b>🚶 Gait Analyzer</b> — click to expand</summary>

<br/>

- **Background Subtraction**: MOG2 (Mixture of Gaussians) to isolate moving foreground
- **Silhouette Energy Image (SEI)**: Accumulated motion masks across N frames
- **Features**: Step frequency (FFT peak detection), torso sway (horizontal centroid variance), arm swing, vertical bounce (RMS centroid delta)
- **Matching**: Cosine similarity against stored gait templates in criminal database

</details>

<details>
<summary><b>🧠 Behavior Analyzer</b> — click to expand</summary>

<br/>

- **Optical Flow**: Lucas-Kanade pyramidal (`cv2.calcOpticalFlowPyrLK`) tracks point features across frames
- **Detects**: Loitering, erratic movement, proximity to restricted zones, concealment posture
- **Temporal Window**: Sliding buffer of 15 frames for motion statistics
- **Face Exclusion**: Face ROI pixels masked out to isolate pure body behavior

</details>

---

## 📷 Input Modes

| Mode | Description |
|------|-------------|
| 📷 **Image Upload** | Single image → instant verdict with annotated bounding box |
| 📹 **Video Upload** | Frame-by-frame analysis with live overlay + final aggregated report |
| 🎥 **Live Webcam** | 3-scan pipeline (30 frames × 3 passes) → highest-accuracy verdict |
| 🗄️ **Database** | View 10 pre-seeded suspects, search records, view detection history |

### 🎥 3-Scan Webcam Pipeline

```
Scan 1/3  ──►  Face primary analysis        (30 frames)
     ↓
Scan 2/3  ──►  Gait + behavioral analysis   (30 frames)
     ↓
Scan 3/3  ──►  Final consolidation + DB     (30 frames)
     ↓
  ► FINAL VERDICT  (weighted avg of 3 scans)
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/criminal-identification-system-v2.git
cd criminal-identification-system-v2
```

### 2. Install dependencies
```bash
pip install opencv-python pillow numpy

# Optional — for full gait analysis
pip install mediapipe
```

### 3. Run the application
```bash
# Windows — just double-click:
START_V2.bat

# Or run directly:
python cis_v2.py
```

---

## 📁 Project Structure

```
criminal_identification_system_v2/
│
├── cis_v2.py                  ← Main GUI (Tkinter, 4 tabs)
├── START_V2.bat               ← Windows one-click launcher
├── requirements.txt
│
├── modules/
│   ├── face_analyzer.py       ← Haar cascade + 32-dim feature vectors
│   ├── gait_analyzer.py       ← MOG2 + SEI + gait features
│   ├── behavior_analyzer.py   ← Optical flow + loitering + posture
│   ├── fusion_engine.py       ← Adaptive fusion + cosine DB search
│   └── scanner.py             ← 3-scan orchestrator + camera logic
│
├── database/
│   ├── db_manager.py          ← SQLite CRUD + similarity search
│   └── cis_v2.sqlite          ← Auto-created on first run
│
├── config/
│   └── settings.py            ← All thresholds, weights, paths
│
└── logs/                      ← Auto-created log files
```

---

## 📦 Requirements

| Package | Version |
|---------|---------|
| Python | 3.8+ |
| opencv-python | 4.8+ |
| Pillow | 10.0+ |
| NumPy | 1.24+ |
| mediapipe *(optional)* | 0.10+ |

---

## 🗄️ Database

- **Engine**: SQLite (no server, fully local)
- **Pre-seeded**: 10 criminal suspects with 32-dim face feature vectors
- **Detection Log**: Every scan timestamped with verdict, confidence breakdown, and mode
- **Similarity Search**: Cosine similarity on face feature vectors  
  - Match > 70% → **+18% confidence boost**  
  - Match > 55% → **+8% confidence boost**

---

## ⚙️ Key Configuration (`config/settings.py`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `FACE_WEIGHT` | 0.45 | Face module contribution |
| `GAIT_WEIGHT` | 0.30 | Gait module contribution |
| `BEHAVIOR_WEIGHT` | 0.25 | Behavior module contribution |
| `CRIMINAL_THRESHOLD` | 0.62 | Fusion score for CRIMINAL verdict |
| `WATCHLIST_THRESHOLD` | 0.45 | Fusion score for WATCH LIST verdict |
| `CONSENSUS_BONUS` | 0.08 | Bonus when 2+ modules agree |
| `WEBCAM_SCAN_FRAMES` | 30 | Frames captured per scan pass |
| `VIDEO_SAMPLE_EVERY_N` | 5 | Analyze every Nth frame in video mode |

---

## ⚠️ Legal Disclaimer

> This system is developed **strictly for authorized law enforcement, academic research, and security research purposes only.**  
> Unauthorized surveillance, profiling, or biometric data collection may violate applicable laws including GDPR, CCPA, and local privacy regulations.  
> **All data is processed and stored locally — no cloud transmission occurs.**  
> The developers assume no liability for misuse of this system.

---

## 👥 Team

**Runtime Error** —  AI for Public Safety Track

---

<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:24243e,50:302b63,100:0f0c29&height=100&section=footer"/>

*Built with ❤️ by Team Runtime Error | 

</div>
