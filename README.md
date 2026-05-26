# Iris Recognition System
### Biometric Authentication using Siamese Neural Networks

---

## Project Overview

An end-to-end biometric authentication system that uses a Siamese Convolutional Neural Network to authenticate users via iris recognition. The system supports live webcam capture, image upload, user registration (Signup), and user authentication (Login) — all through a Tkinter desktop GUI.

---

**Minimum requirements for training:**
- At least **2 different people** in the dataset
- At least **2 images per person** for pair generation
- Recommended: **10+ images per person** for robust evaluation

**Compatible public datasets:**
- [CASIA-Iris-Thousand](http://www.cbsr.ia.ac.cn/china/Iris%20Databases%20CH.asp) (1000 subjects)
- [MMU Iris Database](https://www.cs.princeton.edu/~andyz/irisrecognition) (46 subjects)
- [IITD Iris Database](https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Iris.htm)

---

## Installation

### Step 1: Create Python Virtual Environment

```powershell
python -m venv venv
```

### Step 2: Activate Environment

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows CMD
venv\Scripts\activate.bat
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Set VSCode Interpreter (if using VSCode)

Press `Ctrl+Shift+P` → "Python: Select Interpreter" → Choose `./venv/Scripts/python.exe`

---

## Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| **CPU** | Any modern x86-64 | Intel Core i5+ or Ryzen 5+ |
| **RAM** | 4 GB | 8 GB |
| **GPU** | Not required | NVIDIA GPU with CUDA (optional, speeds up training) |
| **Storage** | 500 MB free | 2 GB free (for datasets) |
| **Webcam** | Required for live capture | Any USB or built-in camera |

> **Note:** This project is designed to run on CPU. No GPU or CUDA configuration is needed.

---

## Usage Instructions

### Training the Model

#### Option A: Train via the GUI
1. Place preprocessed images in `data/processed/` OR run the batch preprocessing first
2. Run the app: `python app.py`
3. Click the **Train Model** button in the GUI

#### Option B: Train via command line
```powershell
# Step 1: If you have a raw dataset, preprocess it first
cd src
python preprocess_raw_dataset.py
cd ..

# Step 2: Train the Siamese network
python src/model.py
```

Training will:
- Load all images from `data/processed/`
- Generate positive and negative pairs
- Train for up to 30 epochs with EarlyStopping (stops automatically)
- Save the model to `src/models/siamese_model.keras`
- Save embeddings to `embeddings/embeddings.npz`

---

### Registering a New User (Signup)

**Via File Upload:**
1. Run `python app.py`
2. Click **Signup → Upload Images**
3. Enter the person's name when prompted
4. Select 3–10 eye images from your filesystem

**Via Webcam:**
1. Run `python app.py`
2. Click **Signup → Use Webcam**
3. Enter the person's name
4. Look into the camera; press `SPACE` to capture, `ESC` to stop
5. Repeat 3 times for better accuracy

The system will extract the embedding from each image, average them, and save to the database. No retraining required.

---

### Authenticating (Login)

**Via File Upload:**
1. Click **Login → Upload Image**
2. Select a single eye image
3. The system computes your embedding and finds the closest match

**Via Webcam:**
1. Click **Login → Use Webcam**
2. Look into the camera; press `SPACE` to capture
3. The system authenticates immediately

If the distance to the closest stored embedding is below the optimal threshold, access is granted and the user's secure notes file is opened.

---

### Running the Evaluation Suite

```powershell
python src/evaluate.py
```
---

### Resetting the Embedding Database

If you retrain the model, all stored embeddings are invalidated (because the new model produces a different embedding space). Run:

```powershell
python reset_embeddings.py
```

Then re-register all users.

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `Error loading model` on startup | Model not trained yet | Run `python src/model.py` first |
| `No person directories found` | Processed data folder empty | Run `preprocess_raw_dataset.py` or register via Signup |
| `Need at least 2 classes` error | Only 1 person in dataset | Add images of at least 2 different people |
| Webcam shows black screen | Camera index issue | Check that no other app is using the webcam |
| Login always returns "Unknown" | Threshold too strict or bad embeddings | Re-register the user with better-lit images |
| `RandomBrightness` import error | Keras version < 2.12 | Run `pip install --upgrade keras tensorflow` |
| Out of memory during training | Dataset too large for RAM | Reduce number of pairs or add a data generator |

---

## Model Architecture Summary

```
Base Network (Shared):
  Input:              (128, 128, 1)
  RandomBrightness:   Augmentation (factor=0.2)
  RandomContrast:     Augmentation (factor=0.2)
  Conv2D(32, 3×3):    → (128, 128, 32)
  BatchNorm:          Stabilize activations
  MaxPooling:         → (64, 64, 32)
  Conv2D(64, 3×3):    → (64, 64, 64)
  BatchNorm:          Stabilize activations
  MaxPooling:         → (32, 32, 64)
  GlobalAvgPooling:   → (64,)   [replaces Flatten's (65,536,)]
  Dropout(0.3):       Regularization
  Dense(128):         → (128,)  ← Embedding vector

Siamese Head:
  Input A → Base Network → Embedding A (128,)
  Input B → Base Network → Embedding B (128,)
  Lambda(euclidean_distance) → Distance scalar
  Loss: Contrastive Loss (margin=1.0)
  Optimizer: Adam (lr=0.001)
  Callbacks: EarlyStopping(patience=5), ReduceLROnPlateau(factor=0.5)
```

---
