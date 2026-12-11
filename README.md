# AI Building Damage Assessment System

An AI tool that looks at a **ground-level photo of a building** and tells you how badly it is damaged. It shows how **confident** the model is, **flags uncertain cases** for a human inspector, and uses **Grad-CAM heat maps** to show what the model looked at.

> After an earthquake, flood, fire or storm, thousands of buildings need checking and inspectors cannot visit them all at once. This tool helps teams decide **which buildings to visit first**. It supports human inspectors. It does **not** replace them.

Built as part of the **Digital Egypt Pioneers Initiative (DEPI)** AI & Machine Learning track.

---

## Table of Contents

1. [What does it do?](#what-does-it-do)
2. [Damage classes](#damage-classes)
3. [How it works](#how-it-works)
4. [Dataset](#dataset)
5. [Models](#models)
6. [Results](#results)
7. [The app](#the-app)
8. [Project structure](#project-structure)
9. [Installation and usage](#installation-and-usage)
10. [Tech stack](#tech-stack)
11. [Limitations](#limitations)
12. [Team](#team)
13. [References](#references)

---

## What does it do?

You upload a photo of a building and the app gives you:

| Output | What it means |
|---|---|
| **Damage class** | One of three levels: MINOR, MAJOR or DESTROYED |
| **Confidence score** | How sure the model is about its answer (0-100%) |
| **"Needs human inspection" flag** | Shown when the confidence is below a threshold, so an inspector double-checks |
| **Grad-CAM heat map** | Highlights the parts of the image that influenced the decision |
| **Safety disclaimer** | A reminder that the result is preliminary, not a professional assessment |

Bad inputs (wrong file type, too large, corrupt image) are rejected with a clear error message and the app does not crash.

## Damage classes

The model sorts every photo into exactly one of three classes:

| Class | Meaning |
|---|---|
| **MINOR** | A normal building with no visible damage (used as a control class) |
| **MAJOR** | A building affected by **flooding** |
| **DESTROYED** | A **collapsed** building or a building damaged by **fire** |

> In the app these appear with friendlier names: *Minor / No Damage*, *Major Flood Damage* and *Damaged*.

## How it works

```
Upload photo
     |
Validate image (format, size, readable?)
     |
Preprocess (resize to 224x224, normalize)
     |
Model predicts class probabilities (softmax)
     |
Confidence below threshold?
     |-- Yes --> flag "Needs human inspection"
     |-- No  --> show result normally
     |
Grad-CAM heat map + safety disclaimer
```

The app runs on a single machine. Uploaded images are processed **in memory only** and are never stored or sent anywhere.

## Dataset

- **2,470 RGB images** (JPG) after cleaning.
- Cleaned with a data pipeline: corrupt files removed, exact and near-duplicate images detected (MD5 and perceptual hashing), and a leakage check confirmed no duplicates between train and test.
- Split with a fixed seed (42) into **70% train / 15% validation / 15% test**, keeping the same class proportions in each split.

| Split | DESTROYED | MAJOR | MINOR | Total |
|---|---|---|---|---|
| Train | 722 | 367 | 640 | 1,729 |
| Validation | 155 | 79 | 137 | 371 |
| Test | 155 | 79 | 136 | 370 |
| **Total** | **1,032** | **525** | **913** | **2,470** |

The MAJOR class is the smallest, so **class weights** and **label smoothing** are used during training.

<!-- TODO: add the dataset name and link (Hugging Face) -->

**Preprocessing:** resize to 224 x 224, normalize with ImageNet mean and std, fix photo rotation using EXIF data.
**Augmentation (training only):** random horizontal flip, small rotation, random zoom.

## Models

Two approaches were trained and compared:

1. **CNN baseline**: a small 4-block convolutional network trained from scratch. It gives us a benchmark to beat.
2. **Transfer learning**: pretrained **ResNet50** and **EfficientNet** (ImageNet weights) fine-tuned for our 3 classes.

Training setup: AdamW optimizer, weighted cross-entropy loss with label smoothing, learning-rate scheduler, early stopping and best-checkpoint saving on a Tesla T4 GPU.

## Results

Evaluated on the held-out **test set (370 images)** that the model never saw during training:

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| MINOR | 0.87 | 0.96 | 0.92 |
| MAJOR | 0.87 | 0.92 | 0.90 |
| DESTROYED | 0.98 | 0.86 | 0.91 |
| **Accuracy** | | | **91.08%** |
| **Macro average** | 0.91 | 0.92 | **0.91** |

<!-- TODO: confirm these numbers belong to the model used in the app, and add the confusion matrix image -->

**What the numbers say:** the model finds flood damage well, and when it says DESTROYED it is almost always right. Some destroyed buildings are still missed (for example partly hidden fire damage), which is exactly why low-confidence cases are flagged for a human.

## The app

A simple one-page web app built with **Streamlit**:

1. Upload a JPG or PNG photo (or pick a sample image).
2. Click **Analyze Image**.
3. Read the predicted class, confidence and probability breakdown.
4. Check the Grad-CAM heat map to see what the model focused on.
5. If you see the **"Needs human inspection"** warning, send an inspector to verify.

Colors: green for MINOR, orange for MAJOR, red for DESTROYED, and amber for the human-review warning.

<!-- TODO: add screenshots here, e.g. ![Upload screen](docs/screenshots/upload.png) -->

## Project structure

<!-- Adjust the names below to match your repository -->

```
AI-Building-Damage-Assessment-System/
|-- app.py                  # Streamlit app
|-- models/                 # Trained model checkpoint (.pt / .pth)
|-- data_pipeline/          # audit, duplicate check, cleaning, splitting, leakage check
|-- notebooks/              # CNN baseline and transfer learning training notebooks
|-- docs/                   # Project documentation and screenshots
|-- requirements.txt        # Python dependencies
`-- README.md
```

## Installation and usage

**Requirements:** Python 3.10 or newer and about 4 GB of RAM. A GPU is optional and only needed for retraining.

```bash
# 1. Clone the repository
git clone https://github.com/badrragab22/AI-Building-Damage-Assessment-System.git
cd AI-Building-Damage-Assessment-System

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Put the trained model file inside the models/ folder

# 5. Run the app
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Deep learning | PyTorch, torchvision |
| Metrics and splitting | scikit-learn, NumPy, Pandas |
| Image handling | Pillow, ImageHash |
| Explainability and plots | Grad-CAM, Matplotlib |
| Web app | Streamlit |
| Training | Google Colab / Kaggle (Tesla T4 GPU), Git and GitHub |

## Limitations

Please read these before relying on the output:

- The classes come from the **dataset's image categories** (normal, flood, collapsed, fire), not from expert-labelled structural damage grades. The model may partly learn the **type of scene** rather than the real damage severity.
- It classifies **one photo at a time** and does not estimate a damage percentage.
- Results on photos from other disasters, countries or cameras may be **less reliable**.
- The output is **preliminary**. It does **not** replace a professional structural assessment, and no safety or occupancy decision should be made from it alone.

## Team

- Badr Ragab Ahmed
- Doha Hesham Hassanein El-Khatib
- Fatma Ibrahim Ahmed
- Malak Adham Mohamed
- Mennatallah Saeed Mohamed El-Sayed Mogahed
- Nayera Maged Ibrahim

## References

1. R. Gupta et al., "Creating xBD: A Dataset for Assessing Building Damage from Satellite Imagery," CVPR Workshops, 2019.
2. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
3. M. Tan, Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML, 2019.
4. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," ICCV, 2017.

---

*For non-commercial, academic use only. This project is not production-ready.*
