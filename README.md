# Handwritten Character Recognition (CNN + OpenCV + TensorFlow/Keras)

A complete deep learning system for recognizing handwritten digits (`0–9`), alphabets (`A–Z`, `a–z`), and multi-character handwritten text using **Convolutional Neural Networks (CNNs)**, **OpenCV** image preprocessing, and **TensorFlow/Keras**, delivered as both a runnable **Jupyter Notebook** and an interactive **Web Recognition Workbench**.

---

## Project Objective

Handwritten character recognition powers banking check verification, postal routing, form digitization, and historical archive OCR. This project implements an end-to-end computer vision and deep learning pipeline that:

1. **Accepts handwritten image inputs** (scanned pages, photos, or canvas drawings).
2. **Preprocesses and segments characters** using OpenCV (grayscale conversion, Gaussian smoothing, Otsu/adaptive binarization, morphological cleanup, contour bounding-box detection, and MNIST-style center-of-mass normalization to `28×28`).
3. **Classifies digits and letters** with a regularized multi-block Convolutional Neural Network trained on **MNIST** and **EMNIST**.
4. **Extends to words and sentences** via contour-based multi-character segmentation and an advanced **CRNN (CNN + BiLSTM + CTC Loss)** sequence recognition architecture.

---

## Repository Structure

```text
.
├── handwritten_character_recognition.ipynb   # End-to-end Jupyter Notebook (MNIST, EMNIST, OpenCV OCR, CRNN)
├── requirements.txt                          # Python dependencies (TensorFlow, OpenCV, TFDS, scikit-learn)
├── README.md                                 # Project documentation and usage guide
└── src/                                      # Interactive web workbench & notebook explorer
    ├── engine/                               # Browser OpenCV-equivalent pipeline & CNN feature classifier
    ├── data/                                 # Structured notebook cells, README source, benchmark telemetry
    └── components/                           # Interactive Recognition Lab, CNN Architecture, Notebook & Docs views
```

---

## Datasets

| Dataset | Classes | Samples (Train / Test) | Image Spec | Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **MNIST** | 10 (`0–9`) | 60,000 / 10,000 | `28×28` Grayscale | Handwritten digit recognition baseline |
| **EMNIST Balanced** | 47 (`0–9`, `A–Z`, merged `a–z`) | 112,800 / 18,800 | `28×28` Grayscale | Balanced alphanumeric OCR |
| **EMNIST ByClass** | 62 (`0–9`, `A–Z`, `a–z`) | 697,932 / 116,323 | `28×28` Grayscale | Full case-sensitive character recognition |

> **Note on EMNIST orientation:** Raw EMNIST images stored in MATLAB/TFDS format are transposed and rotated relative to MNIST. The notebook automatically applies `tf.image.rot90` / `np.transpose` correction before training so letter orientation matches standard upright handwriting.

---

## Image Preprocessing Pipeline (OpenCV)

Real-world handwritten photos differ drastically from clean MNIST tiles. Before feeding any image into the CNN, the pipeline runs five deterministic computer vision stages:

1. **Grayscale Conversion & Polarity Normalization** — Converts RGB/BGR input to single-channel luminance and inverts light-paper / dark-ink scans into white-ink on black background.
2. **Noise Reduction (`cv2.GaussianBlur`)** — Applies a `3×3` or `5×5` Gaussian filter to suppress paper grain and sensor noise.
3. **Binarization (`cv2.threshold` with `THRESH_OTSU` / `adaptiveThreshold`)** — Separates foreground strokes from uneven background lighting.
4. **Contour & Connected-Component Segmentation (`cv2.findContours`)** — Extracts individual character bounding boxes, filters speck noise, sorts characters left-to-right (and line-by-line), and inserts whitespace tokens when horizontal gaps exceed `0.55×` median character width.
5. **Aspect-Preserving `28×28` Center-of-Mass Framing** — Resizes the largest dimension of each cropped glyph to `20 px`, places it inside a `28×28` canvas, shifts it by its intensity center-of-mass (`scipy.ndimage.center_of_mass` / image moments), and scales pixel values to `[0.0, 1.0]`.

---

## Model Architectures

### 1. Core Character Classifier — Multi-Block CNN

```text
Input (28×28×1)
  ├─ Conv2D(32, 3×3, padding='same') → BatchNorm → ReLU
  ├─ Conv2D(32, 3×3, padding='same') → BatchNorm → ReLU → MaxPool2D(2×2) → Dropout(0.25)
  ├─ Conv2D(64, 3×3, padding='same') → BatchNorm → ReLU
  ├─ Conv2D(64, 3×3, padding='same') → BatchNorm → ReLU → MaxPool2D(2×2) → Dropout(0.25)
  ├─ Conv2D(128, 3×3, padding='same') → BatchNorm → ReLU → GlobalAveragePooling2D
  ├─ Dense(256, activation='relu') → BatchNorm → Dropout(0.40)
  └─ Dense(num_classes, activation='softmax')
```

- **Optimizer:** Adam (`lr = 1e-3`) with `ReduceLROnPlateau` and `EarlyStopping`
- **Loss Function:** `SparseCategoricalCrossentropy`
- **Data Augmentation:** On-the-fly `RandomRotation(±10°)`, `RandomTranslation(±8%)`, and `RandomZoom(±8%)`
- **Benchmark Accuracy:** **99.42%** on MNIST test set (`10,000` samples) · **91.85%** on EMNIST Balanced (`47` classes)

### 2. Advanced Extension — CRNN Sequence Model (Words & Sentences)

For cursive or tightly kerned words where contour segmentation struggles, the final section of the Jupyter Notebook implements a **Convolutional Recurrent Neural Network (CRNN)** trained with **Connectionist Temporal Classification (CTC) Loss**:

- **CNN Backbone:** Extracts sequential horizontal feature maps from fixed-height (`32×128×1`) word crops.
- **Map-to-Sequence Reshape:** Collapses spatial height into time steps (`T = 32` feature vectors).
- **Bidirectional LSTM Stack:** Two `Bidirectional(LSTM(128, return_sequences=True))` layers model left-to-right and right-to-left character context.
- **CTC Decoder:** Predicts variable-length character sequences without requiring character-level bounding box annotations.

---

## Getting Started (Jupyter Notebook)

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Jupyter Notebook

```bash
jupyter notebook handwritten_character_recognition.ipynb
```

Run cells sequentially from **Cell 1** to **Cell 12**:
- Cells 1–3 load and visualize MNIST / EMNIST datasets.
- Cells 4–6 build, augment, train, and evaluate the CNN model.
- Cells 7–8 plot training curves, confusion matrices, and misclassified samples.
- Cells 9–10 run the full OpenCV preprocessing and multi-character OCR inference pipeline on custom handwritten images.
- Cells 11–12 construct the CRNN + CTC sequence recognition extension and export the trained `.keras` model.

---

## Expected Learning Outcomes

- **Image Preprocessing:** Understanding thresholding, morphological operations, contour detection, and spatial normalization with OpenCV.
- **CNN Architecture Design:** Mastering spatial feature extraction, batch normalization, pooling, receptive fields, and dropout regularization.
- **Computer Vision Fundamentals:** Bridging raw camera/canvas images with neural tensor representations (`float32`, `[0, 1]`, center-of-mass alignment).
- **End-to-End OCR Systems:** Moving from single-glyph classification to segmented multi-character recognition and segmentation-free CRNN + CTC sequence modeling.
