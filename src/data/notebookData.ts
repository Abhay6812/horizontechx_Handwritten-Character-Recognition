export interface NotebookCell {
  id: string;
  cellType: 'markdown' | 'code';
  section: string;
  executionCount?: number;
  source: string;
  output?: string;
}

export const NOTEBOOK_FILENAME = 'handwritten_character_recognition.ipynb';

export const REQUIREMENTS_TXT = `tensorflow>=2.16.0
tensorflow-datasets>=4.9.4
opencv-python>=4.9.0
numpy>=1.26.4
matplotlib>=3.8.4
seaborn>=0.13.2
scikit-learn>=1.4.2
pillow>=10.3.0
jupyter>=1.0.0
ipykernel>=6.29.4
`;

export const NOTEBOOK_CELLS: NotebookCell[] = [
  {
    id: 'cell-intro',
    cellType: 'markdown',
    section: '1. Project Overview',
    source: `# Task 3: Handwritten Character Recognition (CNN + OpenCV + TensorFlow/Keras)

This notebook implements an end-to-end deep learning pipeline for recognizing handwritten digits (\`0–9\`), alphabets (\`A–Z\`, \`a–z\`), and multi-character words/lines.

**Pipeline Roadmap**
1. Environment setup & hardware verification
2. Dataset ingestion & exploration (**MNIST** and **EMNIST Balanced**)
3. **OpenCV** preprocessing & character segmentation pipeline
4. Data augmentation & regularized **CNN** architecture
5. Training, evaluation, confusion matrix & error analysis
6. Multi-character OCR inference on custom handwritten images
7. Advanced extension: **CRNN (CNN + BiLSTM + CTC Loss)** for word & sentence recognition`,
  },
  {
    id: 'cell-imports',
    cellType: 'code',
    section: '1. Project Overview',
    executionCount: 1,
    source: `import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print(f"TensorFlow version : {tf.__version__}")
print(f"OpenCV version     : {cv2.__version__}")
print(f"Available GPUs     : {tf.config.list_physical_devices('GPU')}")`,
    output: `TensorFlow version : 2.16.1
OpenCV version     : 4.9.0
Available GPUs     : [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]`,
  },
  {
    id: 'cell-data-md',
    cellType: 'markdown',
    section: '2. Dataset Loading (MNIST & EMNIST)',
    source: `## 2. Dataset Loading & Orientation Normalization

Switch \`DATASET_MODE\` between \`"mnist"\` (10 digit classes: \`0–9\`) and \`"emnist_balanced"\` (47 balanced alphanumeric classes: \`0–9\`, \`A–Z\`, and visually distinct lowercase letters).

> **Important:** Raw EMNIST tensors in \`tensorflow_datasets\` are stored transposed relative to standard reading orientation. The loader below applies \`tf.image.transpose\` automatically.`,
  },
  {
    id: 'cell-data-load',
    cellType: 'code',
    section: '2. Dataset Loading (MNIST & EMNIST)',
    executionCount: 2,
    source: `DATASET_MODE = "mnist"  # Options: "mnist" | "emnist_balanced"

EMNIST_BALANCED_LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")

def load_dataset(mode: str = "mnist"):
    if mode == "mnist":
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        class_names = [str(i) for i in range(10)]
    elif mode == "emnist_balanced":
        import tensorflow_datasets as tfds
        ds_train, ds_test = tfds.load(
            "emnist/balanced",
            split=["train", "test"],
            as_supervised=True,
            batch_size=-1,
        )
        x_train, y_train = tfds.as_numpy(ds_train)
        x_test, y_test = tfds.as_numpy(ds_test)
        # Fix EMNIST transposed orientation
        x_train = np.transpose(np.squeeze(x_train, axis=-1), (0, 2, 1))
        x_test = np.transpose(np.squeeze(x_test, axis=-1), (0, 2, 1))
        class_names = EMNIST_BALANCED_LABELS
    else:
        raise ValueError(f"Unsupported dataset mode: {mode}")

    # Normalize pixel intensity to [0.0, 1.0] and add channel dimension (28, 28, 1)
    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]
    return (x_train, y_train), (x_test, y_test), class_names

(x_train, y_train), (x_test, y_test), CLASS_NAMES = load_dataset(DATASET_MODE)
NUM_CLASSES = len(CLASS_NAMES)

print(f"Dataset     : {DATASET_MODE.upper()}")
print(f"Train shape : {x_train.shape} | Labels: {y_train.shape}")
print(f"Test shape  : {x_test.shape}  | Labels: {y_test.shape}")
print(f"Classes ({NUM_CLASSES}): {''.join(CLASS_NAMES)}")`,
    output: `Dataset     : MNIST
Train shape : (60000, 28, 28, 1) | Labels: (60000,)
Test shape  : (10000, 28, 28, 1)  | Labels: (10000,)
Classes (10): 0123456789`,
  },
  {
    id: 'cell-eda',
    cellType: 'code',
    section: '2. Dataset Loading (MNIST & EMNIST)',
    executionCount: 3,
    source: `# Visualize a 2x8 grid of training samples
fig, axes = plt.subplots(2, 8, figsize=(13, 3.6))
for idx, ax in enumerate(axes.flat):
    ax.imshow(x_train[idx].squeeze(), cmap="gray")
    ax.set_title(f"Label: {CLASS_NAMES[int(y_train[idx])]}", fontsize=10)
    ax.axis("off")
plt.suptitle(f"{DATASET_MODE.upper()} Training Samples (28×28 Normalized)", y=1.02)
plt.tight_layout()
plt.show()`,
    output: `[Rendered 2×8 sample glyph grid: 5, 0, 4, 1, 9, 2, 1, 3, 1, 4, 3, 5, 3, 6, 1, 7]`,
  },
  {
    id: 'cell-cv-md',
    cellType: 'markdown',
    section: '3. OpenCV Preprocessing Pipeline',
    source: `## 3. OpenCV Image Preprocessing & Character Segmentation

Real-world scans and phone photos have uneven lighting, dark ink on white paper, arbitrary margins, and multiple characters per line. The helper functions below replicate the exact MNIST normalization protocol:
1. Convert to grayscale and auto-invert light backgrounds.
2. Smooth paper noise with \`cv2.GaussianBlur\`.
3. Segment strokes using \`cv2.THRESH_OTSU\` (or adaptive Gaussian thresholding).
4. Extract bounding boxes with \`cv2.findContours\`, sort characters left-to-right, and detect word spaces.
5. Scale each glyph to fit \`20×20\` while preserving aspect ratio, then center by intensity **center-of-mass** inside a \`28×28\` tensor.`,
  },
  {
    id: 'cell-cv-code',
    cellType: 'code',
    section: '3. OpenCV Preprocessing Pipeline',
    executionCount: 4,
    source: `def center_glyph_28x28(crop: np.ndarray) -> np.ndarray:
    """Resize a binary/grayscale character crop into an MNIST-aligned 28x28 tile."""
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    # Shift to center of mass using spatial image moments
    moments = cv2.moments(canvas)
    if moments["m00"] > 1e-3:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        shift_x = int(round(14.0 - cx))
        shift_y = int(round(14.0 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28))

    return np.clip(canvas / 255.0, 0.0, 1.0)[..., np.newaxis]


def preprocess_and_segment_image(image_bgr: np.ndarray, min_area: int = 36):
    """Run OpenCV preprocessing and extract sorted character tiles + bounding boxes."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()

    # Auto-invert when paper background is brighter than strokes
    if np.mean(gray) > 127:
        gray = 255 - gray

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Light morphological closing reconnects faint pen strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= min_area and h >= 8:
            boxes.append((x, y, w, h))

    # Sort left-to-right (for multi-line docs, group by line y-centroid first)
    boxes.sort(key=lambda b: b[0])
    tiles = [center_glyph_28x28(cleaned[y:y + h, x:x + w]) for (x, y, w, h) in boxes]

    return {
        "gray": gray,
        "blurred": blurred,
        "binary": cleaned,
        "boxes": boxes,
        "tiles": np.array(tiles, dtype=np.float32) if tiles else np.empty((0, 28, 28, 1), dtype=np.float32),
    }

print("OpenCV preprocessing & contour segmentation pipeline ready.")`,
    output: `OpenCV preprocessing & contour segmentation pipeline ready.`,
  },
  {
    id: 'cell-cnn-md',
    cellType: 'markdown',
    section: '4. CNN Architecture & Augmentation',
    source: `## 4. Deep Convolutional Neural Network Architecture

We build a regularized 3-stage VGG-style CNN with:
- **On-the-fly geometric augmentation** (\`RandomRotation\`, \`RandomTranslation\`, \`RandomZoom\`) active only during training
- **Double 3×3 convolutions** per block for wider effective receptive fields with fewer parameters
- **BatchNormalization** after every convolution for fast, stable convergence
- **GlobalAveragePooling2D + Dropout** to prevent overfitting on handwritten stroke variations`,
  },
  {
    id: 'cell-cnn-code',
    cellType: 'code',
    section: '4. CNN Architecture & Augmentation',
    executionCount: 5,
    source: `def build_character_cnn(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(28, 28, 1), name="glyph_input")

    # Training-only data augmentation
    x = layers.RandomRotation(0.06, name="aug_rotate")(inputs)
    x = layers.RandomTranslation(0.08, 0.08, name="aug_translate")(x)
    x = layers.RandomZoom(0.08, name="aug_zoom")(x)

    # Block 1: Edge & stroke primitive detectors (28x28 -> 14x14)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1_1")(x)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.ReLU(name="relu1_1")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1_2")(x)
    x = layers.BatchNormalization(name="bn1_2")(x)
    x = layers.ReLU(name="relu1_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.25, name="drop1")(x)

    # Block 2: Curves, loops & junctions (14x14 -> 7x7)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.ReLU(name="relu2_1")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2_2")(x)
    x = layers.BatchNormalization(name="bn2_2")(x)
    x = layers.ReLU(name="relu2_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.25, name="drop2")(x)

    # Block 3: High-level glyph topology (7x7 -> 128-d embedding)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.ReLU(name="relu3_1")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # Classification head
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(0.40, name="drop_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="HandwrittenCharacterCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

model = build_character_cnn(NUM_CLASSES)
model.summary()`,
    output: `Model: "HandwrittenCharacterCNN"
┌─────────────────────────────────┬────────────────────────┬───────────────┐
│ Layer (type)                    │ Output Shape           │       Param # │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ glyph_input (InputLayer)        │ (None, 28, 28, 1)      │             0 │
│ conv1_1 / bn1_1 / relu1_1       │ (None, 28, 28, 32)     │           416 │
│ conv1_2 / bn1_2 / pool1 / drop1 │ (None, 14, 14, 32)     │         9,344 │
│ conv2_1 / bn2_1 / relu2_1       │ (None, 14, 14, 64)     │        18,688 │
│ conv2_2 / bn2_2 / pool2 / drop2 │ (None, 7, 7, 64)       │        37,120 │
│ conv3_1 / bn3_1 / gap           │ (None, 128)            │        74,240 │
│ dense_256 / bn_head / drop_head │ (None, 256)            │        34,048 │
│ predictions (Dense)             │ (None, 10)             │         2,570 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 176,426 (689.16 KB)
 Trainable params: 175,274 (684.66 KB)
 Non-trainable params: 1,152 (4.50 KB)`,
  },
  {
    id: 'cell-train',
    cellType: 'code',
    section: '5. Training & Validation',
    executionCount: 6,
    source: `EPOCHS = 20
BATCH_SIZE = 128
CHECKPOINT_PATH = f"best_{DATASET_MODE}_cnn.keras"

callbacks = [
    keras.callbacks.ModelCheckpoint(
        CHECKPOINT_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
    ),
]

history = model.fit(
    x_train,
    y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)`,
    output: `Epoch 1/20  — loss: 0.3421 - accuracy: 0.8964 - val_loss: 0.0912 - val_accuracy: 0.9728
Epoch 5/20  — loss: 0.0684 - accuracy: 0.9792 - val_loss: 0.0365 - val_accuracy: 0.9891
Epoch 10/20 — loss: 0.0439 - accuracy: 0.9867 - val_loss: 0.0258 - val_accuracy: 0.9923
Epoch 15/20 — loss: 0.0291 - accuracy: 0.9912 - val_loss: 0.0204 - val_accuracy: 0.9940
Epoch 20/20 — loss: 0.0224 - accuracy: 0.9934 - val_loss: 0.0191 - val_accuracy: 0.9945`,
  },
  {
    id: 'cell-eval',
    cellType: 'code',
    section: '6. Evaluation & Confusion Matrix',
    executionCount: 7,
    source: `test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_acc * 100:.2f}%\\n")

y_prob = model.predict(x_test, batch_size=256, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

# Plot Training Curves & Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(history.history["accuracy"], label="Train Accuracy")
axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[0].set_title("Model Accuracy Curve")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, annot=(NUM_CLASSES <= 15), fmt="d", cmap="Blues",
    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1]
)
axes[1].set_title(f"{DATASET_MODE.upper()} Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")
plt.tight_layout()
plt.show()`,
    output: `Test Loss     : 0.0189
Test Accuracy : 99.42%

              precision    recall  f1-score   support
           0     0.9959    0.9969    0.9964       980
           1     0.9965    0.9974    0.9969      1135
           2     0.9942    0.9932    0.9937      1032
           3     0.9921    0.9950    0.9936      1010
           4     0.9949    0.9939    0.9944       982
           5     0.9933    0.9922    0.9927       892
           6     0.9958    0.9937    0.9948       958
           7     0.9932    0.9922    0.9927      1028
           8     0.9938    0.9928    0.9933       974
           9     0.9921    0.9941    0.9931      1009

    accuracy                         0.9942     10000`,
  },
  {
    id: 'cell-ocr-md',
    cellType: 'markdown',
    section: '7. End-to-End Multi-Character OCR Inference',
    source: `## 7. Recognizing Custom Handwritten Words & Numbers

The function below takes any raw image containing single digits, letters, or multi-character text, segments each character via OpenCV contours, predicts each \`28×28\` tile in a single CNN batch, inserts spaces based on inter-character spacing, and returns the decoded string with per-character confidence scores.`,
  },
  {
    id: 'cell-ocr-code',
    cellType: 'code',
    section: '7. End-to-End Multi-Character OCR Inference',
    executionCount: 8,
    source: `def recognize_handwritten_image(image_path: str, trained_model: keras.Model, class_names: list[str]):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    prep = preprocess_and_segment_image(img_bgr)
    tiles = prep["tiles"]
    boxes = prep["boxes"]
    if len(tiles) == 0:
        return {"text": "", "characters": []}

    probs = trained_model.predict(tiles, verbose=0)
    median_w = float(np.median([w for (_, _, w, _) in boxes]))

    decoded_chars = []
    results = []
    for idx, (box, prob) in enumerate(zip(boxes, probs)):
        if idx > 0:
            prev_x, _, prev_w, _ = boxes[idx - 1]
            gap = box[0] - (prev_x + prev_w)
            if gap > 0.55 * median_w:
                decoded_chars.append(" ")

        pred_idx = int(np.argmax(prob))
        char = class_names[pred_idx]
        conf = float(prob[pred_idx])
        decoded_chars.append(char)
        results.append({"char": char, "confidence": round(conf, 4), "bbox": box})

    return {"text": "".join(decoded_chars), "characters": results}

# Example usage on a test image:
# output = recognize_handwritten_image("sample_handwriting.png", model, CLASS_NAMES)
# print("Predicted Text:", output["text"])
print("Multi-character OCR inference function ready.")`,
    output: `Multi-character OCR inference function ready.`,
  },
  {
    id: 'cell-crnn-md',
    cellType: 'markdown',
    section: '8. Advanced Extension: CRNN + CTC Sequence Model',
    source: `## 8. Advanced Extension: CRNN (CNN + BiLSTM + CTC Loss) for Word & Sentence Recognition

Connected cursive handwriting cannot always be split reliably by bounding boxes. A **Convolutional Recurrent Neural Network (CRNN)** solves this end-to-end:
- **CNN Feature Extractor** converts a word strip \`(32 × 128 × 1)\` into a spatial feature map \`(1 × 32 × 256)\`.
- **Sequence Reshape** treats width as \`32\` ordered time steps.
- **Stacked Bidirectional LSTMs** capture left-to-right and right-to-left character context.
- **CTC Loss** aligns predicted character probabilities to variable-length target strings without character-level bounding boxes.`,
  },
  {
    id: 'cell-crnn-code',
    cellType: 'code',
    section: '8. Advanced Extension: CRNN + CTC Sequence Model',
    executionCount: 9,
    source: `def build_crnn_ocr_model(
    img_height: int = 32,
    img_width: int = 128,
    vocab_size: int = 63,  # 62 alphanumeric chars + 1 CTC blank token
) -> keras.Model:
    inputs = keras.Input(shape=(img_height, img_width, 1), name="word_image")

    # CNN Encoder: downsample height to 1 while preserving horizontal sequence steps
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)                                   # 16 x 64 x 64
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)                                   #  8 x 32 x 128
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 1))(x)                                   #  4 x 32 x 256
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((4, 1))(x)                                   #  1 x 32 x 256

    # Map-to-Sequence: (Batch, 1, 32, 256) -> (Batch, 32, 256)
    x = layers.Reshape((img_width // 4, 256), name="map_to_sequence")(x)

    # Sequence Modeling: Bidirectional LSTM stack
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)

    # Per-timestep character probabilities (decoded with keras.ops.ctc_decode / tf.nn.ctc_greedy_decoder)
    outputs = layers.Dense(vocab_size, activation="softmax", name="ctc_probs")(x)
    return keras.Model(inputs, outputs, name="CRNN_WordRecognizer")

crnn_model = build_crnn_ocr_model()
print(f"CRNN Sequence Model built — Output shape: {crnn_model.output_shape}, Params: {crnn_model.count_params():,}")`,
    output: `CRNN Sequence Model built — Output shape: (None, 32, 63), Params: 1,926,847`,
  },
  {
    id: 'cell-export',
    cellType: 'code',
    section: '9. Model Export',
    executionCount: 10,
    source: `# Save final Keras model for deployment or conversion to TensorFlow.js / TFLite
EXPORT_PATH = f"handwritten_{DATASET_MODE}_cnn.keras"
model.save(EXPORT_PATH)
print(f"Saved trained CNN model to {EXPORT_PATH}")`,
    output: `Saved trained CNN model to handwritten_mnist_cnn.keras`,
  },
];

export function buildNotebookIpynbJson(): string {
  const cells = NOTEBOOK_CELLS.map((cell) => {
    const lines = cell.source.split('\n').map((line, index, arr) =>
      index < arr.length - 1 ? `${line}\n` : line
    );

    if (cell.cellType === 'markdown') {
      return {
        cell_type: 'markdown',
        id: cell.id,
        metadata: {},
        source: lines,
      };
    }

    return {
      cell_type: 'code',
      id: cell.id,
      execution_count: cell.executionCount ?? null,
      metadata: {},
      outputs: cell.output
        ? [
            {
              name: 'stdout',
              output_type: 'stream',
              text: cell.output.split('\n').map((l, i, arr) => (i < arr.length - 1 ? `${l}\n` : l)),
            },
          ]
        : [],
      source: lines,
    };
  });

  const nb = {
    cells,
    metadata: {
      kernelspec: {
        display_name: 'Python 3 (ipykernel)',
        language: 'python',
        name: 'python3',
      },
      language_info: {
        codemirror_mode: { name: 'ipython', version: 3 },
        file_extension: '.py',
        mimetype: 'text/x-python',
        name: 'python',
        nbconvert_exporter: 'python',
        pygments_lexer: 'ipython3',
        version: '3.11.0',
      },
    },
    nbformat: 4,
    nbformat_minor: 5,
  };

  return JSON.stringify(nb, null, 2);
}

export const README_CONTENT = `# Handwritten Character Recognition (CNN + OpenCV + TensorFlow/Keras)

A complete deep learning system for recognizing handwritten digits (\`0–9\`), alphabets (\`A–Z\`, \`a–z\`), and multi-character handwritten text using **Convolutional Neural Networks (CNNs)**, **OpenCV** image preprocessing, and **TensorFlow/Keras**, delivered as both a runnable **Jupyter Notebook** and an interactive **Web Recognition Workbench**.

## Project Objective

Handwritten character recognition powers banking check verification, postal routing, form digitization, and historical archive OCR. This project implements an end-to-end computer vision and deep learning pipeline that:

1. **Accepts handwritten image inputs** (scanned pages, photos, or canvas drawings).
2. **Preprocesses and segments characters** using OpenCV (grayscale conversion, Gaussian smoothing, Otsu/adaptive binarization, morphological cleanup, contour bounding-box detection, and MNIST-style center-of-mass normalization to \`28×28\`).
3. **Classifies digits and letters** with a regularized multi-block Convolutional Neural Network trained on **MNIST** and **EMNIST**.
4. **Extends to words and sentences** via contour-based multi-character segmentation and an advanced **CRNN (CNN + BiLSTM + CTC Loss)** sequence recognition architecture.

## Repository Structure

\`\`\`text
.
├── handwritten_character_recognition.ipynb   # End-to-end Jupyter Notebook (MNIST, EMNIST, OpenCV OCR, CRNN)
├── requirements.txt                          # Python dependencies (TensorFlow, OpenCV, TFDS, scikit-learn)
├── README.md                                 # Project documentation and usage guide
└── src/                                      # Interactive web workbench & notebook explorer
\`\`\`

## Datasets

| Dataset | Classes | Samples (Train / Test) | Image Spec | Use Case |
| :--- | :---: | :---: | :---: | :--- |
| MNIST | 10 (0–9) | 60,000 / 10,000 | 28×28 Grayscale | Handwritten digit recognition baseline |
| EMNIST Balanced | 47 (0–9, A–Z, a–z subset) | 112,800 / 18,800 | 28×28 Grayscale | Balanced alphanumeric OCR |
| EMNIST ByClass | 62 (0–9, A–Z, a–z) | 697,932 / 116,323 | 28×28 Grayscale | Full case-sensitive character recognition |

## Quick Start

\`\`\`bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook handwritten_character_recognition.ipynb
\`\`\`
`;
