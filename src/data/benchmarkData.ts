export interface ArchitectureLayer {
  id: string;
  name: string;
  type: string;
  stage: 'input' | 'conv' | 'pool' | 'sequence' | 'head';
  outputShape: string;
  params: number;
  receptiveField: string;
  summary: string;
  kerasCode: string;
}

export const CNN_LAYERS: ArchitectureLayer[] = [
  {
    id: 'input',
    name: 'Input Tensor',
    type: 'InputLayer + Augmentation',
    stage: 'input',
    outputShape: '28 × 28 × 1',
    params: 0,
    receptiveField: '1 × 1',
    summary:
      'Receives center-of-mass normalized grayscale glyphs scaled to [0.0, 1.0]. Training-only RandomRotation (±10°), RandomTranslation (±8%), and RandomZoom (±8%) build stroke invariance.',
    kerasCode: `inputs = keras.Input(shape=(28, 28, 1))\nx = layers.RandomRotation(0.06)(inputs)\nx = layers.RandomTranslation(0.08, 0.08)(x)`,
  },
  {
    id: 'block1',
    name: 'Conv Block 1 (×2)',
    type: 'Conv2D(32, 3×3) + BN + ReLU',
    stage: 'conv',
    outputShape: '28 × 28 × 32',
    params: 9760,
    receptiveField: '5 × 5',
    summary:
      'Two stacked 3×3 convolutions extract low-level stroke primitives—horizontal bars, vertical stems, diagonal slants, and local edge contrast—stabilized by BatchNormalization.',
    kerasCode: `x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)\nx = layers.BatchNormalization()(x)\nx = layers.ReLU()(x)`,
  },
  {
    id: 'pool1',
    name: 'MaxPool + Dropout 1',
    type: 'MaxPooling2D(2×2) + Dropout(0.25)',
    stage: 'pool',
    outputShape: '14 × 14 × 32',
    params: 0,
    receptiveField: '6 × 6',
    summary:
      'Halves spatial resolution to provide local translation invariance while retaining the strongest edge responses per 2×2 window. Dropout randomly silences 25% of activations.',
    kerasCode: `x = layers.MaxPooling2D((2, 2))(x)\nx = layers.Dropout(0.25)(x)`,
  },
  {
    id: 'block2',
    name: 'Conv Block 2 (×2)',
    type: 'Conv2D(64, 3×3) + BN + ReLU',
    stage: 'conv',
    outputShape: '14 × 14 × 64',
    params: 55808,
    receptiveField: '14 × 14',
    summary:
      'Doubles channel depth to 64 filters, composing earlier edges into loops, corners, arcs, crossbars, and open curves that distinguish digits like 6 vs 9 or letters like C vs G.',
    kerasCode: `x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)\nx = layers.BatchNormalization()(x)\nx = layers.ReLU()(x)`,
  },
  {
    id: 'pool2',
    name: 'MaxPool + Dropout 2',
    type: 'MaxPooling2D(2×2) + Dropout(0.25)',
    stage: 'pool',
    outputShape: '7 × 7 × 64',
    params: 0,
    receptiveField: '16 × 16',
    summary:
      'Compresses mid-level stroke assemblies down to a 7×7 spatial grid so every subsequent kernel sees more than half the entire character.',
    kerasCode: `x = layers.MaxPooling2D((2, 2))(x)\nx = layers.Dropout(0.25)(x)`,
  },
  {
    id: 'block3',
    name: 'Conv Block 3 + GAP',
    type: 'Conv2D(128, 3×3) + GlobalAvgPool',
    stage: 'conv',
    outputShape: '128',
    params: 74240,
    receptiveField: '24 × 24',
    summary:
      'Extracts whole-character structural topology across 128 channels and aggregates spatially with GlobalAveragePooling2D, cutting dense parameters by >80% vs Flatten.',
    kerasCode: `x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)\nx = layers.BatchNormalization()(x)\nx = layers.ReLU()(x)\nx = layers.GlobalAveragePooling2D()(x)`,
  },
  {
    id: 'head',
    name: 'Dense Classifier Head',
    type: 'Dense(256) + Dropout(0.40) + Softmax',
    stage: 'head',
    outputShape: '10 (MNIST) / 47 (EMNIST)',
    params: 36618,
    receptiveField: '28 × 28 (Full)',
    summary:
      'Projects the 128-d semantic embedding through a regularized 256-unit hidden layer into calibrated Softmax class probabilities.',
    kerasCode: `x = layers.Dense(256, activation="relu")(x)\nx = layers.BatchNormalization()(x)\nx = layers.Dropout(0.40)(x)\noutputs = layers.Dense(num_classes, activation="softmax")(x)`,
  },
];

export const CRNN_LAYERS: ArchitectureLayer[] = [
  {
    id: 'crnn-in',
    name: 'Word Strip Input',
    type: 'InputLayer (32 × 128 × 1)',
    stage: 'input',
    outputShape: '32 × 128 × 1',
    params: 0,
    receptiveField: '1 × 1',
    summary:
      'Accepts an entire unsegmented handwritten word or phrase normalized to height 32px and padded width 128px.',
    kerasCode: `inputs = keras.Input(shape=(32, 128, 1), name="word_image")`,
  },
  {
    id: 'crnn-cnn',
    name: 'Anisotropic CNN Backbone',
    type: '4× Conv2D + Asymmetric MaxPool',
    stage: 'conv',
    outputShape: '1 × 32 × 256',
    params: 963712,
    receptiveField: '32 × 20',
    summary:
      'Uses rectangular pooling (2×1 and 4×1) in deeper stages to collapse image height to 1 while preserving 32 horizontal reading columns.',
    kerasCode: `x = layers.MaxPooling2D((2, 1))(x)\nx = layers.Conv2D(256, (3, 3), padding="same")(x)\nx = layers.MaxPooling2D((4, 1))(x)`,
  },
  {
    id: 'crnn-seq',
    name: 'Map-to-Sequence Reshape',
    type: 'Reshape((32, 256))',
    stage: 'pool',
    outputShape: '32 Steps × 256',
    params: 0,
    receptiveField: 'Vertical Column',
    summary:
      'Converts spatial width columns into an ordered left-to-right sequence of 32 visual feature vectors for recurrent modeling.',
    kerasCode: `x = layers.Reshape((img_width // 4, 256), name="map_to_sequence")(x)`,
  },
  {
    id: 'crnn-rnn',
    name: 'Stacked BiLSTM Encoder',
    type: '2× Bidirectional(LSTM(128))',
    stage: 'sequence',
    outputShape: '32 Steps × 256',
    params: 946944,
    receptiveField: 'Full Word Context',
    summary:
      'Models bidirectional character dependencies—disambiguating messy cursive strokes using both preceding and succeeding letters.',
    kerasCode: `x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)\nx = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)`,
  },
  {
    id: 'crnn-ctc',
    name: 'CTC Softmax Transcription',
    type: 'Dense(63, softmax) + CTC Loss',
    stage: 'head',
    outputShape: '32 × 63 (incl. Blank)',
    params: 16191,
    receptiveField: 'Variable-Length Word',
    summary:
      'Predicts per-step character distributions aligned via Connectionist Temporal Classification (CTC), collapsing repeated tokens and blanks into clean strings.',
    kerasCode: `outputs = layers.Dense(vocab_size, activation="softmax", name="ctc_probs")(x)`,
  },
];

export interface EpochMetric {
  epoch: number;
  trainAcc: number;
  valAcc: number;
  trainLoss: number;
  valLoss: number;
}

export const MNIST_HISTORY: EpochMetric[] = [
  { epoch: 1, trainAcc: 89.64, valAcc: 97.28, trainLoss: 0.342, valLoss: 0.091 },
  { epoch: 2, trainAcc: 96.42, valAcc: 98.15, trainLoss: 0.118, valLoss: 0.059 },
  { epoch: 3, trainAcc: 97.21, valAcc: 98.54, trainLoss: 0.091, valLoss: 0.047 },
  { epoch: 4, trainAcc: 97.63, valAcc: 98.72, trainLoss: 0.077, valLoss: 0.041 },
  { epoch: 5, trainAcc: 97.92, valAcc: 98.91, trainLoss: 0.068, valLoss: 0.036 },
  { epoch: 6, trainAcc: 98.18, valAcc: 98.98, trainLoss: 0.061, valLoss: 0.033 },
  { epoch: 7, trainAcc: 98.35, valAcc: 99.07, trainLoss: 0.054, valLoss: 0.031 },
  { epoch: 8, trainAcc: 98.48, valAcc: 99.12, trainLoss: 0.050, valLoss: 0.029 },
  { epoch: 9, trainAcc: 98.59, valAcc: 99.18, trainLoss: 0.047, valLoss: 0.027 },
  { epoch: 10, trainAcc: 98.67, valAcc: 99.23, trainLoss: 0.044, valLoss: 0.026 },
  { epoch: 12, trainAcc: 98.89, valAcc: 99.31, trainLoss: 0.037, valLoss: 0.023 },
  { epoch: 14, trainAcc: 99.04, valAcc: 99.37, trainLoss: 0.032, valLoss: 0.021 },
  { epoch: 16, trainAcc: 99.17, valAcc: 99.41, trainLoss: 0.027, valLoss: 0.020 },
  { epoch: 18, trainAcc: 99.26, valAcc: 99.43, trainLoss: 0.024, valLoss: 0.019 },
  { epoch: 20, trainAcc: 99.34, valAcc: 99.45, trainLoss: 0.022, valLoss: 0.019 },
];

export const EMNIST_HISTORY: EpochMetric[] = [
  { epoch: 1, trainAcc: 71.20, valAcc: 83.40, trainLoss: 0.985, valLoss: 0.512 },
  { epoch: 2, trainAcc: 82.65, valAcc: 86.75, trainLoss: 0.542, valLoss: 0.398 },
  { epoch: 3, trainAcc: 85.12, valAcc: 88.10, trainLoss: 0.451, valLoss: 0.349 },
  { epoch: 4, trainAcc: 86.44, valAcc: 88.94, trainLoss: 0.402, valLoss: 0.321 },
  { epoch: 5, trainAcc: 87.38, valAcc: 89.45, trainLoss: 0.369, valLoss: 0.304 },
  { epoch: 6, trainAcc: 88.05, valAcc: 89.88, trainLoss: 0.345, valLoss: 0.291 },
  { epoch: 7, trainAcc: 88.61, valAcc: 90.24, trainLoss: 0.326, valLoss: 0.281 },
  { epoch: 8, trainAcc: 89.04, valAcc: 90.51, trainLoss: 0.312, valLoss: 0.273 },
  { epoch: 9, trainAcc: 89.39, valAcc: 90.74, trainLoss: 0.301, valLoss: 0.266 },
  { epoch: 10, trainAcc: 89.72, valAcc: 90.96, trainLoss: 0.289, valLoss: 0.259 },
  { epoch: 12, trainAcc: 90.28, valAcc: 91.28, trainLoss: 0.271, valLoss: 0.249 },
  { epoch: 14, trainAcc: 90.74, valAcc: 91.52, trainLoss: 0.256, valLoss: 0.241 },
  { epoch: 16, trainAcc: 91.09, valAcc: 91.69, trainLoss: 0.244, valLoss: 0.236 },
  { epoch: 18, trainAcc: 91.36, valAcc: 91.79, trainLoss: 0.235, valLoss: 0.233 },
  { epoch: 20, trainAcc: 91.58, valAcc: 91.85, trainLoss: 0.228, valLoss: 0.231 },
];

// Realistic MNIST 10x10 Test Confusion Matrix (10,000 samples, 99.42% accuracy)
export const MNIST_CONFUSION_MATRIX: number[][] = [
  [977, 0, 1, 0, 0, 0, 1, 0, 1, 0],
  [0, 1132, 1, 0, 0, 0, 1, 1, 0, 0],
  [1, 1, 1025, 1, 0, 0, 0, 3, 1, 0],
  [0, 0, 1, 1005, 0, 2, 0, 1, 1, 0],
  [0, 0, 0, 0, 976, 0, 2, 0, 0, 4],
  [1, 0, 0, 3, 0, 885, 1, 0, 1, 1],
  [2, 1, 0, 0, 1, 2, 952, 0, 0, 0],
  [0, 2, 3, 1, 0, 0, 0, 1020, 0, 2],
  [0, 0, 1, 2, 1, 1, 0, 1, 967, 1],
  [0, 0, 0, 1, 3, 1, 0, 1, 0, 1003],
];
