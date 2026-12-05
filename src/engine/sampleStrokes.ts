import type { DatasetMode } from './cnnClassifier';

export interface SamplePreset {
  id: string;
  label: string;
  groundTruth: string;
  recommendedMode: DatasetMode;
  kind: 'single' | 'sequence';
  /** Each stroke is normalized coordinates [0..1, 0..1] in canvas space */
  strokes: Array<Array<[number, number]>>;
}

export const SAMPLE_PRESETS: SamplePreset[] = [
  {
    id: 'digit-7',
    label: 'Digit 7',
    groundTruth: '7',
    recommendedMode: 'mnist',
    kind: 'single',
    strokes: [
      [[0.36, 0.24], [0.64, 0.23], [0.46, 0.78]],
      [[0.42, 0.50], [0.60, 0.49]],
    ],
  },
  {
    id: 'digit-8',
    label: 'Digit 8',
    groundTruth: '8',
    recommendedMode: 'mnist',
    kind: 'single',
    strokes: [
      [
        [0.50, 0.48], [0.39, 0.39], [0.40, 0.26], [0.50, 0.21], [0.60, 0.26], [0.61, 0.39],
        [0.50, 0.48], [0.37, 0.59], [0.39, 0.74], [0.50, 0.79], [0.61, 0.74], [0.63, 0.59],
        [0.50, 0.48],
      ],
    ],
  },
  {
    id: 'letter-A',
    label: 'Letter A',
    groundTruth: 'A',
    recommendedMode: 'emnist_letters',
    kind: 'single',
    strokes: [
      [[0.35, 0.78], [0.50, 0.22], [0.65, 0.78]],
      [[0.40, 0.56], [0.60, 0.56]],
    ],
  },
  {
    id: 'seq-2026',
    label: 'Sequence 2026',
    groundTruth: '2026',
    recommendedMode: 'mnist',
    kind: 'sequence',
    strokes: [
      // 2
      [[0.12, 0.35], [0.16, 0.25], [0.24, 0.25], [0.27, 0.33], [0.25, 0.44], [0.12, 0.72], [0.28, 0.72]],
      // 0
      [[0.42, 0.25], [0.36, 0.33], [0.35, 0.50], [0.37, 0.68], [0.43, 0.73], [0.49, 0.67], [0.50, 0.48], [0.48, 0.31], [0.42, 0.25]],
      // 2
      [[0.57, 0.35], [0.61, 0.25], [0.69, 0.25], [0.72, 0.33], [0.70, 0.44], [0.57, 0.72], [0.73, 0.72]],
      // 6
      [[0.90, 0.25], [0.83, 0.32], [0.79, 0.50], [0.80, 0.68], [0.87, 0.73], [0.93, 0.66], [0.92, 0.53], [0.85, 0.49], [0.80, 0.54]],
    ],
  },
  {
    id: 'seq-OCR',
    label: 'Word OCR',
    groundTruth: 'OCR',
    recommendedMode: 'emnist_letters',
    kind: 'sequence',
    strokes: [
      // O
      [[0.22, 0.24], [0.14, 0.34], [0.13, 0.52], [0.16, 0.70], [0.24, 0.75], [0.31, 0.68], [0.32, 0.49], [0.29, 0.30], [0.22, 0.24]],
      // C
      [[0.58, 0.31], [0.50, 0.24], [0.42, 0.32], [0.40, 0.50], [0.43, 0.69], [0.51, 0.75], [0.59, 0.68]],
      // R
      [[0.68, 0.75], [0.68, 0.25], [0.81, 0.25], [0.86, 0.33], [0.84, 0.44], [0.78, 0.50], [0.68, 0.50]],
      [[0.75, 0.50], [0.87, 0.75]],
    ],
  },
  {
    id: 'seq-AI42',
    label: 'Mixed AI42',
    groundTruth: 'AI42',
    recommendedMode: 'emnist_balanced',
    kind: 'sequence',
    strokes: [
      // A
      [[0.10, 0.74], [0.18, 0.25], [0.26, 0.74]],
      [[0.13, 0.56], [0.23, 0.56]],
      // I
      [[0.34, 0.25], [0.44, 0.25]],
      [[0.39, 0.25], [0.39, 0.74]],
      [[0.34, 0.74], [0.44, 0.74]],
      // 4
      [[0.55, 0.26], [0.53, 0.53], [0.70, 0.53]],
      [[0.65, 0.26], [0.65, 0.74]],
      // 2
      [[0.76, 0.35], [0.80, 0.25], [0.88, 0.25], [0.91, 0.34], [0.89, 0.45], [0.76, 0.74], [0.92, 0.74]],
    ],
  },
];
