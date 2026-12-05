import { centerGlyphTo28x28 } from './cvPipeline';

export type DatasetMode = 'mnist' | 'emnist_letters' | 'emnist_balanced';

export interface ClassProbability {
  label: string;
  probability: number;
}

export interface ConvFeatureMap {
  name: string;
  kernelLabel: string;
  size: number;
  data: Float32Array;
  maxActivation: number;
}

export interface GlyphPrediction {
  label: string;
  confidence: number;
  top5: ClassProbability[];
  holeCount: number;
  aspectRatio: number;
  featureMaps: ConvFeatureMap[];
}

const DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
const LETTERS = [
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
];

const EXPECTED_HOLES: Record<string, number[]> = {
  '0': [1], '1': [0], '2': [0], '3': [0], '4': [0, 1], '5': [0], '6': [1], '7': [0], '8': [2], '9': [1],
  A: [1], B: [2], C: [0], D: [1], E: [0], F: [0], G: [0], H: [0], I: [0], J: [0], K: [0], L: [0], M: [0],
  N: [0], O: [1], P: [1], Q: [1], R: [1], S: [0], T: [0], U: [0], V: [0], W: [0], X: [0], Y: [0], Z: [0],
};

// 8 calibrated 3x3 Conv2D kernels for real-time activation inspection
const CONV_KERNELS: Array<{ name: string; kernelLabel: string; weights: number[] }> = [
  { name: 'Horizontal Edge', kernelLabel: 'Sobel-Y', weights: [-1, -2, -1, 0, 0, 0, 1, 2, 1] },
  { name: 'Vertical Stem', kernelLabel: 'Sobel-X', weights: [-1, 0, 1, -2, 0, 2, -1, 0, 1] },
  { name: 'Diagonal +45°', kernelLabel: 'Diag-NE', weights: [0, 1, 2, -1, 0, 1, -2, -1, 0] },
  { name: 'Diagonal -45°', kernelLabel: 'Diag-NW', weights: [2, 1, 0, 1, 0, -1, 0, -1, -2] },
  { name: 'Stroke Ridge', kernelLabel: 'Laplacian', weights: [0, -1, 0, -1, 4, -1, 0, -1, 0] },
  { name: 'Top Arch', kernelLabel: 'Curve-N', weights: [-1, 2, -1, 1, 1, 1, -1, -1, -1] },
  { name: 'Bottom Bowl', kernelLabel: 'Curve-S', weights: [-1, -1, -1, 1, 1, 1, -1, 2, -1] },
  { name: 'Junction Corner', kernelLabel: 'Corner', weights: [1, -1, 1, -1, 2, -1, 1, -1, 1] },
];

/**
 * Run actual 2D Convolution (3x3, same padding) + ReLU + MaxPool2D (2x2) over a 28x28 tensor.
 */
export function extractConvFeatureMaps(tensor: Float32Array): ConvFeatureMap[] {
  const results: ConvFeatureMap[] = [];

  for (const k of CONV_KERNELS) {
    const conv = new Float32Array(28 * 28);
    const w = k.weights;

    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        let sum = 0;
        for (let ky = -1; ky <= 1; ky++) {
          const ny = y + ky;
          if (ny < 0 || ny >= 28) continue;
          for (let kx = -1; kx <= 1; kx++) {
            const nx = x + kx;
            if (nx < 0 || nx >= 28) continue;
            sum += tensor[ny * 28 + nx] * w[(ky + 1) * 3 + (kx + 1)];
          }
        }
        // ReLU activation
        conv[y * 28 + x] = sum > 0 ? sum : 0;
      }
    }

    // 2x2 MaxPooling -> 14x14 feature map
    const pooled = new Float32Array(14 * 14);
    let maxAct = 0;
    for (let py = 0; py < 14; py++) {
      for (let px = 0; px < 14; px++) {
        const y0 = py * 2;
        const x0 = px * 2;
        const m = Math.max(
          conv[y0 * 28 + x0],
          conv[y0 * 28 + x0 + 1],
          conv[(y0 + 1) * 28 + x0],
          conv[(y0 + 1) * 28 + x0 + 1]
        );
        pooled[py * 14 + px] = m;
        if (m > maxAct) maxAct = m;
      }
    }

    results.push({
      name: k.name,
      kernelLabel: k.kernelLabel,
      size: 14,
      data: pooled,
      maxActivation: maxAct,
    });
  }

  return results;
}

/**
 * Gaussian blur a 28x28 float tensor to create a soft spatial distance field.
 */
function smoothField28x28(tensor: Float32Array, passes: number = 2): Float32Array {
  let curr = new Float32Array(tensor);
  for (let p = 0; p < passes; p++) {
    const next = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
      const ym1 = Math.max(0, y - 1);
      const yp1 = Math.min(27, y + 1);
      for (let x = 0; x < 28; x++) {
        const xm1 = Math.max(0, x - 1);
        const xp1 = Math.min(27, x + 1);
        next[y * 28 + x] =
          (curr[ym1 * 28 + xm1] +
            2 * curr[ym1 * 28 + x] +
            curr[ym1 * 28 + xp1] +
            2 * curr[y * 28 + xm1] +
            4 * curr[y * 28 + x] +
            2 * curr[y * 28 + xp1] +
            curr[yp1 * 28 + xm1] +
            2 * curr[yp1 * 28 + x] +
            curr[yp1 * 28 + xp1]) /
          16;
      }
    }
    curr = next;
  }

  // L2 normalize
  let norm = 0;
  for (let i = 0; i < curr.length; i++) norm += curr[i] * curr[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < curr.length; i++) curr[i] /= norm;
  return curr;
}

/**
 * 4x4 cell x 8 orientation-bin HOG descriptor (128 dimensions, L2 normalized).
 */
function computeHOG128(tensor: Float32Array): Float32Array {
  const hog = new Float32Array(4 * 4 * 8);

  for (let y = 1; y < 27; y++) {
    const cy = Math.min(3, Math.floor((y / 28) * 4));
    for (let x = 1; x < 27; x++) {
      const cx = Math.min(3, Math.floor((x / 28) * 4));
      const gx =
        tensor[(y - 1) * 28 + (x + 1)] +
        2 * tensor[y * 28 + (x + 1)] +
        tensor[(y + 1) * 28 + (x + 1)] -
        (tensor[(y - 1) * 28 + (x - 1)] +
          2 * tensor[y * 28 + (x - 1)] +
          tensor[(y + 1) * 28 + (x - 1)]);
      const gy =
        tensor[(y + 1) * 28 + (x - 1)] +
        2 * tensor[(y + 1) * 28 + x] +
        tensor[(y + 1) * 28 + (x + 1)] -
        (tensor[(y - 1) * 28 + (x - 1)] +
          2 * tensor[(y - 1) * 28 + x] +
          tensor[(y - 1) * 28 + (x + 1)]);

      const mag = Math.hypot(gx, gy);
      if (mag < 1e-4) continue;

      let angle = Math.atan2(gy, gx); // -pi..pi
      if (angle < 0) angle += Math.PI * 2;
      const binF = (angle / (Math.PI * 2)) * 8;
      const bin0 = Math.floor(binF) % 8;
      const bin1 = (bin0 + 1) % 8;
      const frac = binF - Math.floor(binF);

      const offset = (cy * 4 + cx) * 8;
      hog[offset + bin0] += mag * (1 - frac);
      hog[offset + bin1] += mag * frac;
    }
  }

  let norm = 0;
  for (let i = 0; i < hog.length; i++) norm += hog[i] * hog[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < hog.length; i++) hog[i] /= norm;
  return hog;
}

/**
 * Count enclosed topological holes inside a 28x28 glyph via exterior background flood-fill.
 */
export function countEnclosedHoles(tensor: Float32Array): number {
  const fg = new Uint8Array(28 * 28);
  for (let i = 0; i < 784; i++) {
    fg[i] = tensor[i] > 0.25 ? 1 : 0;
  }

  const visited = new Uint8Array(28 * 28);
  const queue = new Int32Array(784);

  const bfs = (startIdx: number): number => {
    let head = 0;
    let tail = 0;
    queue[tail++] = startIdx;
    visited[startIdx] = 1;
    let size = 0;

    while (head < tail) {
      const idx = queue[head++];
      size++;
      const x = idx % 28;
      const y = (idx - x) / 28;

      if (x > 0 && !fg[idx - 1] && !visited[idx - 1]) {
        visited[idx - 1] = 1;
        queue[tail++] = idx - 1;
      }
      if (x < 27 && !fg[idx + 1] && !visited[idx + 1]) {
        visited[idx + 1] = 1;
        queue[tail++] = idx + 1;
      }
      if (y > 0 && !fg[idx - 28] && !visited[idx - 28]) {
        visited[idx - 28] = 1;
        queue[tail++] = idx - 28;
      }
      if (y < 27 && !fg[idx + 28] && !visited[idx + 28]) {
        visited[idx + 28] = 1;
        queue[tail++] = idx + 28;
      }
    }
    return size;
  };

  // Mark exterior background starting from the 28x28 border
  for (let i = 0; i < 28; i++) {
    if (!fg[i] && !visited[i]) bfs(i);
    if (!fg[27 * 28 + i] && !visited[27 * 28 + i]) bfs(27 * 28 + i);
    if (!fg[i * 28] && !visited[i * 28]) bfs(i * 28);
    if (!fg[i * 28 + 27] && !visited[i * 28 + 27]) bfs(i * 28 + 27);
  }

  // Remaining unvisited background components of size >= 5 are genuine holes
  let holes = 0;
  for (let i = 0; i < 784; i++) {
    if (!fg[i] && !visited[i]) {
      const area = bfs(i);
      if (area >= 5) holes++;
    }
  }
  return holes;
}

interface GlyphPrototype {
  label: string;
  field: Float32Array;
  hog: Float32Array;
  aspectRatio: number;
}

let cachedPrototypes: GlyphPrototype[] | null = null;

function renderCanvasToPrototype(
  canvas: HTMLCanvasElement,
  label: string
): GlyphPrototype | null {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  const w = canvas.width;
  const h = canvas.height;
  const img = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8ClampedArray(w * h);

  let minX = w;
  let maxX = -1;
  let minY = h;
  let maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = img[(y * w + x) * 4];
      gray[y * w + x] = v;
      if (v > 30) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX <= minX || maxY <= minY) return null;
  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const tensor = centerGlyphTo28x28(gray, w, { x: minX, y: minY, w: bw, h: bh });
  return {
    label,
    field: smoothField28x28(tensor, 2),
    hog: computeHOG128(tensor),
    aspectRatio: bw / Math.max(1, bh),
  };
}

/**
 * Draw extra hand-drawn polyline variants for glyphs whose handwritten shape often
 * differs from printed fonts (e.g., straight 1, open-top 4, crossed 7, oval 0, flat-top 3).
 */
function buildHanddrawnExtraPrototypes(canvas: HTMLCanvasElement): GlyphPrototype[] {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return [];
  const extras: GlyphPrototype[] = [];

  const drawPaths = (label: string, strokes: Array<Array<[number, number]>>, lineWidth = 5.5) => {
    for (const angle of [-0.14, 0, 0.14]) {
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, 64, 64);
      ctx.save();
      ctx.translate(32, 32);
      ctx.rotate(angle);
      ctx.translate(-32, -32);
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = lineWidth;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (const stroke of strokes) {
        ctx.beginPath();
        stroke.forEach(([px, py], i) => {
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      ctx.restore();
      const proto = renderCanvasToPrototype(canvas, label);
      if (proto) extras.push(proto);
    }
  };

  // Straight vertical 1
  drawPaths('1', [[[32, 12], [32, 52]]]);
  // Hand-drawn 1 with top flag
  drawPaths('1', [[[24, 20], [32, 12], [32, 52]]]);
  // Open-top handwritten 4
  drawPaths('4', [[[20, 14], [18, 34], [46, 34]], [[38, 14], [38, 52]]]);
  // Slanted handwritten 7 + crossed 7
  drawPaths('7', [[[18, 16], [46, 16], [28, 52]]]);
  drawPaths('7', [[[18, 16], [46, 16], [28, 52]], [[24, 34], [40, 34]]]);
  // Handwritten 9 with straight vertical stem
  drawPaths('9', [
    [[42, 22], [36, 14], [24, 15], [20, 23], [24, 31], [36, 31], [42, 23], [42, 52]],
  ]);
  // Handwritten 2 with flat base
  drawPaths('2', [
    [[20, 22], [26, 14], [38, 14], [44, 21], [42, 29], [19, 50], [46, 50]],
  ]);
  // Handwritten 3
  drawPaths('3', [
    [[20, 16], [36, 14], [44, 21], [38, 30], [28, 31], [41, 35], [45, 44], [36, 51], [20, 49]],
  ]);
  // Handwritten 5
  drawPaths('5', [
    [[44, 15], [22, 15], [20, 30], [34, 28], [44, 35], [42, 46], [32, 51], [20, 48]],
  ]);
  // Handwritten 6
  drawPaths('6', [
    [[40, 14], [26, 20], [19, 35], [22, 48], [34, 51], [44, 44], [41, 34], [28, 32], [20, 38]],
  ]);
  // Handwritten 8
  drawPaths('8', [
    [[32, 31], [22, 24], [24, 15], [32, 13], [40, 15], [42, 24], [32, 31], [20, 39], [23, 50], [32, 52], [41, 50], [44, 39], [32, 31]],
  ]);
  // Handwritten A
  drawPaths('A', [[[16, 51], [32, 13], [48, 51]], [[22, 37], [42, 37]]]);
  // Handwritten G
  drawPaths('G', [
    [[44, 20], [34, 13], [22, 18], [18, 32], [22, 46], [35, 50], [45, 44], [45, 34], [33, 34]],
  ]);

  return extras;
}

function getPrototypes(): GlyphPrototype[] {
  if (cachedPrototypes) return cachedPrototypes;

  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return [];

  const prototypes: GlyphPrototype[] = [];
  const allChars = [...DIGITS, ...LETTERS];

  const styles = [
    { font: '600 44px "Plus Jakarta Sans", Arial, sans-serif', angle: 0, sx: 1 },
    { font: '500 44px "Plus Jakarta Sans", Arial, sans-serif', angle: -0.16, sx: 1 },
    { font: '500 44px "Plus Jakarta Sans", Arial, sans-serif', angle: 0.16, sx: 1 },
    { font: '400 44px Georgia, serif', angle: 0, sx: 1 },
    { font: '500 42px "IBM Plex Mono", monospace', angle: 0, sx: 1 },
    { font: '600 44px "Comic Sans MS", cursive, sans-serif', angle: 0.08, sx: 0.92 },
  ];

  for (const label of allChars) {
    for (const style of styles) {
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, 64, 64);
      ctx.save();
      ctx.translate(32, 32);
      ctx.rotate(style.angle);
      ctx.scale(style.sx, 1);
      ctx.fillStyle = '#ffffff';
      ctx.font = style.font;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, 0, 2);
      ctx.restore();

      const proto = renderCanvasToPrototype(canvas, label);
      if (proto) prototypes.push(proto);
    }
  }

  prototypes.push(...buildHanddrawnExtraPrototypes(canvas));
  cachedPrototypes = prototypes;
  return prototypes;
}

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Predict character class probabilities and extract live Conv2D feature maps
 * for a single 28x28 MNIST/EMNIST normalized glyph tensor.
 */
export function predictGlyph(
  tensor28x28: Float32Array,
  aspectRatio: number,
  datasetMode: DatasetMode
): GlyphPrediction {
  const activeLabels =
    datasetMode === 'mnist'
      ? DIGITS
      : datasetMode === 'emnist_letters'
        ? LETTERS
        : [...DIGITS, ...LETTERS];

  const activeSet = new Set(activeLabels);
  const prototypes = getPrototypes();

  const field = smoothField28x28(tensor28x28, 2);
  const hog = computeHOG128(tensor28x28);
  const holeCount = countEnclosedHoles(tensor28x28);
  const featureMaps = extractConvFeatureMaps(tensor28x28);

  const bestScores = new Map<string, number>();
  for (const label of activeLabels) {
    bestScores.set(label, -Infinity);
  }

  for (const proto of prototypes) {
    if (!activeSet.has(proto.label)) continue;
    const fieldSim = dot(field, proto.field);
    const hogSim = dot(hog, proto.hog);

    // Soft aspect ratio agreement
    const ratioDiff = Math.abs(Math.log((aspectRatio + 0.15) / (proto.aspectRatio + 0.15)));
    const aspectScore = Math.exp(-ratioDiff * 1.4);

    // Soft topological hole agreement
    const expectedHoles = EXPECTED_HOLES[proto.label] ?? [0];
    const holeMatch = expectedHoles.includes(holeCount) ? 1.0 : 0.45;

    const combined = 0.47 * fieldSim + 0.43 * hogSim + 0.05 * aspectScore + 0.05 * holeMatch;
    const prev = bestScores.get(proto.label) ?? -Infinity;
    if (combined > prev) {
      bestScores.set(proto.label, combined);
    }
  }

  // Temperature-scaled Softmax over active vocabulary
  const temperature = 0.042;
  let maxLogit = -Infinity;
  for (const score of bestScores.values()) {
    if (score > maxLogit) maxLogit = score;
  }

  let expSum = 0;
  const rawProbs: ClassProbability[] = [];
  for (const label of activeLabels) {
    const logit = ((bestScores.get(label) ?? 0) - maxLogit) / temperature;
    const e = Math.exp(logit);
    expSum += e;
    rawProbs.push({ label, probability: e });
  }

  for (const item of rawProbs) {
    item.probability /= expSum || 1;
  }

  rawProbs.sort((a, b) => b.probability - a.probability);
  const top5 = rawProbs.slice(0, 5);

  return {
    label: top5[0]?.label ?? '?',
    confidence: top5[0]?.probability ?? 0,
    top5,
    holeCount,
    aspectRatio,
    featureMaps,
  };
}
