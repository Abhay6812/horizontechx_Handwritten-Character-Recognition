export interface CVConfig {
  gaussianBlur: boolean;
  useOtsu: boolean;
  manualThreshold: number;
  dilateStrokes: boolean;
}

export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface SegmentedGlyph {
  id: number;
  bbox: BoundingBox;
  tensor28x28: Float32Array;
  hasSpaceBefore: boolean;
  aspectRatio: number;
  inkCoverage: number;
}

export interface CVPipelineResult {
  width: number;
  height: number;
  invertedPolarity: boolean;
  thresholdUsed: number;
  grayBlurredData: ImageData;
  binaryData: ImageData;
  segments: SegmentedGlyph[];
}

/**
 * Compute Otsu's optimal global threshold by maximizing between-class variance.
 */
export function computeOtsuThreshold(gray: Uint8ClampedArray): number {
  const hist = new Int32Array(256);
  const total = gray.length;
  for (let i = 0; i < total; i++) {
    hist[gray[i]]++;
  }

  let sumAll = 0;
  for (let t = 0; t < 256; t++) {
    sumAll += t * hist[t];
  }

  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let bestThreshold = 128;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;

    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const betweenVar = wB * wF * (mB - mF) * (mB - mF);

    if (betweenVar > maxVar) {
      maxVar = betweenVar;
      bestThreshold = t;
    }
  }

  // Ensure a sane lower bound for sparse drawings on pure black backgrounds
  return Math.max(24, Math.min(230, bestThreshold));
}

/**
 * 3x3 Gaussian blur kernel [1,2,1; 2,4,2; 1,2,1] / 16
 */
function applyGaussianBlur3x3(src: Uint8ClampedArray, w: number, h: number): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(src.length);
  for (let y = 0; y < h; y++) {
    const ym1 = y > 0 ? y - 1 : 0;
    const yp1 = y < h - 1 ? y + 1 : h - 1;
    const row = y * w;
    const rowPrev = ym1 * w;
    const rowNext = yp1 * w;
    for (let x = 0; x < w; x++) {
      const xm1 = x > 0 ? x - 1 : 0;
      const xp1 = x < w - 1 ? x + 1 : w - 1;
      const sum =
        src[rowPrev + xm1] +
        2 * src[rowPrev + x] +
        src[rowPrev + xp1] +
        2 * src[row + xm1] +
        4 * src[row + x] +
        2 * src[row + xp1] +
        src[rowNext + xm1] +
        2 * src[rowNext + x] +
        src[rowNext + xp1];
      dst[row + x] = sum >> 4;
    }
  }
  return dst;
}

/**
 * 3x3 binary morphological dilation to reconnect faint handwritten strokes.
 */
function applyBinaryDilation3x3(src: Uint8Array, w: number, h: number): Uint8Array {
  const dst = new Uint8Array(src.length);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      if (
        src[row + x] ||
        src[row - w + x] ||
        src[row + w + x] ||
        src[row + x - 1] ||
        src[row + x + 1] ||
        src[row - w + x - 1] ||
        src[row - w + x + 1] ||
        src[row + w + x - 1] ||
        src[row + w + x + 1]
      ) {
        dst[row + x] = 1;
      }
    }
  }
  return dst;
}

/**
 * Resize a cropped grayscale glyph into an MNIST/EMNIST-standard 28x28 float32 tensor:
 * aspect-preserving fit inside 20x20, then shifted to center-of-mass (14, 14).
 */
export function centerGlyphTo28x28(
  src: Uint8ClampedArray,
  imgW: number,
  bbox: BoundingBox
): Float32Array {
  const { x, y, w, h } = bbox;
  const maxDim = Math.max(w, h, 1);
  const scale = 20 / maxDim;
  const newW = Math.max(1, Math.round(w * scale));
  const newH = Math.max(1, Math.round(h * scale));

  const temp = new Float32Array(28 * 28);
  const xOff = Math.floor((28 - newW) / 2);
  const yOff = Math.floor((28 - newH) / 2);

  // Bilinear downsampling / upsampling
  for (let ty = 0; ty < newH; ty++) {
    const sy = ((ty + 0.5) / newH) * h - 0.5;
    const sy0 = Math.max(0, Math.min(h - 1, Math.floor(sy)));
    const sy1 = Math.max(0, Math.min(h - 1, sy0 + 1));
    const fy = Math.max(0, sy - sy0);

    for (let tx = 0; tx < newW; tx++) {
      const sx = ((tx + 0.5) / newW) * w - 0.5;
      const sx0 = Math.max(0, Math.min(w - 1, Math.floor(sx)));
      const sx1 = Math.max(0, Math.min(w - 1, sx0 + 1));
      const fx = Math.max(0, sx - sx0);

      const v00 = src[(y + sy0) * imgW + (x + sx0)];
      const v10 = src[(y + sy0) * imgW + (x + sx1)];
      const v01 = src[(y + sy1) * imgW + (x + sx0)];
      const v11 = src[(y + sy1) * imgW + (x + sx1)];

      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      const val = (top + (bot - top) * fy) / 255;

      temp[(yOff + ty) * 28 + (xOff + tx)] = val;
    }
  }

  // Compute intensity center of mass
  let mass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let py = 0; py < 28; py++) {
    for (let px = 0; px < 28; px++) {
      const v = temp[py * 28 + px];
      mass += v;
      sumX += px * v;
      sumY += py * v;
    }
  }

  if (mass < 1e-4) return temp;

  const shiftX = Math.round(13.5 - sumX / mass);
  const shiftY = Math.round(13.5 - sumY / mass);

  const centered = new Float32Array(28 * 28);
  let maxVal = 0;
  for (let py = 0; py < 28; py++) {
    const ny = py + shiftY;
    if (ny < 0 || ny >= 28) continue;
    for (let px = 0; px < 28; px++) {
      const nx = px + shiftX;
      if (nx < 0 || nx >= 28) continue;
      const v = temp[py * 28 + px];
      centered[ny * 28 + nx] = v;
      if (v > maxVal) maxVal = v;
    }
  }

  // Normalize peak intensity to 1.0 for contrast invariance
  if (maxVal > 0.05) {
    const inv = 1 / maxVal;
    for (let i = 0; i < centered.length; i++) {
      centered[i] = Math.min(1, centered[i] * inv);
    }
  }

  return centered;
}

/**
 * Connected-component segmentation with horizontal overlap merging (for dotted i/j or split strokes)
 * and line-aware left-to-right reading order.
 */
function extractCharacterBoxes(binary: Uint8Array, w: number, h: number): BoundingBox[] {
  const visited = new Uint8Array(binary.length);
  const rawBoxes: BoundingBox[] = [];
  const queue = new Int32Array(w * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const start = y * w + x;
      if (!binary[start] || visited[start]) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let count = 0;

      while (head < tail) {
        const idx = queue[head++];
        const cx = idx % w;
        const cy = (idx - cx) / w;
        count++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= h) continue;
          const nRow = ny * w;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= w) continue;
            const nIdx = nRow + nx;
            if (binary[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      // Reject tiny noise specks
      if (count >= 18 && (bw >= 6 || bh >= 10)) {
        rawBoxes.push({ x: minX, y: minY, w: bw, h: bh });
      }
    }
  }

  if (rawBoxes.length === 0) return [];

  // Merge vertically stacked strokes that strongly overlap horizontally (e.g. dotted i, j, split 5/T/%)
  rawBoxes.sort((a, b) => a.x - b.x);
  const merged: BoundingBox[] = [];
  for (const box of rawBoxes) {
    let didMerge = false;
    for (let i = 0; i < merged.length; i++) {
      const m = merged[i];
      const overlapX = Math.min(m.x + m.w, box.x + box.w) - Math.max(m.x, box.x);
      const minW = Math.min(m.w, box.w);
      const verticalGap = Math.max(0, Math.max(m.y - (box.y + box.h), box.y - (m.y + m.h)));
      const maxH = Math.max(m.h, box.h);

      if (overlapX > 0.45 * minW && verticalGap < 0.65 * maxH) {
        const nx = Math.min(m.x, box.x);
        const ny = Math.min(m.y, box.y);
        const nx2 = Math.max(m.x + m.w, box.x + box.w);
        const ny2 = Math.max(m.y + m.h, box.y + box.h);
        merged[i] = { x: nx, y: ny, w: nx2 - nx, h: ny2 - ny };
        didMerge = true;
        break;
      }
    }
    if (!didMerge) {
      merged.push({ ...box });
    }
  }

  // Group into text lines by vertical center overlap, then sort left-to-right within each line
  const medianH = [...merged].sort((a, b) => a.h - b.h)[Math.floor(merged.length / 2)].h;
  const lines: BoundingBox[][] = [];

  for (const box of merged.sort((a, b) => a.y + a.h / 2 - (b.y + b.h / 2))) {
    const cy = box.y + box.h / 2;
    const targetLine = lines.find((line) => {
      const avgCy = line.reduce((acc, b) => acc + b.y + b.h / 2, 0) / line.length;
      return Math.abs(cy - avgCy) < medianH * 0.75;
    });
    if (targetLine) {
      targetLine.push(box);
    } else {
      lines.push([box]);
    }
  }

  const ordered: BoundingBox[] = [];
  for (const line of lines) {
    line.sort((a, b) => a.x - b.x);
    ordered.push(...line);
  }

  return ordered;
}

/**
 * Full OpenCV-equivalent computer vision pipeline for browser ImageData.
 */
export function runCVPipeline(imageData: ImageData, config: CVConfig): CVPipelineResult {
  const { width, height, data } = imageData;
  const pixelCount = width * height;
  const grayRaw = new Uint8ClampedArray(pixelCount);

  // 1. Grayscale Luminance
  for (let i = 0; i < pixelCount; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const a = data[i * 4 + 3] / 255;
    // Composite over white paper if transparent
    const cr = r * a + 255 * (1 - a);
    const cg = g * a + 255 * (1 - a);
    const cb = b * a + 255 * (1 - a);
    grayRaw[i] = Math.round(0.299 * cr + 0.587 * cg + 0.114 * cb);
  }

  // Detect polarity from image border average (light paper -> invert so strokes are bright white)
  let borderSum = 0;
  let borderCount = 0;
  for (let x = 0; x < width; x++) {
    borderSum += grayRaw[x] + grayRaw[(height - 1) * width + x];
    borderCount += 2;
  }
  for (let y = 0; y < height; y++) {
    borderSum += grayRaw[y * width] + grayRaw[y * width + (width - 1)];
    borderCount += 2;
  }
  const invertedPolarity = borderSum / Math.max(1, borderCount) > 127;

  const gray = new Uint8ClampedArray(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    gray[i] = invertedPolarity ? 255 - grayRaw[i] : grayRaw[i];
  }

  // 2. Optional Gaussian Blur
  const blurred = config.gaussianBlur ? applyGaussianBlur3x3(gray, width, height) : gray;

  // 3. Thresholding (Otsu or manual)
  let maxIntensity = 0;
  for (let i = 0; i < pixelCount; i++) {
    if (blurred[i] > maxIntensity) maxIntensity = blurred[i];
  }

  const thresholdUsed = config.useOtsu ? computeOtsuThreshold(blurred) : config.manualThreshold;
  let binary: Uint8Array = new Uint8Array(pixelCount);
  if (maxIntensity > 18) {
    for (let i = 0; i < pixelCount; i++) {
      binary[i] = blurred[i] >= thresholdUsed ? 1 : 0;
    }
    if (config.dilateStrokes) {
      binary = applyBinaryDilation3x3(binary, width, height);
    }
  }

  // Build masked foreground grayscale (suppresses background paper noise while retaining smooth anti-aliased strokes)
  const maskedGray = new Uint8ClampedArray(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    maskedGray[i] = binary[i] ? Math.max(blurred[i], 180) : 0;
  }

  // 4. Connected-component segmentation
  const boxes = extractCharacterBoxes(binary, width, height);

  // Median character width for space detection
  const sortedWidths = boxes.map((b) => b.w).sort((a, b) => a - b);
  const medianW = sortedWidths.length > 0 ? sortedWidths[Math.floor(sortedWidths.length / 2)] : 24;

  const segments: SegmentedGlyph[] = boxes.map((bbox, idx) => {
    let hasSpaceBefore = false;
    if (idx > 0) {
      const prev = boxes[idx - 1];
      const sameLine = Math.abs(bbox.y + bbox.h / 2 - (prev.y + prev.h / 2)) < Math.max(bbox.h, prev.h) * 0.85;
      const gap = bbox.x - (prev.x + prev.w);
      if (!sameLine || gap > Math.max(medianW * 0.65, 22)) {
        hasSpaceBefore = true;
      }
    }

    const tensor28x28 = centerGlyphTo28x28(maskedGray, width, bbox);
    let inkSum = 0;
    for (let i = 0; i < tensor28x28.length; i++) inkSum += tensor28x28[i];

    return {
      id: idx,
      bbox,
      tensor28x28,
      hasSpaceBefore,
      aspectRatio: bbox.w / Math.max(1, bbox.h),
      inkCoverage: inkSum / (28 * 28),
    };
  });

  // Pack displayable ImageData stages
  const grayBlurredData = new ImageData(width, height);
  const binaryData = new ImageData(width, height);
  for (let i = 0; i < pixelCount; i++) {
    const gVal = blurred[i];
    const bVal = binary[i] ? 255 : 0;
    const p = i * 4;
    grayBlurredData.data[p] = gVal;
    grayBlurredData.data[p + 1] = gVal;
    grayBlurredData.data[p + 2] = gVal;
    grayBlurredData.data[p + 3] = 255;

    binaryData.data[p] = bVal;
    binaryData.data[p + 1] = bVal;
    binaryData.data[p + 2] = bVal;
    binaryData.data[p + 3] = 255;
  }

  return {
    width,
    height,
    invertedPolarity,
    thresholdUsed,
    grayBlurredData,
    binaryData,
    segments,
  };
}
