import { useEffect, useRef } from 'react';
import type { BoundingBox } from '../engine/cvPipeline';

interface ImageDataCanvasProps {
  imageData: ImageData | null;
  boxes?: BoundingBox[];
  selectedIndex?: number;
  className?: string;
}

/**
 * Renders an OpenCV stage ImageData buffer crisply with optional contour bounding boxes.
 */
export function ImageDataCanvas({
  imageData,
  boxes,
  selectedIndex,
  className = '',
}: ImageDataCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (!imageData) {
      canvas.width = 320;
      canvas.height = 120;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      return;
    }

    canvas.width = imageData.width;
    canvas.height = imageData.height;
    ctx.putImageData(imageData, 0, 0);

    if (boxes && boxes.length > 0) {
      boxes.forEach((b, idx) => {
        const isSelected = idx === selectedIndex;
        ctx.strokeStyle = isSelected ? '#38bdf8' : '#22d3ee';
        ctx.lineWidth = isSelected ? 3 : 1.75;
        ctx.strokeRect(b.x - 1, b.y - 1, b.w + 2, b.h + 2);
      });
    }
  }, [imageData, boxes, selectedIndex]);

  return (
    <canvas
      ref={canvasRef}
      className={`w-full h-24 object-contain bg-slate-950 rounded border border-slate-200 ${className}`}
    />
  );
}

interface TensorGridCanvasProps {
  tensor: Float32Array | null;
  size?: number;
  showCrosshair?: boolean;
  colormap?: 'grayscale' | 'cobalt';
  className?: string;
}

/**
 * Renders a 28x28 normalized tensor or 14x14 Conv2D feature map with crisp nearest-neighbor scaling.
 */
export function TensorGridCanvas({
  tensor,
  size = 28,
  showCrosshair = false,
  colormap = 'grayscale',
  className = '',
}: TensorGridCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const scale = size === 28 ? 4 : 6;
    const dim = size * scale;
    canvas.width = dim;
    canvas.height = dim;

    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, dim, dim);

    if (!tensor) return;

    let maxVal = 0;
    for (let i = 0; i < tensor.length; i++) {
      if (tensor[i] > maxVal) maxVal = tensor[i];
    }
    const norm = maxVal > 1e-4 ? 1 / maxVal : 1;

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const raw = tensor[y * size + x];
        const v = colormap === 'grayscale' ? Math.min(1, raw) : Math.min(1, raw * norm);
        if (colormap === 'grayscale') {
          const g = Math.round(v * 255);
          ctx.fillStyle = `rgb(${g}, ${g}, ${g})`;
        } else {
          // Calibrated Obsidian -> Deep Cobalt -> Laser Cyan activation ramp
          const r = Math.round(11 + v * v * 95);
          const g = Math.round(17 + Math.pow(v, 0.85) * 195);
          const b = Math.round(32 + Math.pow(v, 0.65) * 223);
          ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        }
        ctx.fillRect(x * scale, y * scale, scale, scale);
      }
    }

    if (showCrosshair) {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(dim / 2, 0);
      ctx.lineTo(dim / 2, dim);
      ctx.moveTo(0, dim / 2);
      ctx.lineTo(dim, dim / 2);
      ctx.stroke();
    }
  }, [tensor, size, showCrosshair, colormap]);

  return (
    <canvas
      ref={canvasRef}
      className={`rounded border border-slate-200 bg-slate-950 ${className}`}
      style={{ imageRendering: 'pixelated' }}
    />
  );
}
