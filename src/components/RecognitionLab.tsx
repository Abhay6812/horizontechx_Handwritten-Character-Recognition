import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Eraser,
  Play,
  RotateCcw,
  Upload,
  PenTool,
  Image as ImageIcon,
  Layers,
} from 'lucide-react';
import {
  runCVPipeline,
  type CVConfig,
  type CVPipelineResult,
} from '../engine/cvPipeline';
import {
  predictGlyph,
  type DatasetMode,
  type GlyphPrediction,
} from '../engine/cnnClassifier';
import { SAMPLE_PRESETS, type SamplePreset } from '../engine/sampleStrokes';
import { ImageDataCanvas, TensorGridCanvas } from './TensorPreview';

interface StrokePoint {
  x: number;
  y: number;
}

interface StrokePath {
  points: StrokePoint[];
  width: number;
}

interface RecognitionRun {
  pipeline: CVPipelineResult;
  predictions: GlyphPrediction[];
  decodedText: string;
  inferenceMs: number;
}

const CANVAS_W = 640;
const CANVAS_H = 240;

const DATASET_OPTIONS: Array<{ id: DatasetMode; label: string; classes: string }> = [
  { id: 'mnist', label: 'MNIST Digits', classes: '0–9 (10 classes)' },
  { id: 'emnist_letters', label: 'EMNIST Letters', classes: 'A–Z (26 classes)' },
  { id: 'emnist_balanced', label: 'EMNIST Alphanumeric', classes: '0–9, A–Z (36 classes)' },
];

export function RecognitionLab() {
  const [datasetMode, setDatasetMode] = useState<DatasetMode>('mnist');
  const [inputMode, setInputMode] = useState<'draw' | 'upload'>('draw');
  const [brushSize, setBrushSize] = useState<number>(13);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [cvConfig, setCvConfig] = useState<CVConfig>({
    gaussianBlur: true,
    useOtsu: true,
    manualThreshold: 96,
    dilateStrokes: false,
  });

  const [strokes, setStrokes] = useState<StrokePath[]>([]);
  const [uploadedImage, setUploadedImage] = useState<HTMLImageElement | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string>('');
  const [uploadError, setUploadError] = useState<string>('');
  const [cursorCoords, setCursorCoords] = useState<{ x: number; y: number } | null>(null);

  const [result, setResult] = useState<RecognitionRun | null>(null);
  const [selectedSegmentIdx, setSelectedSegmentIdx] = useState<number>(0);

  const inkCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef<boolean>(false);
  const activeStrokeRef = useRef<StrokePath | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Render either drawing strokes or uploaded image onto the primary ink canvas
  const redrawInkCanvas = useCallback(
    (strokeList: StrokePath[], imageObj: HTMLImageElement | null, mode: 'draw' | 'upload') => {
      const canvas = inkCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

      if (mode === 'upload' && imageObj) {
        const scale = Math.min(
          (CANVAS_W - 24) / imageObj.width,
          (CANVAS_H - 24) / imageObj.height
        );
        const drawW = imageObj.width * scale;
        const drawH = imageObj.height * scale;
        const dx = (CANVAS_W - drawW) / 2;
        const dy = (CANVAS_H - drawH) / 2;
        ctx.drawImage(imageObj, dx, dy, drawW, drawH);
      } else {
        ctx.strokeStyle = '#0f172a';
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        for (const stroke of strokeList) {
          if (stroke.points.length === 0) continue;
          ctx.lineWidth = stroke.width;
          ctx.beginPath();
          if (stroke.points.length === 1) {
            ctx.fillStyle = '#0f172a';
            ctx.arc(stroke.points[0].x, stroke.points[0].y, stroke.width / 2, 0, Math.PI * 2);
            ctx.fill();
          } else {
            ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
            for (let i = 1; i < stroke.points.length; i++) {
              ctx.lineTo(stroke.points[i].x, stroke.points[i].y);
            }
            ctx.stroke();
          }
        }
      }
    },
    []
  );

  // Run full OpenCV preprocessing + CNN classification
  const runInference = useCallback(
    (activeDataset: DatasetMode, activeCvConfig: CVConfig) => {
      const canvas = inkCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      const t0 = performance.now();
      const imageData = ctx.getImageData(0, 0, CANVAS_W, CANVAS_H);
      const pipeline = runCVPipeline(imageData, activeCvConfig);

      const predictions: GlyphPrediction[] = pipeline.segments.map((seg) =>
        predictGlyph(seg.tensor28x28, seg.aspectRatio, activeDataset)
      );

      let decoded = '';
      pipeline.segments.forEach((seg, idx) => {
        if (seg.hasSpaceBefore && decoded.length > 0) decoded += ' ';
        decoded += predictions[idx]?.label ?? '?';
      });

      const elapsed = performance.now() - t0;
      setResult({
        pipeline,
        predictions,
        decodedText: decoded,
        inferenceMs: elapsed,
      });
      setSelectedSegmentIdx((prev) =>
        pipeline.segments.length === 0 ? 0 : Math.min(prev, pipeline.segments.length - 1)
      );
    },
    []
  );

  // Sync bounding-box overlay canvas whenever result, selection, or toggle changes
  useEffect(() => {
    const overlay = overlayCanvasRef.current;
    if (!overlay) return;
    const ctx = overlay.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

    if (!showOverlay || !result || result.pipeline.segments.length === 0) return;

    result.pipeline.segments.forEach((seg, idx) => {
      const { x, y, w, h } = seg.bbox;
      const pred = result.predictions[idx];
      const isSelected = idx === selectedSegmentIdx;

      ctx.strokeStyle = isSelected ? '#2563eb' : 'rgba(37, 99, 235, 0.5)';
      ctx.lineWidth = isSelected ? 2 : 1.25;
      ctx.setLineDash(isSelected ? [] : [4, 3]);
      ctx.strokeRect(x - 3, y - 3, w + 6, h + 6);
      ctx.setLineDash([]);

      if (pred) {
        const tag = `${pred.label} ${(pred.confidence * 100).toFixed(0)}%`;
        ctx.font = '600 11px "IBM Plex Mono", monospace';
        const textW = ctx.measureText(tag).width;
        const labelY = Math.max(16, y - 8);
        ctx.fillStyle = isSelected ? '#2563eb' : '#1e293b';
        ctx.fillRect(x - 3, labelY - 13, textW + 8, 16);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(tag, x + 1, labelY - 1);
      }
    });
  }, [result, selectedSegmentIdx, showOverlay]);

  // Apply a handwritten preset onto the canvas
  const applyPreset = useCallback(
    (preset: SamplePreset) => {
      const presetStrokes: StrokePath[] = preset.strokes.map((pts) => ({
        width: preset.kind === 'sequence' ? 11 : 14,
        points: pts.map(([nx, ny]) => ({
          x: nx * CANVAS_W,
          y: ny * CANVAS_H,
        })),
      }));

      setInputMode('draw');
      setDatasetMode(preset.recommendedMode);
      setStrokes(presetStrokes);
      setSelectedSegmentIdx(0);
      redrawInkCanvas(presetStrokes, null, 'draw');
      runInference(preset.recommendedMode, cvConfig);
    },
    [cvConfig, redrawInkCanvas, runInference]
  );

  // Load initial sample preset on mount so the workbench opens alive with real detections
  const didInitRef = useRef(false);
  useEffect(() => {
    if (didInitRef.current) return;
    didInitRef.current = true;
    const initial = SAMPLE_PRESETS.find((p) => p.id === 'seq-2026') ?? SAMPLE_PRESETS[0];
    applyPreset(initial);
  }, [applyPreset]);

  // Re-run inference when dataset mode or CV settings change
  useEffect(() => {
    if (!didInitRef.current) return;
    redrawInkCanvas(strokes, uploadedImage, inputMode);
    runInference(datasetMode, cvConfig);
  }, [datasetMode, cvConfig, inputMode, uploadedImage, strokes, redrawInkCanvas, runInference]);

  const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>): StrokePoint => {
    const canvas = inkCanvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_W,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_H,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (inputMode !== 'draw') return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = getCanvasPoint(e);
    isDrawingRef.current = true;
    activeStrokeRef.current = { width: brushSize, points: [pt] };

    const ctx = inkCanvasRef.current?.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = getCanvasPoint(e);
    setCursorCoords({ x: Math.round(pt.x), y: Math.round(pt.y) });

    if (!isDrawingRef.current || !activeStrokeRef.current || inputMode !== 'draw') return;
    const prev = activeStrokeRef.current.points[activeStrokeRef.current.points.length - 1];
    activeStrokeRef.current.points.push(pt);

    const ctx = inkCanvasRef.current?.getContext('2d', { willReadFrequently: true });
    if (ctx && prev) {
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = brushSize;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(prev.x, prev.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
    }
  };

  const handlePointerUp = () => {
    if (!isDrawingRef.current || !activeStrokeRef.current) return;
    isDrawingRef.current = false;
    const finished = activeStrokeRef.current;
    activeStrokeRef.current = null;
    setStrokes((prev) => [...prev, finished]);
  };

  const handleUndo = () => {
    setStrokes((prev) => prev.slice(0, -1));
  };

  const handleClear = () => {
    setStrokes([]);
    setUploadedImage(null);
    setUploadedFileName('');
    setUploadError('');
    setSelectedSegmentIdx(0);
    redrawInkCanvas([], null, 'draw');
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setUploadError('Please upload a PNG, JPG, or WEBP image file.');
      return;
    }

    setUploadError('');
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        setUploadedImage(img);
        setUploadedFileName(file.name);
        setInputMode('upload');
      };
      img.onerror = () => setUploadError('Could not decode the uploaded image.');
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const selectedSegment = result?.pipeline.segments[selectedSegmentIdx] ?? null;
  const selectedPrediction = result?.predictions[selectedSegmentIdx] ?? null;
  const avgConfidence =
    result && result.predictions.length > 0
      ? result.predictions.reduce((acc, p) => acc + p.confidence, 0) / result.predictions.length
      : 0;

  return (
    <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-6">
      <div className="flex flex-col lg:flex-row gap-6 items-start">
        {/* Left Control & Parameter Column */}
        <aside className="w-full lg:w-[320px] shrink-0 bg-white border border-slate-200 rounded-lg divide-y divide-slate-200">
          {/* Dataset Vocabulary */}
          <div className="p-4">
            <h2 className="text-xs font-semibold text-slate-500 tracking-wide mb-2.5">
              Dataset Vocabulary
            </h2>
            <div className="flex flex-col gap-1.5">
              {DATASET_OPTIONS.map((opt) => {
                const active = datasetMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setDatasetMode(opt.id)}
                    className={`w-full text-left px-3 py-2 rounded-md border transition-colors ${
                      active
                        ? 'bg-blue-50/80 border-blue-600 text-slate-900'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold">{opt.label}</span>
                      {active && (
                        <span className="text-xs font-mono text-blue-700">Active</span>
                      )}
                    </div>
                    <div className="text-xs text-slate-500 font-mono mt-0.5">{opt.classes}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Input Mode & Brush Controls */}
          <div className="p-4">
            <h2 className="text-xs font-semibold text-slate-500 tracking-wide mb-2.5">
              Input Source
            </h2>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md mb-3.5">
              <button
                type="button"
                onClick={() => setInputMode('draw')}
                className={`flex items-center justify-center gap-1.5 py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  inputMode === 'draw'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <PenTool className="w-3.5 h-3.5" />
                Draw Pad
              </button>
              <button
                type="button"
                onClick={() => setInputMode('upload')}
                className={`flex items-center justify-center gap-1.5 py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  inputMode === 'upload'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <ImageIcon className="w-3.5 h-3.5" />
                Upload Image
              </button>
            </div>

            {inputMode === 'draw' ? (
              <div>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <label htmlFor="brush-slider" className="text-slate-600 font-medium">
                    Pen Stroke Width
                  </label>
                  <span className="font-mono tabular-nums text-slate-900">{brushSize} px</span>
                </div>
                <input
                  id="brush-slider"
                  type="range"
                  min={6}
                  max={24}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  className="w-full accent-blue-600 cursor-pointer"
                />
              </div>
            ) : (
              <div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handleImageUpload}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="w-full flex items-center justify-center gap-2 py-2.5 px-3 text-xs font-medium text-slate-800 bg-slate-50 border border-dashed border-slate-300 rounded-md hover:border-blue-500 hover:bg-blue-50/40 transition-colors"
                >
                  <Upload className="w-4 h-4 text-blue-600" />
                  Select Handwritten Image
                </button>
                {uploadedFileName && (
                  <p className="text-xs font-mono text-slate-600 mt-2 truncate">
                    Loaded: {uploadedFileName}
                  </p>
                )}
                {uploadError && (
                  <p className="text-xs text-rose-600 mt-2">{uploadError}</p>
                )}
              </div>
            )}
          </div>

          {/* OpenCV Preprocessing Controls */}
          <div className="p-4">
            <h2 className="text-xs font-semibold text-slate-500 tracking-wide mb-3">
              OpenCV Preprocessing
            </h2>
            <div className="space-y-2.5 text-xs">
              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-slate-700">Gaussian Blur (3×3)</span>
                <input
                  type="checkbox"
                  checked={cvConfig.gaussianBlur}
                  onChange={(e) =>
                    setCvConfig((c) => ({ ...c, gaussianBlur: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-600 rounded"
                />
              </label>

              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-slate-700">Otsu Auto Threshold</span>
                <input
                  type="checkbox"
                  checked={cvConfig.useOtsu}
                  onChange={(e) =>
                    setCvConfig((c) => ({ ...c, useOtsu: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-600 rounded"
                />
              </label>

              <div className={cvConfig.useOtsu ? 'opacity-50' : ''}>
                <div className="flex items-center justify-between mb-1">
                  <span className="text-slate-600">Threshold Level</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {cvConfig.useOtsu
                      ? `${result?.pipeline.thresholdUsed ?? 0} (Otsu)`
                      : cvConfig.manualThreshold}
                  </span>
                </div>
                <input
                  type="range"
                  min={16}
                  max={235}
                  disabled={cvConfig.useOtsu}
                  value={cvConfig.manualThreshold}
                  onChange={(e) =>
                    setCvConfig((c) => ({ ...c, manualThreshold: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-600 cursor-pointer disabled:cursor-not-allowed"
                />
              </div>

              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-slate-700">Morphological Dilate (3×3)</span>
                <input
                  type="checkbox"
                  checked={cvConfig.dilateStrokes}
                  onChange={(e) =>
                    setCvConfig((c) => ({ ...c, dilateStrokes: e.target.checked }))
                  }
                  className="w-4 h-4 accent-blue-600 rounded"
                />
              </label>

              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-slate-700">Contour Bounding Boxes</span>
                <input
                  type="checkbox"
                  checked={showOverlay}
                  onChange={(e) => setShowOverlay(e.target.checked)}
                  className="w-4 h-4 accent-blue-600 rounded"
                />
              </label>
            </div>
          </div>

          {/* Sample Presets */}
          <div className="p-4">
            <h2 className="text-xs font-semibold text-slate-500 tracking-wide mb-2.5">
              Handwritten Test Samples
            </h2>
            <div className="grid grid-cols-2 gap-1.5">
              {SAMPLE_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset)}
                  className="px-2.5 py-2 text-left bg-slate-50 hover:bg-blue-50 border border-slate-200 hover:border-blue-400 rounded-md transition-colors"
                >
                  <div className="text-xs font-semibold text-slate-800 truncate">
                    {preset.label}
                  </div>
                  <div className="text-[11px] font-mono text-slate-500 truncate">
                    {preset.kind === 'sequence' ? 'Multi-char OCR' : 'Single glyph'}
                  </div>
                </button>
              ))}
            </div>
          </div>
        </aside>

        {/* Main Viewport & Inference Stage */}
        <div className="flex-1 min-w-0 space-y-6">
          {/* Primary Canvas Card */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-200 bg-slate-50/70">
              <div className="flex items-center gap-2 text-xs text-slate-600">
                <span className="font-semibold text-slate-900">
                  Handwriting Input Stage
                </span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  {CANVAS_W}×{CANVAS_H} px
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  {inputMode === 'draw'
                    ? 'Draw single characters or spaced words'
                    : 'Uploaded image auto-scaled & binarized'}
                </span>
              </div>

              <div className="flex items-center gap-2">
                {inputMode === 'draw' && (
                  <button
                    type="button"
                    onClick={handleUndo}
                    disabled={strokes.length === 0}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 transition-colors whitespace-nowrap"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Undo
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleClear}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap"
                >
                  <Eraser className="w-3.5 h-3.5" />
                  Clear
                </button>
                <button
                  type="button"
                  onClick={() => runInference(datasetMode, cvConfig)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap"
                >
                  <Play className="w-3.5 h-3.5" />
                  Recognize
                </button>
              </div>
            </div>

            {/* Interactive Canvas Wrapper */}
            <div className="relative bg-white select-none">
              {/* Subtle drafting guide lines */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0"
                style={{
                  backgroundImage:
                    'linear-gradient(to right, rgba(148,163,184,0.12) 1px, transparent 1px), linear-gradient(to bottom, rgba(148,163,184,0.12) 1px, transparent 1px)',
                  backgroundSize: '32px 32px',
                }}
              />

              <canvas
                ref={inkCanvasRef}
                width={CANVAS_W}
                height={CANVAS_H}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerLeave={() => {
                  setCursorCoords(null);
                  handlePointerUp();
                }}
                className={`relative block w-full h-auto touch-none ${
                  inputMode === 'draw' ? 'cursor-crosshair' : 'cursor-default'
                }`}
              />

              <canvas
                ref={overlayCanvasRef}
                width={CANVAS_W}
                height={CANVAS_H}
                className="pointer-events-none absolute inset-0 w-full h-auto"
              />

              {/* Live Coordinate HUD */}
              <div className="pointer-events-none absolute top-2.5 right-3 text-[11px] font-mono tabular-nums text-slate-400 bg-white/85 px-2 py-0.5 rounded border border-slate-200/80">
                {cursorCoords ? `x:${cursorCoords.x}  y:${cursorCoords.y}` : 'x:—  y:—'}
              </div>
            </div>

            {/* Decoded Output Ribbon */}
            <div className="grid grid-cols-1 md:grid-cols-12 border-t border-slate-200 bg-slate-50/60 divide-y md:divide-y-0 md:divide-x divide-slate-200">
              <div className="md:col-span-5 px-4 py-3.5">
                <div className="text-xs text-slate-500 mb-1">Predicted Output</div>
                <div className="text-3xl font-mono font-semibold tracking-wider text-slate-900 tabular-nums min-h-[2.25rem]">
                  {result?.decodedText ? result.decodedText : '—'}
                </div>
              </div>

              <div className="md:col-span-4 px-4 py-3.5">
                <div className="text-xs text-slate-500 mb-1.5">
                  Segmented Characters ({result?.pipeline.segments.length ?? 0})
                </div>
                {result && result.pipeline.segments.length > 0 ? (
                  <div className="flex flex-wrap gap-1.5">
                    {result.predictions.map((pred, idx) => {
                      const active = idx === selectedSegmentIdx;
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setSelectedSegmentIdx(idx)}
                          className={`px-2.5 py-1 rounded border font-mono text-sm tabular-nums transition-colors ${
                            active
                              ? 'bg-blue-600 border-blue-600 text-white font-semibold'
                              : 'bg-white border-slate-200 text-slate-800 hover:border-blue-400'
                          }`}
                        >
                          {pred.label}
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-xs text-slate-400">
                    Draw or upload characters above to segment
                  </div>
                )}
              </div>

              <div className="md:col-span-3 px-4 py-3.5 flex flex-col justify-center">
                <div className="flex items-baseline justify-between">
                  <span className="text-xs text-slate-500">Mean Confidence</span>
                  <span className="text-lg font-mono font-semibold text-slate-900 tabular-nums">
                    {result && result.predictions.length > 0
                      ? `${(avgConfidence * 100).toFixed(1)}%`
                      : '—'}
                  </span>
                </div>
                <div className="flex items-baseline justify-between mt-1">
                  <span className="text-xs text-slate-500">Pipeline Latency</span>
                  <span className="text-xs font-mono text-slate-600 tabular-nums">
                    {result ? `${result.inferenceMs.toFixed(1)} ms` : '—'}
                  </span>
                </div>
              </div>
            </div>
          </section>

          {/* OpenCV Preprocessing Stages Strip */}
          <section className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="flex items-center justify-between gap-4 mb-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  OpenCV Preprocessing Stages
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Deterministic computer vision pipeline normalizing input strokes to 28×28 MNIST/EMNIST tensors
                </p>
              </div>
              {result && (
                <div className="hidden sm:flex items-center gap-2 text-xs font-mono text-slate-500 tabular-nums">
                  <span>Polarity: {result.pipeline.invertedPolarity ? 'Inverted' : 'Direct'}</span>
                  <span aria-hidden="true">·</span>
                  <span>T = {result.pipeline.thresholdUsed}</span>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">1. Grayscale &amp; Blur</span>
                  <span className="font-mono text-slate-400">cv2.GaussianBlur</span>
                </div>
                <ImageDataCanvas imageData={result?.pipeline.grayBlurredData ?? null} />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">2. Binary &amp; Contours</span>
                  <span className="font-mono text-slate-400">cv2.findContours</span>
                </div>
                <ImageDataCanvas
                  imageData={result?.pipeline.binaryData ?? null}
                  boxes={result?.pipeline.segments.map((s) => s.bbox)}
                  selectedIndex={selectedSegmentIdx}
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-700">
                    3. Centered 28×28 Tensor
                  </span>
                  <span className="font-mono text-slate-400">
                    {selectedSegment ? `Glyph #${selectedSegmentIdx + 1}` : 'float32'}
                  </span>
                </div>
                <div className="h-24 flex items-center gap-3 px-3 bg-slate-50 rounded border border-slate-200">
                  <TensorGridCanvas
                    tensor={selectedSegment?.tensor28x28 ?? null}
                    size={28}
                    showCrosshair
                    colormap="grayscale"
                    className="w-[80px] h-[80px] shrink-0"
                  />
                  <div className="text-xs font-mono text-slate-600 space-y-1 tabular-nums min-w-0">
                    <div>Shape: (28, 28, 1)</div>
                    <div>
                      BBox:{' '}
                      {selectedSegment
                        ? `${selectedSegment.bbox.w}×${selectedSegment.bbox.h}px`
                        : '—'}
                    </div>
                    <div>
                      Holes: {selectedPrediction ? selectedPrediction.holeCount : '—'}
                    </div>
                    <div>
                      Ink:{' '}
                      {selectedSegment
                        ? `${(selectedSegment.inkCoverage * 100).toFixed(1)}%`
                        : '—'}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* Bottom Split: Softmax Distribution + Live Conv2D Feature Maps */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            {/* Softmax Probabilities */}
            <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-sm font-semibold text-slate-900">
                  Softmax Class Probabilities
                </h2>
                <span className="text-xs font-mono text-slate-500">
                  {selectedPrediction
                    ? `Selected: "${selectedPrediction.label}"`
                    : 'Top-5'}
                </span>
              </div>

              {selectedPrediction ? (
                <div className="space-y-3">
                  {selectedPrediction.top5.map((item, rank) => {
                    const pct = item.probability * 100;
                    const isTop = rank === 0;
                    return (
                      <div key={item.label}>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <div className="flex items-center gap-2">
                            <span
                              className={`font-mono font-semibold w-5 ${
                                isTop ? 'text-blue-700' : 'text-slate-700'
                              }`}
                            >
                              {item.label}
                            </span>
                            <span className="text-slate-400">
                              {isTop ? 'Top prediction' : `Rank #${rank + 1}`}
                            </span>
                          </div>
                          <span className="font-mono tabular-nums font-medium text-slate-900">
                            {pct.toFixed(2)}%
                          </span>
                        </div>
                        <div className="w-full h-2 bg-slate-100 rounded-xs overflow-hidden">
                          <div
                            className={`h-full transition-all duration-200 ${
                              isTop ? 'bg-blue-600' : 'bg-slate-400'
                            }`}
                            style={{ width: `${Math.max(1.5, pct)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}

                  <div className="pt-3 mt-3 border-t border-slate-100 grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                    <div>
                      <div className="text-slate-400">Aspect</div>
                      <div className="text-slate-800 font-medium mt-0.5">
                        {selectedPrediction.aspectRatio.toFixed(2)}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Euler Holes</div>
                      <div className="text-slate-800 font-medium mt-0.5">
                        {selectedPrediction.holeCount}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Confidence</div>
                      <div className="text-slate-800 font-medium mt-0.5">
                        {(selectedPrediction.confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-10 text-center text-xs text-slate-400">
                  Draw a digit or character to inspect Softmax probabilities.
                </div>
              )}
            </section>

            {/* Live Conv2D Feature Map Activations */}
            <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <Layers className="w-4 h-4 text-blue-600" />
                  <h2 className="text-sm font-semibold text-slate-900">
                    Conv2D (3×3) + ReLU + MaxPool (2×2) Activations
                  </h2>
                </div>
                <span className="text-xs font-mono text-slate-500 tabular-nums">
                  8 × (14×14)
                </span>
              </div>

              {selectedPrediction ? (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {selectedPrediction.featureMaps.map((fm) => (
                    <div key={fm.name} className="flex flex-col items-center">
                      <TensorGridCanvas
                        tensor={fm.data}
                        size={fm.size}
                        colormap="cobalt"
                        className="w-full aspect-square max-w-[96px]"
                      />
                      <div className="mt-1.5 text-center">
                        <div className="text-[11px] font-medium text-slate-800 leading-tight">
                          {fm.name}
                        </div>
                        <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                          {fm.kernelLabel} · max {fm.maxActivation.toFixed(1)}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="py-10 text-center text-xs text-slate-400">
                  Convolutional activation maps appear here once a character is segmented.
                </div>
              )}
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
