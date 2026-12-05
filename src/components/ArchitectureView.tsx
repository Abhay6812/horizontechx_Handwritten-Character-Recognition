import { useState } from 'react';
import {
  CNN_LAYERS,
  CRNN_LAYERS,
  EMNIST_HISTORY,
  MNIST_CONFUSION_MATRIX,
  MNIST_HISTORY,
  type ArchitectureLayer,
} from '../data/benchmarkData';

export function ArchitectureView() {
  const [modelTab, setModelTab] = useState<'cnn' | 'crnn'>('cnn');
  const [selectedLayerId, setSelectedLayerId] = useState<string>(CNN_LAYERS[1].id);
  const [curveDataset, setCurveDataset] = useState<'mnist' | 'emnist'>('mnist');
  const [curveMetric, setCurveMetric] = useState<'accuracy' | 'loss'>('accuracy');
  const [hoveredEpochIdx, setHoveredEpochIdx] = useState<number | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ row: number; col: number; val: number } | null>(
    null
  );

  const layers = modelTab === 'cnn' ? CNN_LAYERS : CRNN_LAYERS;
  const activeLayer: ArchitectureLayer =
    layers.find((l) => l.id === selectedLayerId) ?? layers[0];

  const totalParams = layers.reduce((sum, l) => sum + l.params, 0);

  const history = curveDataset === 'mnist' ? MNIST_HISTORY : EMNIST_HISTORY;
  const chartW = 540;
  const chartH = 220;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const yMin = curveMetric === 'accuracy' ? (curveDataset === 'mnist' ? 88 : 68) : 0;
  const yMax = curveMetric === 'accuracy' ? 100 : curveDataset === 'mnist' ? 0.38 : 1.05;

  const xPos = (idx: number) => padL + (idx / (history.length - 1)) * plotW;
  const yPos = (val: number) =>
    padT + plotH - ((Math.max(yMin, Math.min(yMax, val)) - yMin) / (yMax - yMin)) * plotH;

  const trainPoints = history
    .map((pt, i) => `${xPos(i)},${yPos(curveMetric === 'accuracy' ? pt.trainAcc : pt.trainLoss)}`)
    .join(' ');
  const valPoints = history
    .map((pt, i) => `${xPos(i)},${yPos(curveMetric === 'accuracy' ? pt.valAcc : pt.valLoss)}`)
    .join(' ');

  const hoveredPoint = hoveredEpochIdx !== null ? history[hoveredEpochIdx] : null;

  return (
    <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-6 space-y-6">
      {/* Header & Model Switch */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Deep Learning Model Architecture &amp; Benchmarks
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Inspect layer tensor dimensions, parameter budgets, training convergence, and the
            CRNN + CTC extension for full word and sentence recognition.
          </p>
        </div>

        <div className="inline-flex p-1 bg-slate-200/70 rounded-lg self-start">
          <button
            type="button"
            onClick={() => {
              setModelTab('cnn');
              setSelectedLayerId(CNN_LAYERS[1].id);
            }}
            className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap ${
              modelTab === 'cnn'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Core CNN (Single Glyph)
          </button>
          <button
            type="button"
            onClick={() => {
              setModelTab('crnn');
              setSelectedLayerId(CRNN_LAYERS[1].id);
            }}
            className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap ${
              modelTab === 'crnn'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            CRNN + CTC (Word / Sentence)
          </button>
        </div>
      </div>

      {/* Top Benchmark Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">MNIST Test Accuracy</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              99.42
            </span>
            <span className="text-xs font-mono text-slate-400 ml-1.5">%</span>
          </div>
          <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
            10,000 test digits · 58 errors
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">EMNIST Balanced Accuracy</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              91.85
            </span>
            <span className="text-xs font-mono text-slate-400 ml-1.5">%</span>
          </div>
          <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
            47 alphanumeric classes
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Selected Model Parameters</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              {totalParams.toLocaleString()}
            </span>
          </div>
          <div className="text-xs text-slate-500 mt-1 font-mono">
            {modelTab === 'cnn' ? '~689 KB float32 weights' : '~7.35 MB float32 weights'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs text-slate-500">Input Tensor Spec</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              {modelTab === 'cnn' ? '28×28×1' : '32×128×1'}
            </span>
          </div>
          <div className="text-xs text-slate-500 mt-1 font-mono">
            {modelTab === 'cnn' ? 'Center-of-mass glyph' : 'Unsegmented word strip'}
          </div>
        </div>
      </div>

      {/* Interactive Layer Pipeline & Inspector */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-slate-900">
              {modelTab === 'cnn'
                ? 'HandwrittenCharacterCNN — Layer Topology'
                : 'CRNN_WordRecognizer — Sequence Topology'}
            </h2>
            <span className="text-xs text-slate-500">Select a layer to inspect</span>
          </div>

          <div className="space-y-2">
            {layers.map((layer, index) => {
              const selected = layer.id === activeLayer.id;
              return (
                <button
                  key={layer.id}
                  type="button"
                  onClick={() => setSelectedLayerId(layer.id)}
                  className={`w-full text-left px-3.5 py-3 rounded-md border transition-colors ${
                    selected
                      ? 'bg-blue-50/80 border-blue-600'
                      : 'bg-white border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span className="text-xs font-mono text-slate-400 tabular-nums w-5">
                        0{index + 1}
                      </span>
                      <span className="text-sm font-semibold text-slate-900 truncate">
                        {layer.name}
                      </span>
                      <span className="text-xs text-slate-500 truncate hidden sm:inline">
                        {layer.type}
                      </span>
                    </div>

                    <div className="flex items-center gap-3 text-xs font-mono tabular-nums shrink-0">
                      <span className="text-slate-700">{layer.outputShape}</span>
                      <span aria-hidden="true" className="text-slate-300">
                        ·
                      </span>
                      <span className="text-slate-500 w-20 text-right">
                        {layer.params.toLocaleString()} p
                      </span>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Layer Inspector Details */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
          <div>
            <div className="text-xs font-mono text-blue-700 mb-1">{activeLayer.type}</div>
            <h3 className="text-lg font-semibold text-slate-900">{activeLayer.name}</h3>

            <div className="grid grid-cols-3 gap-3 my-4 py-3 border-y border-slate-200 text-xs font-mono tabular-nums">
              <div>
                <div className="text-slate-400">Output Shape</div>
                <div className="text-slate-900 font-medium mt-0.5">
                  {activeLayer.outputShape}
                </div>
              </div>
              <div>
                <div className="text-slate-400">Parameters</div>
                <div className="text-slate-900 font-medium mt-0.5">
                  {activeLayer.params.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-slate-400">Receptive Field</div>
                <div className="text-slate-900 font-medium mt-0.5">
                  {activeLayer.receptiveField}
                </div>
              </div>
            </div>

            <p className="text-sm text-slate-600 leading-relaxed">{activeLayer.summary}</p>
          </div>

          <div className="mt-5">
            <div className="text-xs font-medium text-slate-500 mb-1.5">
              TensorFlow / Keras Definition
            </div>
            <pre className="p-3.5 rounded-md bg-slate-950 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
              <code>{activeLayer.kerasCode}</code>
            </pre>
          </div>
        </div>
      </section>

      {/* Training Curves + Confusion Matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Training & Validation Curves */}
        <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Training &amp; Validation Convergence (20 Epochs)
              </h2>
              <div className="flex items-center gap-3 text-xs text-slate-500 mt-1">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-blue-600 inline-block" />
                  Validation
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 border-t-2 border-dashed border-slate-400 inline-block" />
                  Training
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <div className="inline-flex p-0.5 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setCurveDataset('mnist')}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                    curveDataset === 'mnist'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  MNIST
                </button>
                <button
                  type="button"
                  onClick={() => setCurveDataset('emnist')}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                    curveDataset === 'emnist'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  EMNIST
                </button>
              </div>

              <div className="inline-flex p-0.5 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setCurveMetric('accuracy')}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                    curveMetric === 'accuracy'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  Accuracy
                </button>
                <button
                  type="button"
                  onClick={() => setCurveMetric('loss')}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                    curveMetric === 'loss'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  Loss
                </button>
              </div>
            </div>
          </div>

          <div className="relative">
            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="w-full h-auto overflow-visible"
              onMouseLeave={() => setHoveredEpochIdx(null)}
            >
              {/* Horizontal Gridlines */}
              {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                const y = padT + t * plotH;
                const val = yMax - t * (yMax - yMin);
                return (
                  <g key={t}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={chartW - padR}
                      y2={y}
                      stroke="#e2e8f0"
                      strokeWidth="1"
                    />
                    <text
                      x={padL - 8}
                      y={y + 4}
                      textAnchor="end"
                      className="fill-slate-400 text-[10px] font-mono"
                    >
                      {curveMetric === 'accuracy' ? `${val.toFixed(0)}%` : val.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* X Axis Labels */}
              {history.map((pt, idx) =>
                idx % 3 === 0 || idx === history.length - 1 ? (
                  <text
                    key={pt.epoch}
                    x={xPos(idx)}
                    y={chartH - 8}
                    textAnchor="middle"
                    className="fill-slate-400 text-[10px] font-mono"
                  >
                    E{pt.epoch}
                  </text>
                ) : null
              )}

              {/* Training Line (Dashed) */}
              <polyline
                fill="none"
                stroke="#64748b"
                strokeWidth="1.75"
                strokeDasharray="4 3"
                points={trainPoints}
              />

              {/* Validation Line (Solid Cobalt) */}
              <polyline
                fill="none"
                stroke="#2563eb"
                strokeWidth="2.25"
                points={valPoints}
              />

              {/* Hover Crosshair */}
              {hoveredEpochIdx !== null && (
                <line
                  x1={xPos(hoveredEpochIdx)}
                  y1={padT}
                  x2={xPos(hoveredEpochIdx)}
                  y2={padT + plotH}
                  stroke="#94a3b8"
                  strokeDasharray="2 2"
                />
              )}

              {/* Interactive Hit Targets */}
              {history.map((pt, idx) => {
                const cx = xPos(idx);
                const cyVal = yPos(curveMetric === 'accuracy' ? pt.valAcc : pt.valLoss);
                return (
                  <g key={pt.epoch}>
                    <circle
                      cx={cx}
                      cy={cyVal}
                      r={hoveredEpochIdx === idx ? 4.5 : 2.5}
                      fill="#2563eb"
                    />
                    <rect
                      x={cx - 14}
                      y={padT}
                      width={28}
                      height={plotH}
                      fill="transparent"
                      className="cursor-crosshair"
                      onMouseEnter={() => setHoveredEpochIdx(idx)}
                    />
                  </g>
                );
              })}
            </svg>

            <div className="mt-2 h-6 flex items-center justify-between text-xs font-mono tabular-nums text-slate-600 px-1">
              {hoveredPoint ? (
                <>
                  <span>Epoch {hoveredPoint.epoch}</span>
                  <span>
                    Train:{' '}
                    {curveMetric === 'accuracy'
                      ? `${hoveredPoint.trainAcc.toFixed(2)}%`
                      : hoveredPoint.trainLoss.toFixed(3)}
                    {' · '}
                    Val:{' '}
                    <strong className="text-blue-700">
                      {curveMetric === 'accuracy'
                        ? `${hoveredPoint.valAcc.toFixed(2)}%`
                        : hoveredPoint.valLoss.toFixed(3)}
                    </strong>
                  </span>
                </>
              ) : (
                <span className="text-slate-400">
                  Hover across epochs to inspect exact training &amp; validation metrics
                </span>
              )}
            </div>
          </div>
        </section>

        {/* 10x10 MNIST Confusion Matrix */}
        <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-slate-900">
              MNIST Test Confusion Matrix
            </h2>
            <span className="text-xs font-mono text-slate-500 tabular-nums">
              {hoveredCell
                ? `True ${hoveredCell.row} → Pred ${hoveredCell.col}: ${hoveredCell.val}`
                : 'Rows: True · Cols: Pred'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <div className="inline-grid grid-cols-11 gap-0.5 text-[10px] font-mono tabular-nums">
              <div className="w-7 h-6" />
              {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((c) => (
                <div
                  key={`col-${c}`}
                  className="w-7 h-6 flex items-center justify-center text-slate-400 font-semibold"
                >
                  {c}
                </div>
              ))}

              {MNIST_CONFUSION_MATRIX.map((rowVals, r) => (
                <div key={`row-${r}`} className="contents">
                  <div className="w-7 h-7 flex items-center justify-center text-slate-400 font-semibold">
                    {r}
                  </div>
                  {rowVals.map((val, c) => {
                    const isDiag = r === c;
                    const bgClass = isDiag
                      ? 'bg-blue-600 text-white font-semibold'
                      : val === 0
                        ? 'bg-slate-50 text-slate-300'
                        : val >= 3
                          ? 'bg-amber-100 text-amber-900 font-semibold'
                          : 'bg-blue-50 text-blue-800';
                    return (
                      <button
                        key={`${r}-${c}`}
                        type="button"
                        onMouseEnter={() => setHoveredCell({ row: r, col: c, val })}
                        onMouseLeave={() => setHoveredCell(null)}
                        className={`w-7 h-7 flex items-center justify-center rounded-xs transition-transform hover:scale-105 ${bgClass}`}
                      >
                        {val}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>

          <p className="text-xs text-slate-500 mt-3 leading-relaxed">
            Most residual misclassifications occur between geometrically similar stroke pairs such
            as <span className="font-mono text-slate-700">4↔9</span> (7 total),{' '}
            <span className="font-mono text-slate-700">2↔7</span> (6 total), and{' '}
            <span className="font-mono text-slate-700">3↔5</span> (5 total).
          </p>
        </section>
      </div>
    </div>
  );
}
