import { useState } from 'react';
import { Check, Copy, Download, FileText } from 'lucide-react';

interface DocumentationViewProps {
  onDownloadReadme: () => void;
  onDownloadNotebook: () => void;
}

const SETUP_CMD = `python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
jupyter notebook handwritten_character_recognition.ipynb`;

export function DocumentationView({
  onDownloadReadme,
  onDownloadNotebook,
}: DocumentationViewProps) {
  const [copiedCmd, setCopiedCmd] = useState(false);

  const handleCopySetup = async () => {
    try {
      await navigator.clipboard.writeText(SETUP_CMD);
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="max-w-[1040px] mx-auto px-4 sm:px-6 py-6 space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-slate-200">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
            <FileText className="w-4 h-4 text-blue-600" />
            <span>README.md</span>
            <span aria-hidden="true">·</span>
            <span>Task 3 Deliverable Documentation</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 mt-1">
            Handwritten Character Recognition
          </h1>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onDownloadReadme}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Download README.md
          </button>
          <button
            type="button"
            onClick={onDownloadNotebook}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Download .ipynb
          </button>
        </div>
      </div>

      {/* Overview */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">01. Project Objective</h2>
        <p className="text-sm text-slate-600 leading-relaxed max-w-3xl">
          Handwritten character recognition systems power banking check processing, document
          digitization, postal address routing, and historical archive OCR. This project builds a
          complete deep learning pipeline using Python, OpenCV, and TensorFlow/Keras that accepts
          handwritten image inputs, normalizes and segments individual characters, classifies
          digits and alphabets using Convolutional Neural Networks (CNNs), and extends to
          segmentation-free word and sentence recognition with CRNN + CTC models.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <div className="text-xs font-semibold text-slate-900">Image Input &amp; Capture</div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              Accepts raw scanned pages, camera photos, or interactive canvas strokes in both dark
              and light ink polarities.
            </p>
          </div>
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <div className="text-xs font-semibold text-slate-900">OpenCV Preprocessing</div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              Grayscale conversion, Gaussian denoising, Otsu binarization, contour segmentation,
              and 28×28 center-of-mass framing.
            </p>
          </div>
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
            <div className="text-xs font-semibold text-slate-900">CNN &amp; CRNN Inference</div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              Regularized 3-block CNN for single/segmented glyphs plus a Bidirectional LSTM + CTC
              architecture for cursive words.
            </p>
          </div>
        </div>
      </section>

      {/* Datasets Table */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <h2 className="text-base font-semibold text-slate-900 mb-3">
          02. Datasets &amp; Benchmarks
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500">
                <th className="py-2.5 pr-4 font-semibold">Dataset</th>
                <th className="py-2.5 px-4 font-semibold">Classes</th>
                <th className="py-2.5 px-4 font-semibold">Train / Test Split</th>
                <th className="py-2.5 px-4 font-semibold">Tensor Spec</th>
                <th className="py-2.5 pl-4 font-semibold">Target Task</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              <tr>
                <td className="py-3 pr-4 font-semibold text-slate-900">MNIST</td>
                <td className="py-3 px-4 font-mono tabular-nums text-slate-700">10 (0–9)</td>
                <td className="py-3 px-4 font-mono tabular-nums text-slate-700">
                  60,000 / 10,000
                </td>
                <td className="py-3 px-4 font-mono text-slate-700">28×28×1</td>
                <td className="py-3 pl-4 text-slate-600">Handwritten digit baseline</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-semibold text-slate-900">EMNIST Balanced</td>
                <td className="py-3 px-4 font-mono tabular-nums text-slate-700">
                  47 (0–9, A–Z, a–z)
                </td>
                <td className="py-3 px-4 font-mono tabular-nums text-slate-700">
                  112,800 / 18,800
                </td>
                <td className="py-3 px-4 font-mono text-slate-700">28×28×1</td>
                <td className="py-3 pl-4 text-slate-600">Balanced alphanumeric OCR</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-semibold text-slate-900">EMNIST ByClass</td>
                <td className="py-3 px-4 font-mono tabular-nums text-slate-700">
                  62 (0–9, A–Z, a–z)
                </td>
                <td className="py-3 px-4 font-mono tabular-nums text-slate-700">
                  697,932 / 116,323
                </td>
                <td className="py-3 px-4 font-mono text-slate-700">28×28×1</td>
                <td className="py-3 pl-4 text-slate-600">Full case-sensitive recognition</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Running Locally */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">
            03. Local Jupyter Notebook Setup
          </h2>
          <button
            type="button"
            onClick={handleCopySetup}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 border border-slate-200 rounded hover:bg-slate-50 transition-colors"
          >
            {copiedCmd ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                Copy Commands
              </>
            )}
          </button>
        </div>

        <pre className="p-4 rounded-md bg-slate-950 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
          <code>{SETUP_CMD}</code>
        </pre>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 text-xs text-slate-600">
          <div>
            <h3 className="font-semibold text-slate-900 mb-1.5">Repository Files</h3>
            <ul className="space-y-1 font-mono">
              <li>handwritten_character_recognition.ipynb</li>
              <li>README.md</li>
              <li>requirements.txt</li>
            </ul>
          </div>
          <div>
            <h3 className="font-semibold text-slate-900 mb-1.5">Expected Learning Outcomes</h3>
            <ul className="space-y-1">
              <li>Image preprocessing, Otsu thresholding &amp; contour segmentation</li>
              <li>CNN architecture design, BatchNorm, pooling &amp; dropout</li>
              <li>Computer vision normalization &amp; confusion matrix error analysis</li>
              <li>Scaling single-character OCR to CRNN + CTC sequence models</li>
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}
