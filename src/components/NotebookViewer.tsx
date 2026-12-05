import { useState } from 'react';
import { Check, Copy, Download, FileCode2 } from 'lucide-react';
import {
  NOTEBOOK_CELLS,
  NOTEBOOK_FILENAME,
  REQUIREMENTS_TXT,
  type NotebookCell,
} from '../data/notebookData';

interface NotebookViewerProps {
  onDownloadNotebook: () => void;
  onDownloadRequirements: () => void;
}

export function NotebookViewer({
  onDownloadNotebook,
  onDownloadRequirements,
}: NotebookViewerProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activeSection, setActiveSection] = useState<string>('all');

  const sections = Array.from(new Set(NOTEBOOK_CELLS.map((c) => c.section)));
  const visibleCells =
    activeSection === 'all'
      ? NOTEBOOK_CELLS
      : NOTEBOOK_CELLS.filter((c) => c.section === activeSection);

  const handleCopy = async (cell: NotebookCell) => {
    try {
      await navigator.clipboard.writeText(cell.source);
      setCopiedId(cell.id);
      setTimeout(() => setCopiedId((curr) => (curr === cell.id ? null : curr)), 1800);
    } catch {
      // Clipboard blocked in restricted context
    }
  };

  return (
    <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-6">
      {/* Notebook Header Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-5 border-b border-slate-200 mb-6">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
            <FileCode2 className="w-4 h-4 text-blue-600" />
            <span>{NOTEBOOK_FILENAME}</span>
            <span aria-hidden="true">·</span>
            <span>nbformat 4.5</span>
            <span aria-hidden="true">·</span>
            <span>Python 3 / TensorFlow / OpenCV</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 mt-1">
            Jupyter Notebook Source &amp; Execution Trace
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onDownloadRequirements}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            requirements.txt
          </button>
          <button
            type="button"
            onClick={onDownloadNotebook}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Download .ipynb
          </button>
        </div>
      </div>

      <div className="flex flex-col lg:flex-row gap-6 items-start">
        {/* Table of Contents Sidebar */}
        <aside className="w-full lg:w-[260px] shrink-0 bg-white border border-slate-200 rounded-lg p-3 lg:sticky lg:top-20">
          <div className="text-xs font-semibold text-slate-500 px-2 pb-2 mb-1 border-b border-slate-100">
            Notebook Sections
          </div>
          <nav className="space-y-0.5">
            <button
              type="button"
              onClick={() => setActiveSection('all')}
              className={`w-full text-left px-2.5 py-1.5 rounded text-xs font-medium transition-colors ${
                activeSection === 'all'
                  ? 'bg-blue-50 text-blue-700'
                  : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
              }`}
            >
              All Cells ({NOTEBOOK_CELLS.length})
            </button>
            {sections.map((sec) => (
              <button
                key={sec}
                type="button"
                onClick={() => setActiveSection(sec)}
                className={`w-full text-left px-2.5 py-1.5 rounded text-xs font-medium transition-colors truncate ${
                  activeSection === sec
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                }`}
              >
                {sec}
              </button>
            ))}
          </nav>

          <div className="mt-4 pt-3 border-t border-slate-100 px-2">
            <div className="text-xs font-semibold text-slate-700 mb-1.5">
              Dependencies
            </div>
            <pre className="text-[11px] font-mono text-slate-500 leading-relaxed whitespace-pre-wrap">
              {REQUIREMENTS_TXT.trim()}
            </pre>
          </div>
        </aside>

        {/* Notebook Cell Stream */}
        <div className="flex-1 min-w-0 space-y-4">
          {visibleCells.map((cell) => {
            if (cell.cellType === 'markdown') {
              const lines = cell.source.split('\n');
              return (
                <article
                  key={cell.id}
                  className="bg-white border border-slate-200 rounded-lg px-5 py-4 space-y-2"
                >
                  {lines.map((line, idx) => {
                    if (line.startsWith('# ')) {
                      return (
                        <h2 key={idx} className="text-lg font-bold text-slate-900">
                          {line.slice(2)}
                        </h2>
                      );
                    }
                    if (line.startsWith('## ')) {
                      return (
                        <h3 key={idx} className="text-base font-semibold text-slate-900">
                          {line.slice(3)}
                        </h3>
                      );
                    }
                    if (line.startsWith('> ')) {
                      return (
                        <p
                          key={idx}
                          className="text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded px-3 py-2"
                        >
                          {line.slice(2).replace(/\*\*/g, '')}
                        </p>
                      );
                    }
                    if (line.trim() === '') return null;
                    return (
                      <p key={idx} className="text-sm text-slate-600 leading-relaxed">
                        {line.replace(/\*\*/g, '').replace(/`/g, '')}
                      </p>
                    );
                  })}
                </article>
              );
            }

            return (
              <article
                key={cell.id}
                className="bg-white border border-slate-200 rounded-lg overflow-hidden"
              >
                <div className="flex items-center justify-between px-4 py-2 bg-slate-50 border-b border-slate-200">
                  <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
                    <span className="text-blue-700 font-semibold">
                      In [{cell.executionCount ?? ' '}]
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>{cell.section}</span>
                  </div>

                  <button
                    type="button"
                    onClick={() => handleCopy(cell)}
                    className="inline-flex items-center gap-1 text-xs text-slate-600 hover:text-slate-900 px-2 py-1 rounded hover:bg-slate-200/60 transition-colors"
                  >
                    {copiedId === cell.id ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy
                      </>
                    )}
                  </button>
                </div>

                <pre className="p-4 bg-slate-950 text-slate-100 text-xs font-mono overflow-x-auto leading-relaxed">
                  <code>{cell.source}</code>
                </pre>

                {cell.output && (
                  <div className="px-4 py-3 bg-slate-50 border-t border-slate-200">
                    <div className="text-[11px] font-mono text-slate-400 mb-1">
                      Out [{cell.executionCount ?? ' '}]
                    </div>
                    <pre className="text-xs font-mono text-slate-700 overflow-x-auto leading-relaxed whitespace-pre">
                      {cell.output}
                    </pre>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </div>
    </div>
  );
}
