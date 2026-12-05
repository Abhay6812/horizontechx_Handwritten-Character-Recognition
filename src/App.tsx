import { useState } from 'react';
import { Download } from 'lucide-react';
import { RecognitionLab } from './components/RecognitionLab';
import { ArchitectureView } from './components/ArchitectureView';
import { NotebookViewer } from './components/NotebookViewer';
import { DocumentationView } from './components/DocumentationView';
import {
  buildNotebookIpynbJson,
  NOTEBOOK_FILENAME,
  README_CONTENT,
  REQUIREMENTS_TXT,
} from './data/notebookData';

type WorkspaceTab = 'lab' | 'architecture' | 'notebook' | 'docs';

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'lab', label: 'Recognition Lab' },
  { id: 'architecture', label: 'CNN Architecture' },
  { id: 'notebook', label: 'Jupyter Notebook' },
  { id: 'docs', label: 'Documentation' },
];

function triggerFileDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('lab');

  const handleDownloadNotebook = () => {
    triggerFileDownload(
      NOTEBOOK_FILENAME,
      buildNotebookIpynbJson(),
      'application/x-ipynb+json;charset=utf-8'
    );
  };

  const handleDownloadReadme = () => {
    triggerFileDownload('README.md', README_CONTENT, 'text/markdown;charset=utf-8');
  };

  const handleDownloadRequirements = () => {
    triggerFileDownload('requirements.txt', REQUIREMENTS_TXT, 'text/plain;charset=utf-8');
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-[1400px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line brand wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('lab')}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 hover:text-blue-700 transition-colors"
          >
            ScriptCNN Lab
          </button>

          {/* Zone 2: 4 concise single-line text nav links */}
          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-6 text-sm font-medium"
          >
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                    isActive
                      ? 'text-slate-900 border-blue-600'
                      : 'text-slate-500 border-transparent hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleDownloadNotebook}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download .ipynb
            </button>
          </div>
        </div>

        {/* Compact mobile navigation row */}
        <nav
          aria-label="Mobile navigation"
          className="md:hidden border-t border-slate-100 px-4 py-1.5 flex items-center gap-4 overflow-x-auto text-xs font-medium"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`py-1 whitespace-nowrap shrink-0 border-b-2 transition-colors ${
                  isActive
                    ? 'text-slate-900 border-blue-600'
                    : 'text-slate-500 border-transparent'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Active Workspace View */}
      <main className="flex-1">
        {activeTab === 'lab' && <RecognitionLab />}
        {activeTab === 'architecture' && <ArchitectureView />}
        {activeTab === 'notebook' && (
          <NotebookViewer
            onDownloadNotebook={handleDownloadNotebook}
            onDownloadRequirements={handleDownloadRequirements}
          />
        )}
        {activeTab === 'docs' && (
          <DocumentationView
            onDownloadReadme={handleDownloadReadme}
            onDownloadNotebook={handleDownloadNotebook}
          />
        )}
      </main>

      {/* Quiet Footer with Real File Downloads */}
      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-500">
          <div className="flex flex-wrap items-center gap-2">
            <span>Task 3: Handwritten Character Recognition</span>
            <span aria-hidden="true">·</span>
            <span>MNIST &amp; EMNIST</span>
            <span aria-hidden="true">·</span>
            <span>OpenCV + TensorFlow/Keras CNN &amp; CRNN</span>
          </div>

          <div className="flex items-center gap-4 font-mono">
            <button
              type="button"
              onClick={handleDownloadNotebook}
              className="hover:text-blue-700 transition-colors"
            >
              .ipynb
            </button>
            <button
              type="button"
              onClick={handleDownloadReadme}
              className="hover:text-blue-700 transition-colors"
            >
              README.md
            </button>
            <button
              type="button"
              onClick={handleDownloadRequirements}
              className="hover:text-blue-700 transition-colors"
            >
              requirements.txt
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
