import { useCallback, useEffect, useMemo, useState } from 'react';
import { AtlasApi } from './api.ts';
import type { DocumentSummary } from './api.ts';
import { describeApiError } from './errors.ts';
import { AskPanel } from './components/AskPanel.tsx';
import { DocumentLibrary } from './components/DocumentLibrary.tsx';
import type { LibraryState } from './components/DocumentLibrary.tsx';
import { DocumentUpload } from './components/DocumentUpload.tsx';

export default function App() {
  const api = useMemo(() => new AtlasApi(), []);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [libraryState, setLibraryState] = useState<LibraryState>('loading');
  const [libraryError, setLibraryError] = useState<string | null>(null);

  const loadDocuments = useCallback(
    async (showLoading = true) => {
      if (showLoading) {
        setLibraryState('loading');
      }
      setLibraryError(null);
      try {
        setDocuments(await api.listDocuments());
        setLibraryState('ready');
      } catch (error) {
        setLibraryError(describeApiError(error));
        setLibraryState('error');
      }
    },
    [api],
  );

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  const upload = useCallback(
    (file: File) => api.uploadDocument(file),
    [api],
  );
  const ask = useCallback(
    (question: string) => api.ask(question),
    [api],
  );

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand-mark" aria-hidden="true">
          A
        </div>
        <div>
          <p className="eyebrow">Local knowledge platform</p>
          <h1>Atlas AI</h1>
          <p className="subtitle">
            Upload technical documentation, then ask questions with verifiable
            source quotes.
          </p>
        </div>
      </header>

      <main className="layout">
        <div className="column">
          <DocumentUpload
            upload={upload}
            onUploaded={() => {
              void loadDocuments(false);
            }}
          />
          <DocumentLibrary
            documents={documents}
            state={libraryState}
            error={libraryError}
            onRefresh={() => {
              void loadDocuments();
            }}
          />
        </div>
        <div className="column">
          <AskPanel ask={ask} />
        </div>
      </main>

      <footer className="app-footer">
        <p>
          Atlas AI answers only from indexed documents and shows the exact
          quotes used. It abstains when the evidence is insufficient.
        </p>
      </footer>
    </div>
  );
}
