import type { DocumentSummary } from '../api.ts';
import { StatusNotice } from './StatusNotice.tsx';

export type LibraryState = 'loading' | 'ready' | 'error';

interface DocumentLibraryProps {
  documents: DocumentSummary[];
  state: LibraryState;
  error: string | null;
  onRefresh: () => void;
}

function formatCreatedAt(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date);
}

export function DocumentLibrary({
  documents,
  state,
  error,
  onRefresh,
}: DocumentLibraryProps) {
  const isEmpty = state === 'ready' && documents.length === 0;

  return (
    <section className="panel" aria-labelledby="library-heading">
      <div className="panel-heading panel-heading-row">
        <div>
          <h2 id="library-heading">Document library</h2>
          <p className="panel-copy">
            {documents.length === 0
              ? 'Indexed documents will appear here.'
              : `${documents.length} indexed ${
                  documents.length === 1 ? 'document' : 'documents'
                }.`}
          </p>
        </div>
        <button
          className="button secondary"
          type="button"
          onClick={onRefresh}
          disabled={state === 'loading'}
        >
          {state === 'loading' ? 'Refreshing…' : 'Refresh'}
        </button>
      </div>

      {state === 'loading' && documents.length === 0 && (
        <StatusNotice tone="info">Loading indexed documents…</StatusNotice>
      )}

      {state === 'error' && (
        <StatusNotice tone="error">
          {error ?? 'The document library could not be loaded.'}
        </StatusNotice>
      )}

      {isEmpty && (
        <div className="empty-state">
          <p>No documents yet.</p>
          <p className="hint">
            Upload a PDF, Markdown, or TXT file to start asking questions.
          </p>
        </div>
      )}

      {documents.length > 0 && (
        <ul className="document-list" aria-busy={state === 'loading'}>
          {documents.map((document) => (
            <li key={document.document_id} className="document-item">
              <div className="document-title-row">
                <span className="document-name">{document.filename}</span>
                <span className="badge">{document.format.toUpperCase()}</span>
              </div>
              <p className="document-meta">
                {document.chunk_count}{' '}
                {document.chunk_count === 1 ? 'chunk' : 'chunks'} · Indexed{' '}
                <time dateTime={document.created_at}>
                  {formatCreatedAt(document.created_at)}
                </time>
              </p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
