import { useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { DocumentSummary } from '../api.ts';
import { describeApiError } from '../errors.ts';
import { StatusNotice } from './StatusNotice.tsx';

interface DocumentUploadProps {
  upload: (file: File) => Promise<DocumentSummary>;
  onUploaded: () => void;
}

interface Notice {
  tone: 'success' | 'error';
  text: string;
}

export function DocumentUpload({ upload, onUploaded }: DocumentUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [pending, setPending] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (file === null) {
      setNotice({
        tone: 'error',
        text: 'Choose a PDF, Markdown, or TXT file first.',
      });
      inputRef.current?.focus();
      return;
    }

    setPending(true);
    setNotice(null);
    try {
      const summary = await upload(file);
      setNotice({
        tone: 'success',
        text: `Indexed ${summary.filename} (${summary.chunk_count} ${
          summary.chunk_count === 1 ? 'chunk' : 'chunks'
        }).`,
      });
      setFile(null);
      if (inputRef.current !== null) {
        inputRef.current.value = '';
      }
      onUploaded();
    } catch (error) {
      setNotice({ tone: 'error', text: describeApiError(error) });
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="panel" aria-labelledby="upload-heading">
      <div className="panel-heading">
        <h2 id="upload-heading">Upload documentation</h2>
        <p className="panel-copy">
          Add a text-based PDF, Markdown, or UTF-8 TXT file to the local index.
        </p>
      </div>

      <form className="stack" onSubmit={handleSubmit} aria-busy={pending}>
        <div className="field">
          <label htmlFor="document-file">Document file</label>
          <input
            ref={inputRef}
            id="document-file"
            name="file"
            type="file"
            accept=".pdf,.md,.markdown,.txt,application/pdf,text/markdown,text/plain"
            aria-describedby="upload-hint"
            disabled={pending}
            onChange={(event) => {
              setFile(event.target.files?.[0] ?? null);
              setNotice(null);
            }}
          />
          <p id="upload-hint" className="hint">
            Supported formats: text-based PDF (no OCR), Markdown, and TXT.
          </p>
          {file !== null && <p className="selected-file">{file.name}</p>}
        </div>

        <button className="button primary" type="submit" disabled={pending}>
          {pending ? 'Uploading and indexing…' : 'Upload and index'}
        </button>
      </form>

      {pending && (
        <StatusNotice tone="info">
          Extracting text, creating embeddings, and indexing the document.
        </StatusNotice>
      )}
      {notice !== null && (
        <StatusNotice tone={notice.tone}>{notice.text}</StatusNotice>
      )}
    </section>
  );
}
