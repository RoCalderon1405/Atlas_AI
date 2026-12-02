import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { AnswerResponse } from '../api.ts';
import { describeApiError } from '../errors.ts';
import { AnswerView } from './AnswerView.tsx';
import { StatusNotice } from './StatusNotice.tsx';

interface AskPanelProps {
  ask: (question: string) => Promise<AnswerResponse>;
}

export function AskPanel({ ask }: AskPanelProps) {
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const [question, setQuestion] = useState('');
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<AnswerResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fieldError, setFieldError] = useState<string | null>(null);

  useEffect(() => {
    if (result !== null || error !== null) {
      resultRef.current?.focus();
    }
  }, [result, error]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = question.trim();

    if (trimmed === '') {
      setFieldError('Enter a question to ask.');
      inputRef.current?.focus();
      return;
    }

    setFieldError(null);
    setError(null);
    setResult(null);
    setPending(true);
    try {
      setResult(await ask(trimmed));
    } catch (askError) {
      setError(describeApiError(askError));
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="panel ask-panel" aria-labelledby="ask-heading">
      <div className="panel-heading">
        <h2 id="ask-heading">Ask your documents</h2>
        <p className="panel-copy">
          Answers are assembled only from verified quotes in indexed sources.
        </p>
      </div>

      <form className="stack" onSubmit={handleSubmit} aria-busy={pending}>
        <div className="field">
          <label htmlFor="question">Question</label>
          <textarea
            ref={inputRef}
            id="question"
            name="question"
            rows={4}
            value={question}
            placeholder="How does replica repair work?"
            aria-describedby={
              fieldError === null ? 'question-hint' : 'question-hint question-error'
            }
            aria-invalid={fieldError !== null}
            disabled={pending}
            onChange={(event) => {
              setQuestion(event.target.value);
              setFieldError(null);
            }}
          />
          <p id="question-hint" className="hint">
            Ask about APIs, frameworks, or architecture documented in your
            library.
          </p>
          {fieldError !== null && (
            <p id="question-error" className="field-error" role="alert">
              {fieldError}
            </p>
          )}
        </div>

        <button className="button primary" type="submit" disabled={pending}>
          {pending ? 'Searching sources…' : 'Ask question'}
        </button>
      </form>

      {pending && (
        <StatusNotice tone="info">
          Retrieving relevant chunks and composing an extractive answer.
        </StatusNotice>
      )}

      <div
        ref={resultRef}
        className="result-region"
        tabIndex={-1}
        aria-live="polite"
      >
        {error !== null && <StatusNotice tone="error">{error}</StatusNotice>}
        {result !== null && <AnswerView result={result} />}
      </div>
    </section>
  );
}
