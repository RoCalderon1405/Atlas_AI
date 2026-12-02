import type { AnswerResponse } from '../api.ts';

interface AnswerViewProps {
  result: AnswerResponse;
}

export function AnswerView({ result }: AnswerViewProps) {
  return (
    <article className="answer-card" aria-labelledby="answer-heading">
      <h3 id="answer-heading">
        {result.abstained ? 'No confirmed answer' : 'Answer'}
      </h3>

      {result.abstained && (
        <p className="hint">
          The indexed documents do not contain enough evidence for a supported
          answer.
        </p>
      )}

      <p className="answer-text">{result.answer}</p>

      <section className="sources" aria-labelledby="sources-heading">
        <h4 id="sources-heading">Sources</h4>
        {result.sources.length === 0 ? (
          <p className="hint">No verified source quotes were returned.</p>
        ) : (
          <ol className="source-list">
            {result.sources.map((source, index) => (
              <li
                key={`${source.document_id}:${source.chunk_id}`}
                className="source-item"
              >
                <div className="source-heading">
                  <span className="source-label">Source {index + 1}</span>
                  <span className="source-filename">{source.filename}</span>
                  {source.page !== undefined && (
                    <span className="badge">Page {source.page}</span>
                  )}
                </div>
                <blockquote className="source-quote">
                  {source.quote}
                </blockquote>
              </li>
            ))}
          </ol>
        )}
      </section>
    </article>
  );
}
