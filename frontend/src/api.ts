import { ApiError } from './errors.ts';

export interface DocumentSummary {
  document_id: string;
  filename: string;
  format: string;
  chunk_count: number;
  status: string;
  created_at: string;
}

export interface AnswerSource {
  document_id: string;
  chunk_id: string;
  filename: string;
  quote: string;
  page?: number;
}

export interface AnswerResponse {
  answer: string;
  abstained: boolean;
  sources: AnswerSource[];
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

type Parser<T> = (value: unknown) => T | null;

interface ApiOptions {
  baseUrl?: string;
  fetchImpl?: FetchLike;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isDocumentSummary(value: unknown): value is DocumentSummary {
  if (!isRecord(value)) {
    return false;
  }
  return (
    typeof value.document_id === 'string' &&
    typeof value.filename === 'string' &&
    typeof value.format === 'string' &&
    typeof value.chunk_count === 'number' &&
    typeof value.status === 'string' &&
    typeof value.created_at === 'string'
  );
}

function isAnswerSource(value: unknown): value is AnswerSource {
  if (!isRecord(value)) {
    return false;
  }
  return (
    typeof value.document_id === 'string' &&
    typeof value.chunk_id === 'string' &&
    typeof value.filename === 'string' &&
    typeof value.quote === 'string' &&
    (value.page === undefined || typeof value.page === 'number')
  );
}

function parseDocumentList(value: unknown): DocumentSummary[] | null {
  if (!Array.isArray(value) || !value.every(isDocumentSummary)) {
    return null;
  }
  return value;
}

function parseAnswer(value: unknown): AnswerResponse | null {
  if (!isRecord(value)) {
    return null;
  }
  const { answer, abstained, sources } = value;
  if (
    typeof answer !== 'string' ||
    typeof abstained !== 'boolean' ||
    !Array.isArray(sources) ||
    !sources.every(isAnswerSource)
  ) {
    return null;
  }
  return { answer, abstained, sources: sources as AnswerSource[] };
}

export class AtlasApi {
  readonly #baseUrl: string;
  readonly #fetch: FetchLike;

  constructor(options: ApiOptions = {}) {
    this.#baseUrl = options.baseUrl ?? '/api';
    this.#fetch = options.fetchImpl ?? ((input, init) => fetch(input, init));
  }

  async listDocuments(): Promise<DocumentSummary[]> {
    const response = await this.#send('/documents', {
      headers: { Accept: 'application/json' },
    });
    return this.#read(response, parseDocumentList);
  }

  async uploadDocument(file: File): Promise<DocumentSummary> {
    const form = new FormData();
    form.append('file', file);
    const response = await this.#send('/documents', {
      method: 'POST',
      headers: { Accept: 'application/json' },
      body: form,
    });
    return this.#read(response, (value) =>
      isDocumentSummary(value) ? value : null,
    );
  }

  async ask(question: string): Promise<AnswerResponse> {
    const response = await this.#send('/ask', {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ question }),
    });
    return this.#read(response, parseAnswer);
  }

  async #send(path: string, init?: RequestInit): Promise<Response> {
    try {
      return await this.#fetch(`${this.#baseUrl}${path}`, init);
    } catch {
      throw new ApiError(
        0,
        'Could not reach the Atlas AI server. Check that the backend is running and try again.',
      );
    }
  }

  async #read<T>(response: Response, parse: Parser<T>): Promise<T> {
    if (!response.ok) {
      throw await this.#httpError(response);
    }

    let body: unknown;
    try {
      body = await response.json();
    } catch {
      throw new ApiError(
        response.status,
        'The server returned an unreadable response.',
      );
    }

    const parsed = parse(body);
    if (parsed === null) {
      throw new ApiError(
        response.status,
        'The server returned an unexpected response.',
      );
    }
    return parsed;
  }

  async #httpError(response: Response): Promise<ApiError> {
    let detail = '';
    try {
      const body: unknown = await response.json();
      if (isRecord(body) && typeof body.detail === 'string') {
        detail = body.detail.trim();
      }
    } catch {
      detail = '';
    }
    return new ApiError(
      response.status,
      detail || `The request failed with HTTP ${response.status}.`,
    );
  }
}
