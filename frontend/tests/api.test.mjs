import assert from 'node:assert/strict';
import test from 'node:test';
import { AtlasApi } from '../src/api.ts';
import { ApiError } from '../src/errors.ts';

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function fakeFetch(handler) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, init });
    return handler(url, init);
  };
  return { calls, fetchImpl };
}

const document = {
  document_id: 'doc-1',
  filename: 'guide.md',
  format: 'markdown',
  chunk_count: 3,
  status: 'indexed',
  created_at: '2026-11-25T12:00:00Z',
};

test('listDocuments calls the same-origin documents endpoint', async () => {
  const { calls, fetchImpl } = fakeFetch(() => jsonResponse([document]));
  const api = new AtlasApi({ fetchImpl });

  assert.deepEqual(await api.listDocuments(), [document]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/documents');
  assert.equal(calls[0].init.method, undefined);
  assert.equal(calls[0].init.headers.Accept, 'application/json');
});

test('uploadDocument sends multipart field "file"', async () => {
  const { calls, fetchImpl } = fakeFetch(() => jsonResponse(document, 201));
  const api = new AtlasApi({ fetchImpl });
  const file = new File(['# Smoke'], 'smoke.md', { type: 'text/markdown' });

  assert.deepEqual(await api.uploadDocument(file), document);
  const init = calls[0].init;
  assert.equal(calls[0].url, '/api/documents');
  assert.equal(init.method, 'POST');
  assert.equal(init.headers['Content-Type'], undefined);
  assert.ok(init.body instanceof FormData);

  const sent = init.body.get('file');
  assert.ok(sent instanceof File);
  assert.equal(sent.name, 'smoke.md');
  assert.equal(sent.type, 'text/markdown');
  assert.equal(await sent.text(), '# Smoke');
});

test('ask sends JSON and preserves citations including pages', async () => {
  const answer = {
    answer: 'Replica repair copies the missing ledger segment.',
    abstained: false,
    sources: [
      {
        document_id: 'doc-1',
        chunk_id: 'doc-1:0',
        filename: 'guide.md',
        quote: 'Replica repair copies the missing ledger segment.',
        page: 7,
      },
      {
        document_id: 'doc-2',
        chunk_id: 'doc-2:1',
        filename: 'notes.txt',
        quote: 'The ledger is append-only.',
      },
    ],
  };
  const { calls, fetchImpl } = fakeFetch(() => jsonResponse(answer));
  const api = new AtlasApi({ fetchImpl });

  assert.deepEqual(await api.ask('How does replica repair work?'), answer);
  const init = calls[0].init;
  assert.equal(calls[0].url, '/api/ask');
  assert.equal(init.method, 'POST');
  assert.equal(init.headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(init.body), {
    question: 'How does replica repair work?',
  });
});

test('ask preserves an abstention with no sources', async () => {
  const abstention = {
    answer: 'The indexed documents do not contain enough evidence.',
    abstained: true,
    sources: [],
  };
  const { fetchImpl } = fakeFetch(() => jsonResponse(abstention));
  const api = new AtlasApi({ fetchImpl });

  assert.deepEqual(await api.ask('What is undocumented?'), abstention);
});

test('HTTP failures surface the controlled backend detail', async () => {
  const { fetchImpl } = fakeFetch(() =>
    jsonResponse({ detail: 'File exceeds the 5242880 byte limit.' }, 413),
  );
  const api = new AtlasApi({ fetchImpl });
  const file = new File(['x'], 'large.txt', { type: 'text/plain' });

  await assert.rejects(api.uploadDocument(file), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 413);
    assert.equal(error.message, 'File exceeds the 5242880 byte limit.');
    return true;
  });
});

test('network failures become a friendly ApiError', async () => {
  const { fetchImpl } = fakeFetch(() => {
    throw new TypeError('fetch failed');
  });
  const api = new AtlasApi({ fetchImpl });

  await assert.rejects(api.listDocuments(), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 0);
    assert.match(error.message, /backend is running/);
    return true;
  });
});

test('unexpected response shapes are rejected', async () => {
  const { fetchImpl } = fakeFetch(() =>
    jsonResponse({ answer: 42, abstained: false, sources: [] }),
  );
  const api = new AtlasApi({ fetchImpl });

  await assert.rejects(api.ask('Anything?'), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.message, 'The server returned an unexpected response.');
    return true;
  });
});
