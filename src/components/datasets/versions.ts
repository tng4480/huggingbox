import { mapSource, MAX_BYTES, parseSource, serialize, type Dataset, type Task } from './dataset';

export type Version = {
  project: string;
  hash: string;
  name: string;
  task: Task;
  count: number;
  bytes: number;
  saved: number;
};

function database() {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('huggingbox-dataset-versions', 1);
    request.onupgradeneeded = () => {
      const metadata = request.result.createObjectStore('versions', { keyPath: ['project', 'hash'] });
      metadata.createIndex('project', 'project');
      metadata.createIndex('hash', 'hash');
      request.result.createObjectStore('content');
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

// Resolve only on transaction commit, including quota errors on the final write.
async function transact<T>(
  mode: IDBTransactionMode,
  action: (meta: IDBObjectStore, data: IDBObjectStore, result: (value: T) => void) => void,
) {
  const db = await database();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(['versions', 'content'], mode);
      let result: T;
      tx.oncomplete = () => resolve(result);
      tx.onabort = () => reject(tx.error ?? Error('Dataset storage failed.'));
      action(tx.objectStore('versions'), tx.objectStore('content'), (v) => {
        result = v;
      });
    });
  } finally {
    db.close();
  }
}

export function listVersions(project: string) {
  return transact<Version[]>('readonly', (meta, _, done) => {
    const req = meta.index('project').getAll(project);
    req.onsuccess = () => done(req.result.sort((a, b) => b.saved - a.saved));
  });
}

export async function fingerprint(text: string) {
  const bytes = new TextEncoder().encode(text);
  if (bytes.length > MAX_BYTES) throw Error('Mapped JSONL exceeds 8 MB. Reduce the dataset and retry.');
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return {
    bytes: bytes.length,
    hash: Array.from(new Uint8Array(digest), (v) => v.toString(16).padStart(2, '0')).join(''),
  };
}

export async function saveVersion(project: string, dataset: Dataset) {
  const { task, rows, name } = dataset;
  const text = serialize(task, rows);
  const { hash, bytes } = await fingerprint(text);
  const version: Version = { project, hash, bytes, name, task, count: rows.length, saved: Date.now() };
  return transact<Version>('readwrite', (meta, content, done) => {
    const existing = meta.get([project, hash]);
    existing.onsuccess = () => {
      if (existing.result) return done(existing.result);
      meta.add(version);
      const check = content.getKey(hash);
      check.onsuccess = () => {
        if (!check.result) content.add(text, hash);
      };
      done(version);
    };
  });
}

export async function readVersion(v: Version): Promise<Dataset> {
  const text = await transact<string>('readonly', (_, content, done) => {
    const req = content.get(v.hash);
    req.onsuccess = () => done(req.result);
  });
  if (!text || (await fingerprint(text)).hash !== v.hash)
    throw Error('The stored version is missing or damaged.');
  const source = parseSource(text);
  return { task: v.task, name: v.name, rows: mapSource({ ...source, task: v.task }) };
}

export function removeVersion(v: Version) {
  return transact<void>('readwrite', (meta, content) => {
    meta.delete([v.project, v.hash]);
    const refs = meta.index('hash').count(v.hash);
    refs.onsuccess = () => {
      if (!refs.result) content.delete(v.hash);
    };
  });
}
