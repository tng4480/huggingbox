import type { Result } from './session';
import { readExamples } from './scoring';

export type Entry = {
  project: string;
  date: string;
  name: string;
  count: number;
  saved: number;
  bytes: number;
};
type Snapshot = Omit<Result, 'rows'>;
function openDatabase() {
  return new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open('huggingbox-arena', 1);
    req.onupgradeneeded = () => {
      const entries = req.result.createObjectStore('entries', {
        keyPath: ['project', 'date'],
      });
      entries.createIndex('project', 'project');
      req.result.createObjectStore('results');
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function transaction<T>(
  mode: IDBTransactionMode,
  run: (entries: IDBObjectStore, results: IDBObjectStore) => IDBRequest<T>,
) {
  const db = await openDatabase();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(['entries', 'results'], mode);
      tx.onabort = () =>
        reject(tx.error || Error('Comparison storage failed.'));
      try {
        const request = run(
          tx.objectStore('entries'),
          tx.objectStore('results'),
        );
        tx.oncomplete = () => resolve(request.result);
      } catch (error) {
        tx.abort();
        reject(error);
      }
    });
  } finally {
    db.close();
  }
}

export async function listHistory(project: string) {
  const entries = await transaction<Entry[]>('readonly', (meta) =>
    meta.index('project').getAll(project),
  );
  return entries.sort((a, b) => b.saved - a.saved);
}

export function snapshot(result: Result) {
  // setup.text contains prompts and references. Avoid persisting a second copy.
  const { rows: _, ...data } = result;
  return data;
}
export function restore(data: Snapshot): Result {
  const rows = readExamples(data.setup.text);
  const count = rows.length;
  if (
    !data.date ||
    data.flipped.length !== count ||
    data.outputs.a?.length !== count ||
    data.outputs.b?.length !== count
  )
    throw Error('Incomplete comparison. The saved copy was left unchanged.');
  return { ...data, rows };
}
export async function saveComparison(
  project: string,
  name: string,
  result: Result,
) {
  const data = snapshot(result);
  const bytes = new Blob([JSON.stringify(data)]).size;
  const entry: Entry = {
    project,
    name: name.trim() || 'Comparison',
    date: data.date,
    count: result.rows.length,
    saved: Date.now(),
    bytes,
  };
  await transaction('readwrite', (meta, results) => {
    results.put(data, [project, data.date]);
    return meta.put(entry);
  });
  return entry;
}
export async function loadComparison(project: string, date: string) {
  const data = await transaction<Snapshot | undefined>(
    'readonly',
    (_, results) => results.get([project, date]),
  );
  if (!data || data.date !== date)
    throw Error('This comparison is no longer available.');
  return restore(data);
}
export function deleteComparison(project: string, date: string) {
  return transaction('readwrite', (meta, results) => {
    results.delete([project, date]);
    return meta.delete([project, date]);
  });
}
