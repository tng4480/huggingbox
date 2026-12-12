import type { Session } from './session';

interface Snapshot {
  id: string;
  projectId: string;
  name: string;
  created: number;
}
const database = 'huggingbox-playground-v1';
const stores = ['sessions', 'metadata'];

async function transaction<T>(mode: IDBTransactionMode, action: (tx: IDBTransaction) => IDBRequest<T>) {
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(database, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('metadata', { keyPath: 'id' }).createIndex('projectId', 'projectId');
      request.result.createObjectStore('sessions');
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(stores, mode);
      tx.onabort = () => reject(tx.error || new Error('Session storage is unavailable.'));
      const request = action(tx);
      tx.oncomplete = () => resolve(request.result);
    });
  } finally {
    db.close();
  }
}

export async function listSnapshots(projectId: string): Promise<Snapshot[]> {
  const items = await transaction<Snapshot[]>('readonly', (tx) =>
    tx.objectStore('metadata').index('projectId').getAll(projectId),
  );
  return items.sort((a, b) => b.created - a.created);
}
export async function saveSnapshot(projectId: string, name: string, value: Session) {
  const id = projectId + ':' + crypto.randomUUID();
  await transaction('readwrite', (tx) => {
    tx.objectStore('metadata').add({ id, projectId, name, created: Date.now() });
    return tx.objectStore('sessions').add(value, id);
  });
  return id;
}
export async function removeSnapshot(id: string) {
  await transaction('readwrite', (tx) => {
    tx.objectStore('metadata').delete(id);
    return tx.objectStore('sessions').delete(id);
  });
}
export async function loadSnapshot(id: string) {
  const session = await transaction<Session | undefined>('readonly', (tx) =>
    tx.objectStore('sessions').get(id),
  );
  if (!session) throw new Error('Saved session no longer exists.');
  return session;
}
