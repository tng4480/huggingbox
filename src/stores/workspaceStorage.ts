import type { PersistStorage } from 'zustand/middleware';
import type { AppStore } from './appStore';

type Snapshot = Pick<AppStore, 'workspaceDrafts' | 'modelCache' | 'codeByModel' | 'runHistory'>;
type Stored = { state: Snapshot; version?: number };
let last: Snapshot | undefined;
let pending: { key: string; value: Stored } | undefined;
let timer: ReturnType<typeof setTimeout> | undefined;

export function serializeWorkspace({ state, version }: Stored, keepCache = true) {
  const workspaceDrafts = Object.fromEntries(
    Object.entries(state.workspaceDrafts).map(([id, draft]) => [
      id,
      id === 'lab' || id.startsWith('lab:')
        ? Object.fromEntries(Object.entries(draft).filter(([k]) => !k.startsWith('dataset')))
        : draft,
    ]),
  );
  // Cached Hub pages are replaceable. Code, draft inputs and history are user data.
  const modelCache = keepCache ? Object.fromEntries(Object.entries(state.modelCache).slice(-8)) : {};
  return JSON.stringify({ state: { ...state, modelCache, workspaceDrafts }, version });
}
export function flushWorkspace() {
  clearTimeout(timer);
  timer = undefined;
  if (!pending) return;
  const { key, value } = pending;
  try {
    try {
      localStorage.setItem(key, serializeWorkspace(value));
    } catch {
      localStorage.setItem(key, serializeWorkspace(value, false));
    }
    pending = undefined;
  } catch {
    last = undefined;
    if (typeof window.dispatchEvent === 'function') window.dispatchEvent(new Event('workspace-full'));
  }
}
if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('pagehide', flushWorkspace);
  window.addEventListener('blur', flushWorkspace);
}
export const workspaceStorage: PersistStorage<Snapshot> = {
  getItem(key) {
    if (pending?.key === key) return pending.value;
    try {
      return JSON.parse(localStorage.getItem(key) || 'null') as Stored | null;
    } catch {
      return null;
    }
  },
  setItem(key, value) {
    const s = value.state;
    if (
      last &&
      last.workspaceDrafts === s.workspaceDrafts &&
      last.modelCache === s.modelCache &&
      last.codeByModel === s.codeByModel &&
      last.runHistory === s.runHistory
    )
      return;
    last = s;
    pending = { key, value };
    if (!timer) timer = setTimeout(flushWorkspace, 250);
  },
  removeItem(key) {
    pending = undefined;
    last = undefined;
    localStorage.removeItem(key);
  },
};
