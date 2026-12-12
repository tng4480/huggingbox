import { memo, useEffect, useState } from 'react';
import { isTauri } from '@tauri-apps/api/core';
import { Download, Plus, Save, Trash2 } from 'lucide-react';
import { confirmDialog } from '../../services/dialogs';
import { exportText } from '../../services/exportFile';
import { editSession, getPlayground, updateWorkspace } from './jobs';
import { listSnapshots, loadSnapshot, saveSnapshot, removeSnapshot } from './snapshots';
import type { Session } from './session';

export function hasContent(s: Session) {
  return !!(s.turns.length || s.generated.length || s.batch || s.prompt);
}
export async function confirmAction(message: string) {
  return isTauri() ? confirmDialog(message) : window.confirm(message);
}
function SessionBar({ id, busy }: { id: string; busy: boolean }) {
  const [items, setItems] = useState<Awaited<ReturnType<typeof listSnapshots>>>([]);
  const [selected, select] = useState('');
  const [working, setWorking] = useState(false);
  const [revision, refresh] = useState(0);
  const [name, setName] = useState('');
  useEffect(() => {
    let live = true;
    void listSnapshots(id)
      .then((rows) => {
        if (live) setItems(rows);
      })
      .catch(() => {
        if (live)
          updateWorkspace(id, { error: 'Local session storage unavailable. Use Export to keep your work.' });
      });
    return () => {
      live = false;
    };
  }, [id, revision]);

  async function act(action: 'save' | 'load' | 'remove' | 'new' | 'export') {
    if (busy || working) return;
    setWorking(true);
    const { session } = getPlayground(id);
    try {
      if (action === 'save') {
        if (!name.trim()) return;
        select(await saveSnapshot(id, name.trim(), session));
        setName('');
        refresh((n) => n + 1);
        updateWorkspace(id, { note: 'Session saved in this project.', error: undefined });
      } else if (action === 'export') {
        await exportText('playground-session.json', JSON.stringify({ schema: 1, ...session }, null, 2));
      } else if (action === 'remove') {
        if (
          !(await confirmAction(
            'Delete this saved session from the project? The open conversation stays in place.',
          ))
        )
          return;
        await removeSnapshot(selected);
        select('');
        refresh((n) => n + 1);
      } else {
        if (
          hasContent(session) &&
          !(await confirmAction(
            'Replace the open conversation and batch? Only saved sessions can be restored.',
          ))
        )
          return;
        if (action === 'load') editSession(id, await loadSnapshot(selected));
        else {
          editSession(id, { prompt: '', batch: '', turns: [], generated: [] });
          select('');
        }
      }
    } catch (error) {
      updateWorkspace(id, { error: String(error) });
    } finally {
      setWorking(false);
    }
  }
  return (
    <div className="pg-actions">
      <button type="button" disabled={busy || working} onClick={() => void act('new')}>
        <Plus />
        New
      </button>
      <details>
        <summary>
          <Save />
          Sessions{items.length ? ' (' + items.length + ')' : ''}
        </summary>
        <fieldset className="pg-snapshots" disabled={busy || working}>
          <label>
            Save a local copy
            <input
              value={name}
              maxLength={100}
              placeholder="Session name"
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  void act('save');
                }
              }}
            />
          </label>
          <button type="button" disabled={!name.trim()} onClick={() => void act('save')}>
            <Save />
            Save session
          </button>
          {items.length > 0 && (
            <>
              <label>
                Saved in this project
                <select value={selected} onChange={(e) => select(e.target.value)}>
                  <option value="">Choose a session</option>
                  {items.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · {new Date(item.created).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
              <div className="pg-line">
                <button type="button" disabled={!selected} onClick={() => void act('load')}>
                  Restore
                </button>
                <button type="button" disabled={!selected} onClick={() => void act('remove')}>
                  <Trash2 />
                  Delete
                </button>
              </div>
            </>
          )}
        </fieldset>
      </details>
      <button
        type="button"
        disabled={busy || working}
        onClick={() => void act('export')}
        title="Export session JSON including prompts and local paths"
      >
        <Download />
        Export
      </button>
    </div>
  );
}

export default memo(SessionBar);
