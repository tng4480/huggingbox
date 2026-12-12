import { useState, useEffect } from 'react';
import { History as Clock, Save, Trash2 } from 'lucide-react';
import {
  type Entry,
  listHistory,
  saveComparison,
  loadComparison,
  deleteComparison,
} from './comparisons';
import { useArena, update, type Result } from './session';

export default function History({
  project,
  result,
}: {
  project: string;
  result?: Result;
}) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState('');
  const [message, setMessage] = useState('');
  const [action, setAction] = useState<'load' | 'remove'>();
  const [name, setName] = useState('');
  const [consent, setConsent] = useState(false);
  useEffect(() => {
    let live = true;
    setBusy(true);
    void listHistory(project)
      .then((list) => {
        if (!live) return;
        setEntries(list);
        const current = list.find((e) => e.date === result?.date);
        setSelected(current?.date ?? list[0]?.date ?? '');
        setName(current?.name ?? '');
      })
      .catch((e) => {
        if (live) setMessage(String(e));
      })
      .finally(() => {
        if (live) setBusy(false);
      });
    return () => {
      live = false;
    };
  }, [project, result?.date]);
  const row = entries.find((e) => e.date === selected);
  const exists = entries.some((e) => e.date === result?.date);
  async function run(kind: 'save' | 'load' | 'remove') {
    setBusy(true);
    setMessage('');
    try {
      if (kind === 'save' && result && consent) {
        const entry = await saveComparison(project, name, result);
        setEntries((list) => [
          entry,
          ...list.filter((e) => e.date !== entry.date),
        ]);
        setSelected(entry.date);
        setConsent(false);
        setMessage('Saved locally. Save again after changing your votes.');
      } else if (kind === 'remove' && row) {
        await deleteComparison(project, row.date);
        const remaining = entries.filter((e) => e.date !== row.date);
        setEntries(remaining);
        setSelected(remaining[0]?.date ?? '');
        setMessage('Deleted the saved copy. The current screen is unchanged.');
      } else if (kind === 'load' && row) {
        const restored = await loadComparison(project, row.date);
        if (useArena.getState()[project]?.active)
          throw Error('Stop the active comparison before loading results.');
        update(project, {
          draft: restored.setup,
          result: restored,
          review: true,
          error: '',
        });
        setConsent(false);
        setMessage('Comparison loaded.');
      }
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
      setAction(undefined);
    }
  }
  return (
    <details className="ar-history">
      <summary>
        <Clock /> {result ? 'Save or load' : 'Saved comparisons'} ·{' '}
        {entries.length}
      </summary>
      <fieldset className="ar-panel" disabled={busy}>
        {result && (
          <>
            <div className="ar-line">
              <input
                aria-label="Comparison name"
                maxLength={100}
                placeholder="Comparison name"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
              <button disabled={!consent} onClick={() => void run('save')}>
                <Save />
                {exists ? 'Update saved copy' : 'Save comparison'}
              </button>
            </div>
            <label className="ar-check">
              <input
                type="checkbox"
                checked={consent}
                onChange={(e) => setConsent(e.target.checked)}
              />
              Store raw inputs, references, model paths, instructions, answers
              and votes on this device.
            </label>
          </>
        )}
        {row ? (
          <div className="ar-line">
            <select
              aria-label="Saved comparison"
              value={selected}
              onChange={(e) => {
                setSelected(e.target.value);
                setAction(undefined);
                setMessage('');
              }}
            >
              {entries.map((entry) => (
                <option key={entry.date} value={entry.date}>
                  {entry.name} · {entry.count} inputs ·{' '}
                  {new Date(entry.saved).toLocaleString()} ·{' '}
                  {Math.ceil(entry.bytes / 1024)} KB
                </option>
              ))}
            </select>
            <button onClick={() => setAction('load')}>Load</button>
            <button onClick={() => setAction('remove')}>
              <Trash2 />
              Delete
            </button>
          </div>
        ) : (
          <p>No saved comparisons in this project.</p>
        )}
        {row && action && (
          <div className="ar-line">
            <p>
              {action === 'remove'
                ? 'Delete this saved comparison permanently?'
                : 'Replace the current setup and results? Unsaved changes will be lost.'}
            </p>
            <button onClick={() => void run(action)}>
              {action === 'remove' ? 'Delete saved copy' : 'Load saved copy'}
            </button>
            <button onClick={() => setAction(undefined)}>Cancel</button>
          </div>
        )}
        {message && <p role="status">{message}</p>}
      </fieldset>
    </details>
  );
}
