import { useMemo, useState } from 'react';
import { Check, ChevronLeft, ChevronRight, Pencil, Plus, Search, Trash2, X } from 'lucide-react';
import { MAX_ROWS, type Dataset, type Example, type analyse } from './dataset';

const pageSize = 25;
type Props = {
  data: Dataset;
  stats: ReturnType<typeof analyse>;
  update: (rows: Example[]) => void;
  disabled: boolean;
  onEditing: (active: boolean) => void;
};

export default function ExamplesTable({ data, stats, update, disabled, onEditing }: Props) {
  const [search, setSearch] = useState('');
  const [label, setLabel] = useState('');
  const [mode, setMode] = useState('all');
  const [page, setPage] = useState(0);
  const [editing, setEditing] = useState<{ index: number; row: Example }>();
  const [removing, setRemoving] = useState<number>();
  const { rows, task } = data;
  const matches = useMemo(() => {
    const needle = search.toLowerCase().trim();
    return rows
      .map((_, i) => i)
      .filter((i) => {
        const r = rows[i];
        if (mode === 'missing' && !stats.missing.has(i)) return false;
        if (mode === 'duplicates' && !stats.duplicates.has(i)) return false;
        if (label && r.target.trim() !== label) return false;
        return (
          !needle ||
          r.input.toLowerCase().includes(needle) ||
          r.target.toLowerCase().includes(needle) ||
          r.context?.some((m) => m.content.toLowerCase().includes(needle))
        );
      });
  }, [rows, search, label, mode, stats]);
  const last = Math.max(0, Math.ceil(matches.length / pageSize) - 1);
  const shown = Math.min(page, last);
  const generation = task === 'text-generation';
  const input = generation ? 'Prompt' : task === 'image-classification' ? 'Image path' : 'Text';
  const target = generation ? 'Completion' : 'Label';
  function insert(index: number) {
    setRemoving(undefined);
    onEditing(true);
    setEditing({ index, row: rows[index] ?? { input: '', target: '' } });
  }

  return (
    <section className="ds-panel ds-table" aria-label="Dataset rows">
      <div className="ds-row">
        <h2>
          Examples <span>{rows.length.toLocaleString()}</span>
        </h2>
        <button
          disabled={disabled || !!editing || rows.length >= MAX_ROWS}
          className="ds-end"
          onClick={() => insert(rows.length)}
        >
          <Plus />
          Add row
        </button>
      </div>
      {editing && (
        <form
          className="ds-edit"
          onSubmit={(e) => {
            e.preventDefault();
            const next = rows.slice();
            next[editing.index] = editing.row;
            update(next);
            onEditing(false);
            setEditing(undefined);
            if (editing.index === rows.length) {
              setSearch('');
              setMode('all');
              setLabel('');
              setPage(Math.floor(rows.length / pageSize));
            }
          }}
        >
          <h3>{editing.index === rows.length ? 'New example' : 'Edit row ' + (editing.index + 1)}</h3>
          {editing.row.context?.map((m, i) => (
            <p key={i}>
              <b>{m.role}</b> {m.content}
            </p>
          ))}
          <label>
            {input}
            <textarea
              autoFocus
              rows={3}
              value={editing.row.input}
              onChange={(e) => setEditing({ ...editing, row: { ...editing.row, input: e.target.value } })}
            />
          </label>
          <label>
            {target}
            {generation ? (
              <textarea
                rows={3}
                value={editing.row.target}
                onChange={(e) =>
                  setEditing({ ...editing, row: { ...editing.row, target: e.target.value } })
                }
              />
            ) : (
              <input
                list="ds-labels"
                value={editing.row.target}
                onChange={(e) =>
                  setEditing({ ...editing, row: { ...editing.row, target: e.target.value } })
                }
              />
            )}
          </label>
          <datalist id="ds-labels">
            {stats.labels.slice(0, 100).map(([k]) => (
              <option key={k} value={k} />
            ))}
          </datalist>
          <div className="ds-row">
            <button className="ds-primary" type="submit" disabled={disabled}>
              <Check />
              Apply row
            </button>
            <button
              type="button"
              onClick={() => {
                onEditing(false);
                setEditing(undefined);
              }}
            >
              <X />
              Cancel
            </button>
          </div>
        </form>
      )}
      <div className="ds-row ds-filters">
        <label className="ds-search">
          <Search />
          <input
            placeholder="Search rows"
            aria-label="Search rows"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
          />
        </label>
        <select
          aria-label="Quality filter"
          value={mode}
          onChange={(e) => {
            setMode(e.target.value);
            setPage(0);
          }}
        >
          <option value="all">All rows</option>
          <option value="duplicates">Repeated · {stats.duplicates.size}</option>
          <option value="missing">Incomplete · {stats.missing.size}</option>
        </select>
        {!generation && (
          <select
            aria-label="Label filter"
            value={label}
            onChange={(e) => {
              setLabel(e.target.value);
              setPage(0);
            }}
          >
            <option value="">All labels</option>
            {stats.labels.slice(0, 100).map(([k]) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        )}
      </div>
      <table>
        <thead>
          <tr>
            <th scope="col">#</th>
            <th scope="col">{input}</th>
            <th scope="col">{target}</th>
            <th scope="col">Actions</th>
          </tr>
        </thead>
        <tbody>
          {matches.slice(shown * pageSize, (shown + 1) * pageSize).map((i) => {
            const row = rows[i];
            return (
              <tr key={i}>
                <th scope="row">{i + 1}</th>
                <td>
                  {!!row.context?.length && <small>+ {row.context.length} earlier messages</small>}
                  <div className="ds-clamp">{row.input || '—'}</div>
                  {stats.missing.has(i) && <small>Incomplete</small>}
                  {stats.duplicates.has(i) && <small>Repeated input</small>}
                </td>
                <td>
                  <div className={generation ? 'ds-clamp' : 'ds-label ds-clamp'}>{row.target || '—'}</div>
                </td>
                <td>
                  {removing === i ? (
                    <div className="ds-confirm">
                      <button
                        onClick={() => {
                          update(rows.filter((_, j) => i !== j));
                          setRemoving(undefined);
                          setLabel('');
                        }}
                        disabled={disabled}
                      >
                        Remove
                      </button>
                      <button onClick={() => setRemoving(undefined)}>Keep</button>
                    </div>
                  ) : (
                    <>
                      <button
                        disabled={disabled || !!editing}
                        onClick={() => {
                          insert(i);
                          document.querySelector('.ds-table')?.scrollIntoView({ block: 'start' });
                        }}
                        aria-label={'Edit row ' + (i + 1)}
                      >
                        <Pencil />
                      </button>
                      <button
                        disabled={disabled || !!editing}
                        onClick={() => setRemoving(i)}
                        aria-label={'Remove row ' + (i + 1)}
                      >
                        <Trash2 />
                      </button>
                    </>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {!matches.length && (
        <p>
          {rows.length
            ? 'No matching rows. Try a different filter.'
            : 'Add your first example or import a file.'}
        </p>
      )}
      <div className="ds-row">
        <p>
          {matches.length.toLocaleString()} matching · Page {shown + 1} of {last + 1}
        </p>
        <button
          aria-label="Previous page"
          className="ds-end"
          disabled={!shown}
          onClick={() => setPage(shown - 1)}
        >
          <ChevronLeft />
        </button>
        <button aria-label="Next page" disabled={shown >= last} onClick={() => setPage(shown + 1)}>
          <ChevronRight />
        </button>
      </div>
    </section>
  );
}
