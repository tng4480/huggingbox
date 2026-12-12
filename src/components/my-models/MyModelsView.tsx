import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { isTauri } from '@tauri-apps/api/core';
import { revealItemInDir } from '@tauri-apps/plugin-opener';
import {
  ArrowUpRight,
  Box,
  CirclePlay,
  Database,
  FolderOpen,
  HardDrive,
  Layers,
  PackageOpen,
  Pin,
  PinOff,
  RefreshCw,
  Search,
  Trash2,
} from 'lucide-react';
import { useAppStore } from '../../stores/appStore';
import { openStudio, useStudio } from '../../stores/studio';
import { confirmDialog } from '../../services/dialogs';
import { deleteDownloadedModel } from '../../services/modelStorage';
import { formatBytes, libraryEntries, scanStorage, type Report, type Cache } from './inventory';
import { readWinners, unpinWinner, type Winner } from './winners';
import StoragePanel from './StoragePanel';
import './library.css';

const filters = ['All', 'Downloads', 'Trained', 'Pinned'] as const;

export default function MyModelsView() {
  const navigateToModel = useAppStore((s) => s.navigateToModel);
  const storagePath = useAppStore((s) => s.settings.modelStoragePath);
  const project = useStudio((s) => s.projectId);
  const running = useAppStore((s) => Boolean(s.activeJobId || s.labJobLabel));
  const [report, setReport] = useState<Report | null>(null);
  const [winners, setWinners] = useState<Winner[]>([]);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [verified, setVerified] = useState(false);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<(typeof filters)[number]>('All');
  const [sort, setSort] = useState('latest');
  const [limit, setLimit] = useState(40);
  const requestId = useRef(0);
  const refresh = useCallback(
    async (verify = false) => {
      const id = ++requestId.current;
      setError('');
      setVerified(false);
      if (!isTauri()) return;
      setStatus(verify ? 'Checking duplicate files…' : 'Reading storage…');
      try {
        const next = await scanStorage(storagePath, verify);
        if (requestId.current !== id) return;
        setReport(next);
        setVerified(verify);
        useAppStore.getState().setDownloadedModels(
          next.models.map((m) => ({
            id: m.id,
            name: m.id,
            sizeBytes: m.bytes,
            lastUsed: String(m.prepared),
            pipeline_tag: m.pipeline,
            storagePath: m.path,
          })),
        );
      } catch (e) {
        if (requestId.current === id) setError('Could not read model storage. ' + String(e));
      } finally {
        if (requestId.current === id) setStatus('');
      }
    },
    [storagePath],
  );

  useEffect(() => {
    setReport(null);
    void refresh();
    return () => {
      requestId.current++;
    };
  }, [refresh]);
  useEffect(() => {
    try {
      setWinners(readWinners());
    } catch (e) {
      setWinners([]);
      setError(String(e));
    }
  }, [project]);

  async function remove(cache: Cache) {
    try {
      const confirmed = await confirmDialog(
        'Remove ' +
          formatBytes(cache.bytes) +
          ' of cached weights for ' +
          cache.id +
          '?\n\nYou will need to download them again to run the model. Scripts, Lab runs and results stay on disk. Saved presets may stop working until you download it again.',
        { title: 'Remove cached weights?', okLabel: 'Remove weights', cancelLabel: 'Keep weights' },
      );
      if (!confirmed) return;
      setStatus('Removing cached weights…');
      await deleteDownloadedModel(cache.id, storagePath);
      await refresh();
    } catch (e) {
      setStatus('');
      setError('Could not remove cached weights. ' + String(e));
    }
  }

  const entries = useMemo(() => libraryEntries(report, winners), [report, winners]);
  const shown = useMemo(() => {
    const term = query.trim().toLocaleLowerCase();
    return entries
      .filter(
        (row) =>
          (filter === 'All' || filter === row.kind) &&
          [row.name, row.detail, row.path].join(' ').toLocaleLowerCase().includes(term),
      )
      .sort((a, b) =>
        sort === 'size'
          ? (b.bytes ?? 0) - (a.bytes ?? 0)
          : sort === 'name'
            ? a.name.localeCompare(b.name)
            : b.date - a.date,
      );
  }, [entries, filter, query, sort]);
  useEffect(() => {
    setLimit(40);
  }, [filter, query, sort]);

  const busy = Boolean(status);
  return (
    <div className="hb-library">
      <div className="hb-library-content">
        <header>
          <div>
            <h1>Model library</h1>
            <p>Local downloads and trained models across projects. Pins belong to this project.</p>
          </div>
          <div className="hb-library-actions">
            {isTauri() && (
              <button disabled={busy} onClick={() => void refresh()}>
                <RefreshCw />
                Refresh
              </button>
            )}
            <button className="hb-library-cta" onClick={() => openStudio('browse')}>
              <Search />
              Browse models
            </button>
          </div>
        </header>
        <div role="status">{status}</div>
        {error && <p role="alert">{error}</p>}
        {!isTauri() && (
          <p className="hb-library-note">Open the desktop app to see model files and disk usage.</p>
        )}
        {report && (
          <>
            <div className="hb-library-stats">
              <div>
                <HardDrive />
                <span>
                  Combined size
                  <strong>{formatBytes(report.cacheBytes + report.labBytes - report.linkedBytes)}</strong>
                </span>
              </div>
              <div>
                <Database />
                <span>
                  Cached weights<strong>{formatBytes(report.cacheBytes)}</strong>
                </span>
              </div>
              <div>
                <Layers />
                <span>
                  Lab runs<strong>{formatBytes(report.labBytes)}</strong>
                </span>
              </div>
            </div>
            <StoragePanel
              report={report}
              verified={verified}
              busy={busy || running}
              verify={() => void refresh(true)}
              error={setError}
            />
          </>
        )}
        <div className="hb-library-tools">
          <div className="hb-library-tabs" role="group" aria-label="Show models">
            {filters.map((f) => (
              <button key={f} aria-pressed={filter === f} onClick={() => setFilter(f)}>
                {f} <span>{f === 'All' ? entries.length : entries.filter((r) => r.kind === f).length}</span>
              </button>
            ))}
          </div>
          <div className="hb-library-actions">
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search library"
              placeholder="Find a model or run"
            />
            <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort library">
              <option value="latest">Newest</option>
              <option value="size">Largest</option>
              <option value="name">Name</option>
            </select>
          </div>
        </div>
        {!shown.length && !busy && (
          <div className="hb-library-empty">
            <PackageOpen />
            <h2>
              {query
                ? 'No matches'
                : filter === 'Pinned'
                  ? 'No winners pinned yet'
                  : filter === 'Trained'
                    ? 'No trained models yet'
                    : 'No downloads yet'}
            </h2>
            {query ? (
              <button onClick={() => setQuery('')}>Clear search</button>
            ) : filter === 'Pinned' ? (
              <button onClick={() => openStudio('arena')}>
                Compare in Arena
                <ArrowUpRight />
              </button>
            ) : (
              <button onClick={() => openStudio('lab')}>
                Start training
                <ArrowUpRight />
              </button>
            )}
          </div>
        )}
        <ul>
          {shown
            .slice(0, limit)
            .map(({ key, name, detail, kind, path, bytes, date, cache, winner, preset, missing }) => {
              const protectedRun = Boolean(cache?.dependencies.length);
              return (
                <li key={key}>
                  <div className="hb-library-row">
                    <div className="hb-library-icon">{cache ? <Box /> : winner ? <Pin /> : <Layers />}</div>
                    <div className="hb-library-name">
                      <h2>{name}</h2>
                      <p>{detail}</p>
                      {missing && <p role="alert">Missing model or checkpoint files</p>}
                      {protectedRun && (
                        <p>Used by {cache?.dependencies.length} Lab run(s) · weights protected</p>
                      )}
                    </div>
                    <div className="hb-library-size">
                      <strong>{bytes === undefined ? 'Pin' : formatBytes(bytes)}</strong>
                      <p>{date > 0 ? new Date(date).toLocaleDateString() : kind}</p>
                    </div>
                    <div className="hb-library-actions">
                      {cache && <button onClick={() => navigateToModel(cache.id)}>Workspace</button>}
                      {preset && !missing && (
                        <>
                          <button onClick={() => openStudio('arena', preset)}>Compare</button>
                          <button
                            className="hb-library-open"
                            onClick={() => openStudio('playground', preset)}
                          >
                            <CirclePlay />
                            Try
                          </button>
                        </>
                      )}
                      {path && (
                        <button
                          title="Reveal folder"
                          aria-label={'Reveal ' + name}
                          onClick={() => void revealItemInDir(path).catch((e) => setError(String(e)))}
                        >
                          <FolderOpen />
                        </button>
                      )}
                    </div>
                  </div>
                  <details>
                    <summary>
                      {winner ? 'Saved settings' : cache ? 'Storage & actions' : 'Checkpoint & actions'}
                    </summary>
                    <div className="hb-library-info">
                      {path && <code>{path}</code>}
                      {winner && <pre>{JSON.stringify(winner.preset, null, 2)}</pre>}
                      <div className="hb-library-actions">
                        {preset && !missing && (
                          <>
                            {cache && !cache.gguf && (
                              <button onClick={() => openStudio('lab', preset)}>Fine-tune</button>
                            )}
                            {preset.task === 'text-generation' && (
                              <button onClick={() => openStudio('deploy', preset)}>Deploy</button>
                            )}
                          </>
                        )}
                        {winner && (
                          <button
                            onClick={() => {
                              try {
                                setWinners(unpinWinner(winner.id));
                              } catch (e) {
                                setError(String(e));
                              }
                            }}
                          >
                            <PinOff />
                            Unpin
                          </button>
                        )}
                        {cache && (
                          <button
                            className="hb-library-remove"
                            disabled={running || busy || protectedRun}
                            onClick={() => void remove(cache)}
                          >
                            <Trash2 />
                            Remove cached weights
                          </button>
                        )}
                      </div>
                    </div>
                  </details>
                </li>
              );
            })}
        </ul>
        {limit < shown.length && (
          <button onClick={() => setLimit((n) => n + 40)}>
            Show more · {shown.length - limit} remaining
          </button>
        )}
      </div>
    </div>
  );
}
