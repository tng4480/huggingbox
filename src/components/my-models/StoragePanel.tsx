import { revealItemInDir } from '@tauri-apps/plugin-opener';
import { Files, FolderOpen, ScanSearch } from 'lucide-react';
import { formatBytes, type Report } from './inventory';

interface Props {
  report: Report;
  busy: boolean;
  verified: boolean;
  verify: () => void;
  error: (message: string) => void;
}
export default function StoragePanel({ report, busy, verified, verify, error }: Props) {
  const { cacheBytes, labBytes, linkedBytes, hardLinkAware, duplicateBytes, duplicates, skipped } = report;
  return (
    <details className="hb-storage">
      <summary>
        <span>
          <Files /> Storage details & duplicate check
        </span>
      </summary>
      <div className="hb-storage-body">
        <p>
          Counts managed weights, including partial downloads, and all Lab run files. Workspaces, Python
          environments and external models are excluded.
        </p>
        <p>
          {hardLinkAware
            ? 'The combined total counts hard links once. Shared files account for ' +
              formatBytes(linkedBytes) +
              '.'
            : 'Totals include each hard-linked path.'}{' '}
          Logical file sizes may differ from physical disk usage. Symbolic links are skipped.
        </p>
        {skipped > 0 && (
          <p role="alert">
            {skipped} inaccessible or deeply nested entries skipped. Totals may be incomplete.
          </p>
        )}
        <div className="hb-library-actions">
          <button disabled={busy || cacheBytes + labBytes === 0} onClick={verify}>
            <ScanSearch />
            Check duplicates
          </button>
          <small>Verifies matching sizes ≥ 1 MiB using SHA-256. Large files can take a few minutes.</small>
        </div>
        {verified && (
          <div role="status">
            <strong>
              {duplicates.length
                ? formatBytes(duplicateBytes) + ' in repeated content'
                : 'No matching copies found'}
            </strong>
            {duplicates.length > 0 && (
              <p>
                Copies can belong to different runs. Removing a single file could break a checkpoint. Use
                the model’s weight removal action only when you no longer need the whole cache.
              </p>
            )}
          </div>
        )}
        {duplicates.map((d) => (
          <details key={d.files[0]}>
            <summary>
              {formatBytes(d.bytes)} repeated · {d.files.length} files
            </summary>
            {d.files.map((file) => (
              <button
                className="hb-library-file"
                key={file}
                onClick={() => void revealItemInDir(file).catch((e) => error(String(e)))}
              >
                <FolderOpen />
                {file}
              </button>
            ))}
          </details>
        ))}
      </div>
    </details>
  );
}
