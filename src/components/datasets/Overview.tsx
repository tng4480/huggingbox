import { ChartNoAxesCombined, CheckCircle2, AlertTriangle } from 'lucide-react';
import { type Task, type analyse } from './dataset';

export default function Overview({
  stats,
  task,
  total,
}: {
  stats: ReturnType<typeof analyse>;
  task: Task;
  total: number;
}) {
  const { labels, lengths, train, test, problems } = stats;
  return (
    <section className="ds-panel ds-insights" aria-label="Data checks">
      <h2>
        <ChartNoAxesCombined />
        Data checks
      </h2>
      {problems.length ? (
        <>
          <h3>
            <AlertTriangle />
            Before training
          </h3>
          {problems.map((p) => (
            <p key={p}>{p}</p>
          ))}
        </>
      ) : (
        <>
          <h3>
            <CheckCircle2 />
            Basic checks passed
          </h3>
          <div className="ds-split">
            {['Train', 'Validate', 'Test'].map((name, i) => (
              <div key={name}>
                <strong>{i ? test : train}</strong>
                {name}
              </div>
            ))}
          </div>
          <p>Projected Lab split{task === 'text-generation' ? '' : ' by class'}.</p>
          {test < 10 && (
            <p>
              Only {test} test {test === 1 ? 'example' : 'examples'}. Treat results as a demo.
            </p>
          )}
        </>
      )}
      {task === 'image-classification' && (
        <p>Images stay in their original folders. Lab checks file contents for duplicates.</p>
      )}
      {labels.length > 0 && (
        <>
          <h3>Labels · {labels.length}</h3>
          {labels.slice(0, 8).map(([label, n]) => (
            <div className="ds-bar" key={label}>
              <span title={label}>{label}</span>
              <progress aria-label={label} max={total} value={n} />
              {n}
            </div>
          ))}
          {labels.length > 8 && <p>Showing the eight largest classes.</p>}
        </>
      )}
      {task !== 'image-classification' && (
        <>
          <h3>Input length</h3>
          {['Under 50', '50–99', '100–199', '200+'].map((band, i) => (
            <div className="ds-bar" key={band}>
              <span>{band}</span>
              <progress aria-label={band + ' characters'} max={total} value={lengths[i]} />
              {lengths[i]}
            </div>
          ))}
          <p>Character counts. Lab checks actual token lengths with the selected model.</p>
        </>
      )}
    </section>
  );
}
