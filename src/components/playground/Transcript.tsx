import { memo, useEffect, useRef, useState } from 'react';
import { Clipboard, RotateCcw } from 'lucide-react';
import type { Turn } from './session';

const PAGE = 20;
interface Props {
  turns: Turn[];
  rerun?: (prompt: string) => void;
  fail: (error: unknown) => void;
}
function Transcript({ turns, rerun, fail }: Props) {
  const [limit, setLimit] = useState(PAGE);
  const [copied, setCopied] = useState('');
  const node = useRef<HTMLDivElement>(null);
  const batch = !rerun;
  useEffect(() => {
    const el = node.current;
    if (el) el.scrollTop = batch ? 0 : el.scrollHeight;
  }, [turns, batch]);
  const displayed = batch ? turns.slice(0, limit) : turns.slice(-limit);
  const more = turns.length > limit && (
    <button type="button" onClick={() => setLimit(limit + PAGE)}>
      Show {Math.min(PAGE, turns.length - limit)} {batch ? 'more inputs' : 'earlier turns'}
    </button>
  );
  return (
    <div
      className="pg-transcript"
      ref={node}
      role="region"
      aria-label={batch ? 'Generated examples' : 'Conversation'}
      tabIndex={0}
    >
      {!batch && more}
      {displayed.map((turn, i) => {
        const index = batch ? i : turns.length - displayed.length + i;
        return (
          <article key={index}>
            <div className="pg-line">
              <h3>{batch ? 'Input ' + (index + 1) : 'You'}</h3>
              {rerun && (
                <button type="button" onClick={() => rerun(turn.prompt)}>
                  <RotateCcw />
                  Reuse prompt
                </button>
              )}
            </div>
            <p>{turn.prompt}</p>
            <div className={'pg-answers' + (turn.answers.length > 1 ? ' pg-dual' : '')}>
              {turn.answers.map(({ model, result }, j) => {
                const key = index + '-' + j;
                return (
                  <section key={key}>
                    <div className="pg-line">
                      <h3 title={model.label}>{model.label}</h3>
                      {!result.error && (
                        <button
                          type="button"
                          aria-label={'Copy response from ' + model.label}
                          onClick={async () => {
                            try {
                              await navigator.clipboard.writeText(result.output);
                              setCopied(key);
                            } catch (error) {
                              fail(error);
                            }
                          }}
                        >
                          <Clipboard />
                          {copied === key ? 'Copied' : 'Copy'}
                        </button>
                      )}
                    </div>
                    <p className={result.error ? 'pg-error' : ''}>
                      {result.error || result.output || 'Empty output'}
                    </p>
                    {!result.error && (
                      <small>
                        {result.seconds.toFixed(2)} s
                        {result.tokens != null && ' · ' + result.tokens + ' tokens'}
                        {result.tokens != null &&
                          result.seconds > 0 &&
                          ' · ' + (result.tokens / result.seconds).toFixed(1) + ' tok/s'}
                      </small>
                    )}
                  </section>
                );
              })}
            </div>
          </article>
        );
      })}
      {batch && more}
    </div>
  );
}

export default memo(Transcript);
