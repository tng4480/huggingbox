import { memo } from 'react';
const seq = (n: number) => Array.from({ length: n }, (_, i) => i);
const line = (n: number, point: (t: number) => number[]) =>
  seq(n + 1)
    .map((i) =>
      point(i / n)
        .map((x) => x.toFixed(1))
        .join(','),
    )
    .join(' ');
const tau = 2 * Math.PI;
function surface(u: number, v: number) {
  const peak = (x: number, y: number, w: number, h: number) =>
    Math.exp(-(((u - x) / w) ** 2 + ((v - y) / h) ** 2));
  return [
    32 + 410 * u + 164 * v,
    93 +
      107 * v -
      28 * u -
      89 * peak(0.54, 0.36, 0.16, 0.28) -
      51 * peak(0.14, 0.6, 0.14, 0.21) -
      41 * peak(0.85, 0.72, 0.14, 0.2) +
      19 * peak(0.58, 0.78, 0.19, 0.16),
  ];
}
export const Terrain = memo(function Terrain() {
  const [x, y] = surface(0.54, 0.36);
  return (
    <svg className="terrain" aria-hidden="true" viewBox="0 0 640 222" fill="none" stroke="currentColor">
      <path
        d="M18 41h12m-6 -6v12M597 41h12m-6 -6v12M18 181h12m-6 -6v12M597 181h12m-6 -6v12"
        opacity=".65"
      />
      {seq(44).map((i) => (
        <polygon
          key={i}
          fill="var(--bg-primary)"
          strokeWidth=".85"
          points={
            line(80, (t) => surface(t, i / 44)) + ' ' + line(80, (t) => surface(1 - t, (i + 1) / 44))
          }
        />
      ))}
      {seq(66).map((i) => (
        <polyline key={i} strokeWidth=".72" points={line(55, (t) => surface(i / 65, t))} />
      ))}
      <path stroke="var(--pin)" d={`M${x} ${y}l56 -18h62`} strokeWidth="1.2" />
      <circle cx={x} cy={y} r="4.4" stroke="var(--bg-primary)" fill="var(--pin)" />
    </svg>
  );
});

export const Figure = memo(function Figure({ index }: { index: number }) {
  return (
    <svg
      className="experiment-figure"
      viewBox="0 0 220 98"
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
    >
      {index === 0 &&
        seq(234).map((i) => {
          const a = i * 2.4,
            r = 29 * Math.sqrt((i % 78) / 78),
            g = Math.floor(i / 78);
          return (
            <circle
              key={i}
              stroke="none"
              fill={i % 41 === 0 ? 'var(--pin)' : 'currentColor'}
              cx={[58, 110, 164][g] + r * Math.cos(a) * 1.35}
              cy={[57, 32, 61][g] + r * Math.sin(a) * 0.72 + Math.cos(a) * r * 0.34}
              r={i % 7 === 0 ? 2 : 1.21}
            />
          );
        })}
      {index === 1 &&
        [4, 7, 6, 2].map((n, k, counts) => {
          const pt = (j: number, l: number) => [38 + 48 * l, 49 + (j - (counts[l] - 1) / 2) * 12.2];
          return (
            <g key={k}>
              {seq(n).map((i) => {
                const [x, y] = pt(i, k);
                return (
                  <g key={i}>
                    {k < 3 &&
                      seq(counts[k + 1]).map((j) => (
                        <line
                          key={j}
                          x1={x}
                          y1={y}
                          x2={pt(j, k + 1)[0]}
                          y2={pt(j, k + 1)[1]}
                          opacity=".45"
                          strokeWidth=".75"
                        />
                      ))}
                    <circle
                      cx={x}
                      cy={y}
                      r="3.2"
                      fill={k === 3 ? 'var(--pin)' : 'currentColor'}
                      stroke="var(--bg-primary)"
                    />
                  </g>
                );
              })}
            </g>
          );
        })}
      {index === 2 &&
        seq(20).map((i) => (
          <polyline
            key={i}
            points={line(90, (t) => [
              12 + 196 * t,
              49 + Math.sin(t * tau * 1.32 + i * 0.11) * Math.sin(t * Math.PI) * 37 + (i - 10) * 1.4,
            ])}
            stroke={i === 19 ? 'var(--pin)' : 'currentColor'}
            strokeWidth=".95"
          />
        ))}
      {index === 3 &&
        seq(32).map((i) => (
          <ellipse
            key={i}
            cx={110}
            cy={49}
            rx={29 + Math.sin(i / 8) * 9}
            ry={47 - i * 0.86}
            transform={`translate(${(i - 15.5) * 3} 0) rotate(${i * 4 + 24} 110 49)`}
            stroke={i === 31 ? 'var(--pin)' : 'currentColor'}
            strokeWidth=".9"
          />
        ))}
    </svg>
  );
});
