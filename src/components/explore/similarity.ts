export type Similarities = {
  mode: "embedding" | "words";
  documents: string[];
  query: string;
  matrix: number[][];
  matches: number[] | null;
  dimensions: number;
  model: string;
};

export function parsePassages(text: string) {
  const rows = text
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (rows.length < 3 || rows.length > 256)
    throw Error("Enter 3–256 passages, one per line.");
  if (rows.some((s) => s.length > 4000))
    throw Error("Shorten each passage to at most 4,000 characters.");
  return rows;
}

// Sparse, L2-normalized TF-IDF for instant, entirely local lexical comparisons.
export function wordMap(documents: string[], query: string): Similarities {
  const terms = (text: string) =>
    text.toLowerCase().match(/[\p{Letter}\p{Number}]+/gu) ?? [];
  const counts = new Map<string, number>();
  const tokens = documents.map(terms);
  for (const row of tokens) {
    if (!row.length) throw Error("Each passage needs a word or number.");
    for (const word of new Set(row))
      counts.set(word, (counts.get(word) ?? 0) + 1);
  }
  const vector = (row: string[]) => {
    const v = new Map<string, number>();
    for (const w of row) v.set(w, (v.get(w) ?? 0) + 1);
    let norm = 0;
    for (const [key, tf] of v) {
      const weight =
        tf *
        (Math.log((documents.length + 1) / (1 + (counts.get(key) ?? 0))) + 1);
      v.set(key, weight);
      norm += weight * weight;
    }
    for (const [key, w] of v) v.set(key, w / Math.sqrt(norm));
    return v;
  };
  // Accumulate only shared terms. Looking up every token for every document
  // pair makes a long, mostly disjoint corpus unnecessarily expensive.
  const matrix = documents.map(() => Array<number>(documents.length).fill(0));
  const postings = new Map<string, number[]>();
  const search = vector(terms(query));
  const matches = query ? documents.map(() => 0) : null;
  tokens.forEach((row, i) => {
    const values = vector(row);
    matrix[i][i] = 1;
    for (const [term, weight] of values) {
      if (matches) matches[i] += weight * (search.get(term) ?? 0);
      if (counts.get(term) === 1) continue;
      const seen = postings.get(term) ?? [];
      for (let t = 0; t < seen.length; t += 2) {
        const j = seen[t];
        matrix[i][j] += weight * seen[t + 1];
      }
      seen.push(i, weight);
      postings.set(term, seen);
    }
    for (let j = 0; j < i; j++)
      matrix[j][i] = matrix[i][j] = Math.min(1, matrix[i][j]);
    if (matches) matches[i] = Math.min(1, matches[i]);
  });
  return {
    mode: "words",
    documents,
    query,
    matrix,
    model: "TF-IDF",
    dimensions: counts.size,
    matches,
  };
}

const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);

// PCA in sample space. We only need the two leading eigenvectors of the centered Gram matrix.
export function project(matrix: number[][]) {
  const n = matrix.length;
  const means = matrix.map((row) => sum(row) / n);
  const overall = sum(means) / n;
  const centered = matrix.map((row, i) =>
    row.map((v, j) => v - means[i] - means[j] + overall),
  );
  const trace = sum(centered.map((row, i) => row[i]));
  const axis = (seed: number) => {
    let v = centered.map((_, i) => Math.sin((i + 1) * seed));
    let eigenvalue = 0;
    for (let step = 0; step < 36; step++) {
      const next = centered.map((row) => {
        let total = 0;
        for (let i = 0; i < n; i++) total += row[i] * v[i];
        return total;
      });
      eigenvalue = Math.hypot(...next);
      if (eigenvalue < 1e-8) return { coords: next.map(() => 0), value: 0 };
      v = next.map((t) => t / eigenvalue);
    }
    const coords = v.map((t) => t * Math.sqrt(eigenvalue));
    centered.forEach((row, i) => {
      for (let j = 0; j < n; j++) row[j] -= coords[i] * coords[j];
    });
    return { coords, value: eigenvalue };
  };
  // Independent seeds keep the second component when eigenvalues tie.
  const x = axis(1.618),
    y = axis(2.718);
  const radius = Math.max(
    1e-6,
    ...x.coords.map(Math.abs),
    ...y.coords.map(Math.abs),
  );
  return {
    points: x.coords.map((v, i) => ({
      x: v / radius,
      y: y.coords[i] / radius,
    })),
    explained: trace > 1e-8 ? Math.min(1, (x.value + y.value) / trace) : 0,
  };
}

// Deterministic k-medoids. Distances and nearest neighbors use the original space.
export function analyze(matrix: number[][], k: number) {
  const ids = matrix.map((_, i) => i);
  const best = (items: number[], score: (i: number) => number) => {
    let id = items[0],
      top = score(id);
    for (const i of items) {
      const value = score(i);
      if (value > top) {
        top = value;
        id = i;
      }
    }
    return id;
  };
  const medoid = (group: number[]) =>
    best(group, (i) => sum(group.map((j) => matrix[i][j])));
  let centers = [medoid(ids)];
  const nearest = (i: number) => best(centers, (j) => matrix[i][j]);
  while (centers.length < Math.min(k, ids.length)) {
    const candidate = best(ids, (i) => 1 - matrix[i][nearest(i)]);
    if (
      centers.includes(candidate) ||
      matrix[candidate][nearest(candidate)] >= 0.999999
    )
      break;
    centers.push(candidate);
  }
  const assign = () =>
    ids.map((i) => centers.indexOf(centers.includes(i) ? i : nearest(i)));
  for (let step = 0; step < 20; step++) {
    const mapping = assign();
    const next = centers.map((_, g) =>
      medoid(ids.filter((i) => mapping[i] === g)),
    );
    if (centers.every((id, i) => id === next[i])) break;
    centers = next;
  }
  const groups = assign();
  const isolation = ids.map(
    (i) => 1 - Math.max(...ids.filter((j) => j !== i).map((j) => matrix[i][j])),
  );
  return { groups, centers, isolation };
}
