import { parseRules, meetsRules } from './rules';
export const metrics = {
  exact: 'Exact match',
  json: 'JSON match',
  field: 'JSON field',
  valid: 'Valid JSON',
  rules: 'Required JSON fields and types',
  contains: 'Contains required text',
  preference: 'Human preference',
};
export type Metric = keyof typeof metrics;
export type Example = {
  prompt: string;
  expected?: string;
  protected?: boolean;
};
export type Score = 'pass' | 'fail' | 'unscored' | 'error';
export type Side = 'a' | 'b';
export type Vote = Side | 'tie';
export type Answer = { output: string; error?: string; seconds: number };
export interface Criteria {
  metric: Metric;
  field: string;
}

function equalJson(left: unknown, right: unknown): boolean {
  if (left === right) return true;
  if (!left || !right || typeof left !== 'object' || typeof right !== 'object') return false;
  if (Array.isArray(left) !== Array.isArray(right)) return false;
  const a = left as Record<string, unknown>;
  const b = right as Record<string, unknown>;
  const keys = Object.keys(a);
  return (
    keys.length === Object.keys(b).length &&
    keys.every((key) => Object.prototype.hasOwnProperty.call(b, key) && equalJson(a[key], b[key]))
  );
}

function fieldValue(value: unknown, path: string) {
  for (const key of path.trim().split('.')) {
    if (!key || !value || typeof value !== 'object' || !Object.prototype.hasOwnProperty.call(value, key))
      return undefined;
    value = (value as Record<string, unknown>)[key];
  }
  return value;
}

export function validateCriteria(rows: Example[], { metric, field }: Criteria) {
  if (metric === 'preference' || metric === 'valid') return '';
  if (metric === 'contains') return field.trim() ? '' : 'Enter the text every answer must include.';
  if (metric === 'rules') {
    try {
      parseRules(field);
      return '';
    } catch (error) {
      return (error as Error).message;
    }
  }
  if (metric === 'field' && !field.trim()) return 'Choose a JSON field to compare.';
  for (const [i, row] of rows.entries()) {
    if (row.expected === undefined)
      return `Row ${i + 1} needs a reference answer. Use human preference for open prompts.`;
    if (metric === 'exact') continue;
    try {
      const expected = JSON.parse(row.expected);
      if (metric === 'field' && fieldValue(expected, field) === undefined)
        return `Row ${i + 1} has no reference field “${field}”.`;
    } catch {
      return `Row ${i + 1} needs a valid JSON reference.`;
    }
  }
  return '';
}

export function score(
  answer: Answer | undefined,
  expected: string | undefined,
  { metric, field }: Criteria,
): Score {
  if (!answer) return 'unscored';
  if (answer.error) return 'error';
  if (metric === 'preference') return 'unscored';
  if (metric === 'contains')
    return answer.output.toLowerCase().includes(field.trim().toLowerCase()) ? 'pass' : 'fail';
  if (metric === 'exact')
    return expected === undefined
      ? 'unscored'
      : answer.output.trim() === expected.trim()
        ? 'pass'
        : 'fail';
  try {
    const actual = JSON.parse(answer.output);
    if (metric === 'valid') return 'pass';
    if (metric === 'rules') return meetsRules(actual, field) ? 'pass' : 'fail';
    if (expected === undefined) return 'unscored';
    const target = JSON.parse(expected);
    if (metric === 'field') {
      const value = fieldValue(actual, field);
      return value !== undefined && equalJson(value, fieldValue(target, field)) ? 'pass' : 'fail';
    }
    return equalJson(actual, target) ? 'pass' : 'fail';
  } catch {
    return 'fail';
  }
}

export function summarize(
  rows: Example[],
  outputs: Partial<Record<Side, Answer[]>>,
  criteria: Criteria,
) {
  const items = rows.map(({ expected }, index) => {
    const a = score(outputs.a?.[index], expected, criteria);
    const b = score(outputs.b?.[index], expected, criteria);
    const regression = a === 'pass' && b === 'fail';
    const improvement = a === 'fail' && b === 'pass';
    return {
      index,
      a,
      b,
      regression,
      improvement,
      error: a === 'error' || b === 'error',
    };
  });
  function totals(side: Side) {
    const answers = outputs[side] || [];
    const times = answers
      .filter((a) => !a.error && Number.isFinite(a.seconds))
      .map((a) => a.seconds)
      .sort((a, b) => a - b);
    const mid = Math.floor(times.length / 2);
    return {
      passed: items.filter((i) => i[side] === 'pass').length,
      scored: items.filter((i) => i[side] === 'pass' || i[side] === 'fail').length,
      errors: items.filter((i) => i[side] === 'error').length,
      medianSeconds: times.length ? (times[mid] + times[Math.floor((times.length - 1) / 2)]) / 2 : null,
    };
  }
  return {
    a: totals('a'),
    b: totals('b'),
    items,
    regressions: items.filter((i) => i.regression).length,
    improvements: items.filter((i) => i.improvement).length,
  };
}

export function readExamples(text: string): Example[] {
  const rows: Example[] = [];
  for (const [i, line] of text.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    if (rows.length >= 500)
      throw Error('A comparison supports up to 500 prompts. Select a smaller set.');
    if (!line.trimStart().startsWith('{')) {
      const [prompt, ...answer] = line.split('\t');
      if (!prompt.trim()) throw Error(`Line ${i + 1} needs a prompt.`);
      rows.push({
        prompt,
        expected: answer.length ? answer.join('\t') : undefined,
      });
      continue;
    }
    let row;
    try {
      row = JSON.parse(line);
    } catch {
      throw Error(`Invalid JSON on line ${i + 1}.`);
    }
    const prompt = row.prompt ?? row.text ?? row.image;
    if (typeof prompt !== 'string' || !prompt.trim())
      throw Error(`Line ${i + 1} needs a prompt, text or image path.`);
    const target = row.expected !== undefined ? row.expected : (row.completion ?? row.label);
    rows.push({
      prompt,
      ...(row.test ||
      row.heldOut ||
      row.held_out ||
      row.locked ||
      (row.split !== undefined &&
        !['train', 'training', 'development', 'dev'].includes(String(row.split).toLowerCase()))
        ? { protected: true }
        : {}),
      expected: typeof target === 'string' ? target : JSON.stringify(target),
    });
  }
  if (!rows.length) throw Error('Add at least one prompt.');
  return rows;
}
export function preferences(result: {
  rows: Example[];
  votes: Record<number, Vote>;
  outputs: Partial<Record<Side, Answer[]>>;
}) {
  const locked = new Set(result.rows.filter((row) => row.protected).map((row) => row.prompt.trim()));
  return result.rows
    .flatMap(({ prompt }, i) => {
      const vote = result.votes[i];
      if (locked.has(prompt.trim()) || !vote || vote === 'tie') return [];
      const chosen = result.outputs[vote]?.[i],
        rejected = result.outputs[vote === 'a' ? 'b' : 'a']?.[i];
      if (
        !chosen?.output.trim() ||
        !rejected?.output.trim() ||
        chosen.error ||
        rejected.error ||
        chosen.output.trim() === rejected.output.trim()
      )
        return [];
      return [
        JSON.stringify({
          prompt,
          chosen: chosen.output,
          rejected: rejected.output,
        }),
      ];
    })
    .join('\n');
}
