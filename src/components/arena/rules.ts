// A short, declarative rule list keeps evaluation reproducible and never runs user code.
export type Rule = { path: string[]; type: string };
const types = new Set(['string', 'number', 'integer', 'boolean', 'array', 'object', 'null']);
export function parseRules(text: string): Rule[] {
  if (!text.trim() || text.length > 2000)
    throw Error('Enter up to 2,000 characters of required JSON fields.');
  return text
    .split(/\r?\n/)
    .filter((s) => s.trim())
    .map((line, i) => {
      const [name, type, extra] = line.trim().split(/\s*:\s*/);
      const path = name.split('.');
      if (extra !== undefined || !types.has(type) || path.some((k) => !k || k !== k.trim()))
        throw Error('Rule ' + (i + 1) + ' must have a field path and a supported type.');
      return { path, type };
    });
}
export function meetsRules(value: unknown, text: string) {
  return parseRules(text).every(({ path, type }) => {
    let v = value;
    for (const key of path) {
      if (!v || typeof v !== 'object' || !Object.prototype.hasOwnProperty.call(v, key)) return false;
      v = (v as Record<string, unknown>)[key];
    }
    if (type === 'integer') return Number.isInteger(v);
    if (type === 'number') return Number.isFinite(v);
    return type === (v === null ? 'null' : Array.isArray(v) ? 'array' : typeof v);
  });
}
