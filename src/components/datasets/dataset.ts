export const MAX_BYTES = 8_000_000;
export const MAX_ROWS = 10_000;
export const TASKS = {
  'text-classification': 'Text classification',
  'text-generation': 'Text generation',
  'image-classification': 'Image classification',
} as const;
export type Task = keyof typeof TASKS;
type Message = { role: 'system' | 'user' | 'assistant'; content: string };
export type Example = { input: string; target: string; context?: Message[] };
export type Dataset = { name: string; task: Task; rows: Example[] };
type RecordRow = Record<string, unknown>;

function parseCsv(text: string) {
  const result: RecordRow[] = [];
  let header: string[] = [];
  let fields: string[] = [],
    start = 0,
    quoted = false,
    closed = false;
  for (let i = 0; i <= text.length; i++) {
    const c = text[i] ?? '\n';
    if (quoted) {
      if (c !== '"') continue;
      if (text[i + 1] === '"') i++;
      else {
        quoted = false;
        closed = true;
      }
      continue;
    }
    if (c === ',' || c === '\n' || c === '\r') {
      if (fields.length >= 256) throw Error('CSV must have at most 256 columns.');
      // One slice per field avoids keeping a chain of per-character string fragments.
      fields.push(closed ? text.slice(start + 1, i - 1).replace(/""/g, '"') : text.slice(start, i));
      closed = false;
      if (c === '\r' && text[i + 1] === '\n') i++;
      start = i + 1;
      if (c === ',') continue;
      if (fields.length === 1 && !fields[0]) {
        fields = [];
        continue;
      }
      if (!header.length) {
        header = fields.map((f) => f.trim());
        if (header.some((f) => !f) || new Set(header).size !== header.length)
          throw Error('Use unique, nonempty column names in the first row.');
      } else {
        if (fields.length !== header.length)
          throw Error(
            `CSV record ${result.length + 2} has ${fields.length} fields. Expected ${header.length}.`,
          );
        if (result.length >= MAX_ROWS) throw Error('Select at most 10,000 examples.');
        result.push(Object.fromEntries(header.map((key, k) => [key, fields[k]])));
      }
      fields = [];
    } else if (c === '"' && i === start && !closed) quoted = true;
    else if (c === '"' || closed) throw Error(`Bad quoting in CSV record ${result.length + 2}.`);
  }
  if (quoted) throw Error('Unclosed quoted field in CSV.');
  return result;
}

export function parseSource(raw: string, csv = false) {
  if (new Blob([raw]).size > MAX_BYTES) throw Error('Choose a UTF-8 file of 8 MB or less.');
  const text = raw.replace(/^\uFEFF/, '');
  const records: RecordRow[] = csv ? parseCsv(text) : [];
  if (!csv) {
    let line = 0;
    for (const match of text.matchAll(/[^\r\n]*(?:\r\n|\n|\r|$)/g)) {
      line++;
      if (!match[0].trim()) continue;
      if (records.length >= MAX_ROWS) throw Error('Select at most 10,000 examples.');
      try {
        const row = JSON.parse(match[0]);
        if (!row || Array.isArray(row) || typeof row !== 'object') throw Error();
        records.push(row);
      } catch {
        throw Error(`Expected a JSON object on line ${line}.`);
      }
    }
  }
  if (!records.length) throw Error('This file has no examples.');
  const columns = new Set<string>();
  for (const row of records) {
    for (const key of Object.keys(row)) {
      columns.add(key);
      // An import projects rows onto two fields. Never erase a held-out designation.
      const field = key.toLowerCase();
      if (!['test', 'heldout', 'held_out', 'locked', 'split'].includes(field)) continue;
      const value = String(row[key] ?? '')
        .trim()
        .toLowerCase();
      if (
        (['test', 'heldout', 'held_out', 'locked'].includes(field) &&
          !['', 'false', '0', 'no'].includes(value)) ||
        (field === 'split' && !['', 'train', 'training', 'development', 'dev'].includes(value))
      ) {
        throw Error(
          'This source contains reserved evaluation rows. Import only training or development rows here to keep test examples separate.',
        );
      }
    }
    if (columns.size > 256) throw Error('Choose at most 256 different fields.');
  }
  const keys = [...columns];
  const input =
    ['messages', 'prompt', 'image', 'text', 'instruction', 'input', 'question', 'review'].find((k) =>
      columns.has(k),
    ) ?? keys[0];
  const target =
    ['completion', 'label', 'response', 'output', 'answer', 'target', 'star', 'rating', 'category'].find(
      (k) => columns.has(k),
    ) ??
    keys.find((k) => k !== input) ??
    '';
  const task: Task =
    input === 'image'
      ? 'image-classification'
      : ['label', 'category', 'star', 'rating'].includes(target) && input !== 'messages'
        ? 'text-classification'
        : 'text-generation';
  return { records, keys, input, target, task };
}
export type Source = ReturnType<typeof parseSource>;

function value(row: RecordRow, key: string, number: number) {
  if (!Object.prototype.hasOwnProperty.call(row, key) || row[key] == null) return '';
  if (typeof row[key] === 'object')
    throw Error(`Row ${number} has a nested value in ${key}. Choose a text or numeric column.`);
  return String(row[key]);
}

export function mapSource({ records, input, target, task }: Source): Example[] {
  const chat = task === 'text-generation' && input === 'messages';
  if (!chat && target === input) throw Error('Choose two different columns.');
  return records.map((r, i) => {
    if (!chat) return { input: value(r, input, i + 1), target: target ? value(r, target, i + 1) : '' };
    if (!('messages' in r) && 'prompt' in r)
      return { input: value(r, 'prompt', i + 1), target: value(r, 'completion', i + 1) };
    const messages = r.messages;
    if (
      !Array.isArray(messages) ||
      messages.length < 2 ||
      messages.some(
        (m) =>
          !m ||
          !['system', 'assistant', 'user'].includes(m.role) ||
          typeof m.content !== 'string' ||
          (!m.content.trim() && m !== messages[messages.length - 1] && m !== messages[messages.length - 2]),
      ) ||
      messages[messages.length - 1].role !== 'assistant' ||
      messages[messages.length - 2].role !== 'user'
    )
      throw Error(`Row ${i + 1} needs a conversation ending with a user prompt and assistant answer.`);
    return {
      context: messages.slice(0, -2),
      input: messages[messages.length - 2].content,
      target: messages[messages.length - 1].content,
    };
  });
}

export function serialize(task: Task, rows: Example[]) {
  return rows
    .map(({ input, target, context }) =>
      JSON.stringify(
        task === 'text-generation'
          ? context
            ? {
                messages: [
                  ...context,
                  { role: 'user', content: input },
                  { role: 'assistant', content: target },
                ],
              }
            : { prompt: input, completion: target }
          : { [task === 'text-classification' ? 'text' : 'image']: input, label: target.trim() },
      ),
    )
    .join('\n');
}

export function analyse(task: Task, rows: Example[]) {
  const generation = task === 'text-generation';
  const classes = new Map<string, number>();
  const seen = new Map<string, number>();
  const duplicates = new Set<number>(),
    missing = new Set<number>();
  const lengths = [0, 0, 0, 0];
  rows.forEach(({ input, target, context }, i) => {
    if (!input.trim() || !target.trim()) missing.add(i);
    const key = generation
      ? JSON.stringify([context ?? [], input])
      : task === 'text-classification'
        ? input.trim().replace(/\s+/g, ' ').toLowerCase()
        : input.trim();
    if (input.trim()) {
      const previous = seen.get(key);
      if (previous != null) {
        duplicates.add(previous);
        duplicates.add(i);
      } else seen.set(key, i);
    }
    if (!generation && target.trim()) classes.set(target.trim(), (classes.get(target.trim()) ?? 0) + 1);
    const size = input.length + (context?.reduce((n, m) => n + m.content.length, 0) ?? 0);
    lengths[size < 50 ? 0 : size < 100 ? 1 : size < 200 ? 2 : 3]++;
  });
  const labels = [...classes.entries()].sort((a, b) => b[1] - a[1]);
  const problems: string[] = [];
  if (missing.size) problems.push(`Fill ${missing.size} incomplete row${missing.size === 1 ? '' : 's'}.`);
  if (duplicates.size) problems.push(`Resolve repeated inputs in ${duplicates.size} rows.`);
  if (generation && rows.length < 6) problems.push('Add at least six examples.');
  if (!generation && (classes.size < 2 || classes.size > 100)) problems.push('Use 2–100 labels.');
  if (!generation && labels.some(([, n]) => n < 6)) problems.push('Each label needs six or more examples.');
  const holdout = (count: number) => Math.max(1, Math.floor(count / 10));
  const test = generation ? holdout(rows.length) : labels.reduce((sum, [, n]) => sum + holdout(n), 0);
  return { labels, lengths, duplicates, missing, problems, test, train: rows.length - 2 * test };
}

export const sample: Dataset = {
  name: 'Support requests',
  task: 'text-classification',
  rows: Object.entries({
    Billing: [
      'I was charged twice this month',
      'Please send my last invoice',
      'Where is my refund?',
      'My card payment failed',
      'Can I pay annually?',
      'How do I update my card?',
      'What does this extra fee cover?',
      'This invoice has the wrong address',
      'I need a receipt for tax purposes',
      'Where can I view past payments?',
    ],
    Access: [
      'I forgot my password',
      'The sign-in link expired',
      'I cannot verify my email',
      'My account is locked',
      'How do I enable two-factor authentication?',
      'I lost my recovery codes',
      'My verification code never arrives',
      'I cannot log in on mobile',
      'My invitation is invalid',
      'How do I reset my credentials?',
    ],
    Delivery: [
      'Where is my package?',
      'The tracking link is broken',
      'Can I change my shipping address?',
      'My order was returned to sender',
      'Do you deliver on Sundays?',
      'My parcel arrived damaged',
      'I am missing one item',
      'Is express shipping available?',
      'Can I schedule a pickup?',
      'The courier missed my building',
    ],
  }).flatMap(([target, texts]) => texts.map((input) => ({ input, target }))),
};
