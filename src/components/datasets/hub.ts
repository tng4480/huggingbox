import { MAX_BYTES } from './dataset';

export function datasetPath(id: string) {
  const parts = id.trim().split('/');
  if (parts.length > 2 || parts.some((p) => !/^\w[\w.-]*$/.test(p)))
    throw Error('Enter a dataset ID such as owner/repository.');
  return parts.join('/');
}

export function filePath(file: string) {
  const parts = file.split('/');
  if (!/\.(csv|jsonl)$/i.test(file) || parts.some((p) => !p || p === '.' || p === '..'))
    throw Error('Choose a CSV or JSONL file.');
  return parts.map(encodeURIComponent).join('/');
}

async function get(path: string, signal: AbortSignal) {
  // Only public, directly hosted files. Never forward credentials or follow redirects to remote storage.
  const response = await fetch('https://huggingface.co/' + path, {
    signal,
    redirect: 'error',
    credentials: 'omit',
    referrerPolicy: 'no-referrer',
  });
  if (!response.ok || !response.body)
    throw Error(`Hugging Face returned ${response.status}. Check the dataset ID and public access.`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let text = '',
    size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > MAX_BYTES) throw Error('Choose a smaller source. The maximum is 8 MB.');
      text += decoder.decode(value, { stream: true });
    }
    return text + decoder.decode();
  } finally {
    await reader.cancel().catch(() => {});
  }
}

export async function hubFiles(id: string, signal: AbortSignal) {
  const repo = datasetPath(id);
  const data = JSON.parse(await get('api/datasets/' + repo, signal));
  const files: string[] = (data.siblings ?? [])
    .map((s: { rfilename: string }) => s.rfilename)
    .filter((p: string) => /\.(csv|jsonl)$/i.test(p));
  if (!files.length)
    throw Error('No CSV or JSONL files found. Convert Parquet locally and import a CSV or JSONL file.');
  return { repo, files };
}

export async function hubText(repo: string, file: string, signal: AbortSignal) {
  const text = await get('datasets/' + datasetPath(repo) + '/raw/main/' + filePath(file), signal);
  if (text.startsWith('version https://git-lfs.github.com/spec/'))
    throw Error('This file uses external storage. Download it separately and import the file here.');
  return text;
}
