import { invoke } from '@tauri-apps/api/core';

export async function exportText(filename: string, content: string): Promise<void> {
  if ('__TAURI_INTERNALS__' in window) {
    await invoke('export_text', { filename, content });
    return;
  }
  const url = URL.createObjectURL(new Blob([content], { type: 'text/plain;charset=utf-8' }));
  const link = document.createElement('a');
  link.download = filename;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
