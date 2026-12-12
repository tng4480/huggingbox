import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { homeDir, join } from '@tauri-apps/api/path';
import { FlaskConical, Play, Columns2 } from 'lucide-react';
import { useAppStore, type HFModel } from '../../stores/appStore';
import { openStudio } from '../../stores/studio';
import { getModelFormatInfo, resolveGgufFile } from '../../services/huggingfaceApi';
import { modelBackend, studioTask, trainingCandidate } from './discovery';
import './browse.css';

export default function ModelActions({ model, compact = false }: { model: HFModel; compact?: boolean }) {
  const id = model.modelId ?? model.id;
  const task = studioTask(model);
  const backend = modelBackend(model);
  const info = getModelFormatInfo(model);
  const runtime = info.recommendedRuntime;
  const preparing = useAppStore((s) => s.activeExecutionModelId === id && !!s.activeJobId);
  const storagePath = useAppStore((s) => s.settings.modelStoragePath);
  const selection = useAppStore((s) => s.workspaceDrafts[id]?.selectedGguf);
  const ggufFile = resolveGgufFile(model, typeof selection === 'string' ? selection : null)?.name;
  const [ready, setReady] = useState<{ key: string; model: string }>();
  const key = JSON.stringify([id, storagePath, runtime, ggufFile]);
  const supported =
    !!task && (runtime === 'llama_cpp' || (runtime !== 'onnxruntime' && info.hasSafetensors));

  useEffect(() => {
    let active = true;
    if (!supported || preparing) return;
    // Validate one managed cache rather than recursively scanning the entire library.
    async function check() {
      const exists = await invoke<boolean>('is_model_downloaded', {
        modelId: id,
        storagePath,
        runtime,
        ggufFile: ggufFile ?? null,
      });
      if (!exists || !active) return;
      const root = /^~[\\/]/.test(storagePath)
        ? await join(await homeDir(), storagePath.slice(2))
        : storagePath;
      const path = await join(root, id, ...(ggufFile ? ['.weights', ggufFile] : []));
      if (active) setReady({ key, model: path });
    }
    void check().catch(() => {
      /* A missing or unverified cache cannot launch a local model. */
    });
    return () => {
      active = false;
    };
  }, [preparing, key, supported, id, ggufFile, runtime, storagePath]);

  if (!supported || !task) return null;
  if (ready?.key !== key) {
    return compact ? null : (
      <p className="catalog-guidance">
        Choose “Prepare without running” in the workspace to add this model to your library.
      </p>
    );
  }
  const payload = { model: ready.model, modelId: id, task, backend };
  return (
    <div className="catalog-actions" role="group" aria-label={'Use local ' + id}>
      <button onClick={() => openStudio('playground', payload)}>
        <Play size={14} strokeWidth={1.5} />
        Playground
      </button>
      <button onClick={() => openStudio('arena', payload)}>
        <Columns2 size={14} strokeWidth={1.5} />
        Arena
      </button>
      {trainingCandidate(model) && (
        <button onClick={() => openStudio('lab', { ...payload, tab: 'train' })}>
          <FlaskConical size={14} strokeWidth={1.5} />
          Train
        </button>
      )}
    </div>
  );
}
