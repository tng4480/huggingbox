import { create } from 'zustand';
import { useAppStore } from './appStore';

export type StudioView =
  | 'browse'
  | 'my-models'
  | 'lab'
  | 'arena'
  | 'playground'
  | 'datasets'
  | 'experiments'
  | 'explore'
  | 'deploy'
  | 'settings'
  | 'projects'
  | 'preferences'
  | 'portable';
export type StudioTask = 'text-generation' | 'text-classification' | 'image-classification';
export interface Handoff {
  model?: string; // local folder or file
  modelId?: string; // Hub ID
  runId?: string; // trained lab run
  task?: StudioTask;
  dataset?: string; // JSONL
  datasetId?: string;
  prompt?: string;
  backend?: string;
  tab?: string;
  config?: Record<string, unknown>;
  comparison?: Pick<Handoff, 'model' | 'modelId' | 'backend' | 'runId'>;
}
export const useStudio = create<{ projectId: string; incoming: Partial<Record<StudioView, Handoff>> }>(
  () => ({ projectId: 'default', incoming: {} }),
);
export function openStudio(view: StudioView, payload: Handoff = {}) {
  useStudio.setState((s) => ({ incoming: { ...s.incoming, [view]: payload } }));
  useAppStore.getState().setCurrentView(view);
}
export function takeHandoff(view: StudioView) {
  const item = useStudio.getState().incoming[view];
  if (item) useStudio.setState((s) => ({ incoming: { ...s.incoming, [view]: undefined } }));
  return item;
}
