import type { HFModel } from '../../stores/appStore';
import type { StudioTask } from '../../stores/studio';
import { getModelFormatInfo, modelMatchesSizeFilter, resolveGgufFile } from '../../services/huggingfaceApi';
import { getCompatibility, type CompatibilityLevel } from '../../utils/ramEstimation';

export function studioTask(model: HFModel): StudioTask | undefined {
  const task = model.pipeline_tag;
  return task === 'text-generation' || task === 'text-classification' || task === 'image-classification'
    ? task : undefined;
}

export function modelBackend(model: HFModel) {
  if (resolveGgufFile(model)) return 'gguf';
  return model.tags?.includes('mlx') || (model.modelId ?? model.id).startsWith('mlx-community/') ? 'mlx' : 'torch';
}

// Filter likely checkpoints. The native runner still verifies the model architecture and local files.
export function trainingCandidate(model: HFModel): boolean {
  const task = studioTask(model);
  const backend = modelBackend(model);
  if (!task || backend === 'gguf' || (backend === 'mlx' && task !== 'text-generation')) return false;
  if (getModelFormatInfo(model).recommendedRuntime === 'onnxruntime') return false;
  if (backend !== 'mlx' && model.tags?.some(tag => /^(awq|gptq|bitsandbytes|quantized|fp8)$/i.test(tag))) return false;
  const files = new Set(model.siblings?.map(f => f.rfilename));
  return files.has('config.json') && !files.has('adapter_config.json')
    && [...files].some(file => /^model(-\d+-of-\d+)?\.safetensors$/i.test(file));
}

interface Options {
  totalRam: number;
  fits: boolean;
  trainable: boolean;
  size: string | null;
  prioritizeFit: boolean;
  drafts?: Record<string, Record<string, unknown>>;
}

const rank: Record<CompatibilityLevel, number> = { compatible: 0, tight: 1, unknown: 2, 'too-large': 3 };
export function discover(models: HFModel[], options: Options) {
  const selected = (model: HFModel) => {
    const file = options.drafts?.[model.modelId ?? model.id]?.selectedGguf;
    return typeof file === 'string' ? file : null;
  };
  const results = models.filter(model =>
    (!options.size || modelMatchesSizeFilter(model, options.size, selected(model)))
    && (!options.fits || getCompatibility(model, options.totalRam, selected(model)) === 'compatible')
    && (!options.trainable || trainingCandidate(model))
  );
  if (!options.totalRam || !options.prioritizeFit || options.fits) return results;
  // Preserve Hub order within each bucket without recalculating estimates during a comparison sort.
  const groups: HFModel[][] = [[], [], [], []];
  for (const model of results) groups[rank[getCompatibility(model, options.totalRam, selected(model))]].push(model);
  return groups.flat();
}
