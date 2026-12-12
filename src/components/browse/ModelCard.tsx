import { memo } from 'react';
import { ArrowUpRight, FlaskConical } from 'lucide-react';
import { useAppStore, type HFModel } from '../../stores/appStore';
import {
  estimateModelSize,
  formatBytes,
  formatDownloads,
  isModelSizeEstimated,
} from '../../services/huggingfaceApi';
import { estimateRamBytes, getCompatibility } from '../../utils/ramEstimation';
import ModelActions from './ModelActions';
import { trainingCandidate } from './discovery';

const fitLabels = {
  compatible: 'Fits RAM',
  tight: 'May be tight',
  'too-large': 'Too large',
  unknown: 'RAM unknown',
};

function ModelCard({ model, totalRam }: { model: HFModel; totalRam: number }) {
  const id = model.modelId ?? model.id;
  const navigate = useAppStore((s) => s.navigateToModel);
  const local = useAppStore((s) => !!s.codeByModel[id] || s.downloadedModels.some((m) => m.id === id));
  const selected = useAppStore((s) => s.workspaceDrafts[id]?.selectedGguf);
  const gguf = typeof selected === 'string' ? selected : null;
  const size = estimateModelSize(model, gguf);
  const ram = estimateRamBytes(model, gguf);
  const fit = getCompatibility(model, totalRam, gguf);
  const [org, ...parts] = id.split('/');
  const name = parts.join('/') || org;
  const description = model.description ?? (model.cardData as { text?: string })?.text;

  const hash = Array.from(org).reduce((v, c) => (Math.imul(31, v) + c.charCodeAt(0)) | 0, 17);
  return (
    <article className="model-entry">
      <button className="model-row" onClick={() => navigate(id)} title={description || id}>
        <span className="model-name">
          <svg
            viewBox="0 0 32 32"
            aria-hidden="true"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.1"
          >
            {Array.from({ length: 7 }, (_, i) => (
              <ellipse
                key={i}
                cx="16"
                cy="16"
                rx={4 + Math.abs(hash % 6)}
                ry="14"
                transform={`rotate(${i * (10 + Math.abs(hash % 24)) + (hash % 180)} 16 16)`}
              />
            ))}
          </svg>
          <span>
            <strong>{name}</strong>
            <small>{parts.length ? org : model.author || 'Hugging Face'}</small>
          </span>
        </span>
        <span className="model-task">
          {model.pipeline_tag?.replace(/-/g, ' ') || 'Other'}
          {trainingCandidate(model) && <FlaskConical aria-label="Training candidate" size={14} />}
        </span>
        <span>{formatDownloads(model.downloads || 0)}</span>
        <span>
          {size > 0 ? (isModelSizeEstimated(model, gguf) ? '~' : '') + formatBytes(size) : '—'}
        </span>
        <span title={ram ? 'Estimated inference RAM ' + formatBytes(ram) : undefined}>
          {ram ? formatBytes(ram) : '—'}
        </span>
        {!!totalRam && <span className={'model-fit fit-' + fit}>{fitLabels[fit]}</span>}
        <ArrowUpRight size={16} />
      </button>
      {local && <ModelActions compact model={model} />}
    </article>
  );
}
export default memo(ModelCard);
