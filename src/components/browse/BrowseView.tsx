import { useLayoutEffect, useRef, useMemo, useCallback } from 'react';
import { create } from 'zustand';
import { AlertCircle, Check, FlaskConical, MemoryStick, RefreshCw } from 'lucide-react';
import { useAppStore } from '../../stores/appStore';
import { fetchModelPage, formatBytes, PIPELINE_OPTIONS, SIZE_OPTIONS, SORT_OPTIONS } from '../../services/huggingfaceApi';
import { discover } from './discovery';
import ModelCard from './ModelCard';
import SearchBar from './SearchBar';
import FilterDropdown from './FilterDropdown';

import Button from '../shared/Button';
import './browse.css';

const shortcuts = [
  ['Text generation', 'text-generation'], ['Text classification', 'text-classification'],
  ['Image classification', 'image-classification'], ['Transcribe audio', 'automatic-speech-recognition'],
  ['Generate images', 'text-to-image'],
];

// Keep search continuation and client filters across navigation, without storing Hub cursors on disk.
const useCatalog = create(() => ({ fits: false, trainable: false, next: null as string | null, key: '', scroll: 0, pageEnds: [] as number[] }));

// A token change invalidates cached pages, including when Settings is mounted instead.
useAppStore.subscribe((state, previous) => {
  if (state.settings.hfToken !== previous.settings.hfToken) useCatalog.setState({key: '', next: null, scroll: 0});
});

export default function BrowseView() {
  const models = useAppStore(s => s.models);
  const loading = useAppStore(s => s.modelsLoading);
  const error = useAppStore(s => s.modelsError);
  const search = useAppStore(s => s.searchQuery);
  const pipeline = useAppStore(s => s.pipelineFilter);
  const size = useAppStore(s => s.sizeFilter);
  const sort = useAppStore(s => s.sortFilter);
  const hfToken = useAppStore(s => s.settings.hfToken);
  const totalRam = useAppStore(s => s.systemInfo.totalRam);
  const drafts = useAppStore(s => s.workspaceDrafts);
  const cache = useAppStore(s => s.modelCache);
  const { setPipelineFilter, setSortFilter, setSizeFilter } = useAppStore.getState();
  const {fits, trainable, next, pageEnds} = useCatalog();
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const key = JSON.stringify([search, pipeline, sort]);
  const prioritizeFit = Boolean(totalRam && !search && sort === 'trendingScore');

  const load = useCallback(async (cursor: string | null) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    if (!cursor) {
      scrollRef.current?.scrollTo(0, 0);
      useCatalog.setState({ key: '', next: null, pageEnds: [] });
    }
    useAppStore.setState({ modelsLoading: true, modelsError: null, ...(!cursor && { models: [] }) });
    try {
      const page = await fetchModelPage({search, pipeline_tag: pipeline ?? undefined, sort, cursor: cursor ?? undefined}, hfToken, controller.signal);
      if (controller.signal.aborted) return;
      const existing = cursor ? useAppStore.getState().models : [];
      const ids = new Set(existing.map(m => m.modelId));
      const fresh = page.models.filter(m => !ids.has(m.modelId));
      const continuation = page.next !== cursor ? page.next : null;
      useCatalog.setState(s => ({key, next: continuation, pageEnds: [...s.pageEnds, existing.length + fresh.length]}));
      useAppStore.setState(s => ({
        models: existing.concat(fresh),
        modelsPage: cursor ? s.modelsPage + 1 : 0,
        modelsHasMore: Boolean(continuation),
        modelsLoading: false,
      }));
    } catch {
      if (!controller.signal.aborted) {
        useAppStore.setState({modelsLoading: false, modelsError: 'Couldn’t load Hugging Face models. Check your connection or token.'});
      }
    }
  }, [hfToken, key, pipeline, search, sort]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    const catalog = useCatalog.getState();
    if (catalog.key === key && el) el.scrollTop = catalog.scroll;
    else void load(null);
    return () => {
      abortRef.current?.abort();
      useCatalog.setState({scroll: el?.scrollTop ?? 0});
      if (useAppStore.getState().modelsLoading) useAppStore.setState({ modelsLoading: false });
    };
  }, [key, load]);

  // Detail responses include precise file sizes for recently inspected checkpoints.
  const visible = useMemo(() => {
    const loaded = models.map(model => cache[model.modelId] ?? model);
    const options = {totalRam, fits: fits && !!totalRam, trainable, size, prioritizeFit, drafts};
    // Keep previously rendered cards in place as the user scrolls into another page.
    if (!prioritizeFit || pageEnds.length < 2) return discover(loaded, options);
    return pageEnds.flatMap((end, i) => discover(loaded.slice(pageEnds[i - 1] ?? 0, end), options));
  }, [models, cache, totalRam, fits, trainable, size, prioritizeFit, drafts, pageEnds]);

  function filter(changes: Partial<{fits: boolean; trainable: boolean}>, newSize = size) {
    scrollRef.current?.scrollTo(0, 0);
    useCatalog.setState(changes);
    if (newSize !== size) setSizeFilter(newSize);
  }

  return (
    <section className={totalRam?"catalog has-ram":"catalog"} aria-label="Discover models">
      <div className="catalog-controls">
        <div className="catalog-heading">
          <h1>Model index</h1>
          <span>{totalRam ? formatBytes(totalRam) + ' RAM · Inference estimates only' : 'Hugging Face catalog'}</span>
        </div>
        <div className="catalog-tools">
          <SearchBar />
          <FilterDropdown options={PIPELINE_OPTIONS} value={pipeline ?? ''} onChange={v => setPipelineFilter(v || null)} placeholder="Pipeline" />
          <FilterDropdown options={SIZE_OPTIONS} value={size ?? ''} onChange={v => filter({}, v || null)} placeholder="Model size" />
          <FilterDropdown options={SORT_OPTIONS} value={sort} onChange={v => setSortFilter(v as typeof sort)} placeholder="Sort by" />
        </div>
        <div className="catalog-tasks" role="group" aria-label="Quick filters">
          <button aria-pressed={fits && !!totalRam} disabled={!totalRam} onClick={() => filter({fits: !fits})}
            title="Estimated inference memory below 60% of system RAM">
            <MemoryStick size={16} strokeWidth={1.5} /> Fits RAM
          </button>
          <button aria-pressed={trainable} onClick={() => filter({trainable: !trainable})}
            title="Likely training candidates based on task and checkpoint files. Verify architecture and memory in Lab.">
            <FlaskConical size={16} strokeWidth={1.5} /> Training candidates
          </button>
          {shortcuts.map(([label, tag]) => (
            <button key={tag} aria-pressed={pipeline === tag} onClick={() => setPipelineFilter(pipeline === tag ? null : tag)}>
              {pipeline === tag && <Check size={14} strokeWidth={1.5} />}{label}
            </button>
          ))}
        </div>
      </div>
      <div ref={scrollRef} className="catalog-results" onScroll={e => {
        const el = e.currentTarget;
        if (next && !error && !useAppStore.getState().modelsLoading && el.scrollHeight - el.scrollTop - el.clientHeight < 200) void load(next);
      }}>
        <div className="catalog-summary" role="status">
          {loading ? 'Loading models…' : visible.length + ' of ' + models.length + ' loaded'}
          {prioritizeFit && !fits && ' · RAM fit first on each page'}
          {trainable && ' · File and task match only. Lab checks compatibility.'}
        </div>
        {!!visible.length && <div className="catalog-grid">
          <div className="model-row model-columns" aria-hidden="true"><span>Model / Publisher</span><span>Task</span><span>Downloads</span><span>Size</span><span>Est. RAM</span>{!!totalRam&&<span>Fit</span>}</div>
          {visible.map(model => <ModelCard key={model.modelId ?? model.id} model={model} totalRam={totalRam} />)}
        </div>}
        {error && <div className="catalog-notice" role="alert">
          <AlertCircle size={18} strokeWidth={1.5} /> {error}
          <Button variant="secondary" icon={<RefreshCw size={16} strokeWidth={1.5} />} onClick={() => void load(next)}>Retry</Button>
        </div>}
        {!loading && !error && !visible.length && (
          <div className="catalog-notice">
            {models.length ? 'No matches in the loaded results.' : 'No models found. Try another model name or task.'}
            {(size || fits || trainable) && <Button onClick={() => filter({fits: false, trainable: false}, null)}>Clear local filters</Button>}
          </div>
        )}
        {loading && <div className="catalog-grid" aria-hidden>
          {Array.from({ length: models.length ? 3 : 6 }).map((_, i) => <div className="skeleton" key={i} />)}
        </div>}
        {!loading && !error && next && <div className="catalog-more">
          <Button variant="secondary" onClick={() => void load(next)}>Load more</Button>
        </div>}
      </div>
    </section>
  );
}
