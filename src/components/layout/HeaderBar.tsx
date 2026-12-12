import { useEffect, useRef, useState } from 'react';
import { ChevronDown, Search, Moon, Sun, Settings, ArrowUpRight, X } from 'lucide-react';
import { useAppStore } from '../../stores/appStore';
import { useStudio, type StudioView } from '../../stores/studio';
import { selectProject, useProjects } from '../../stores/projects';
import './navigation.css';

const primary = [
  ['projects', 'Projects'],
  ['browse', 'Discover'],
  ['playground', 'Playground'],
  ['datasets', 'Datasets'],
  ['lab', 'Model Lab'],
  ['arena', 'Arena'],
  ['experiments', 'Experiments'],
  ['explore', 'Explore'],
] as const;
const tools = [
  ['my-models', 'Model library'],
  ['preferences', 'Preference training'],
  ['portable', 'GPU bundles'],
  ['deploy', 'Deploy'],
] as const;
const destinations = [...primary, ...tools, ['settings', 'Settings']] as const;
function Mark() {
  return (
    <svg viewBox="0 0 40 40" className="hb-symbol" aria-hidden="true">
      {[0, 60, 120].map((angle) => (
        <ellipse
          key={angle}
          cx="20"
          cy="20"
          rx="18"
          ry="8.3"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          transform={`rotate(${angle} 20 20)`}
        />
      ))}
      <circle cx="20" cy="20" r="3.1" fill="currentColor" />
    </svg>
  );
}
export default function HeaderBar() {
  const current = useAppStore((s) => s.currentView),
    model = useAppStore((s) => s.selectedModelId),
    theme = useAppStore((s) => s.settings.theme);
  const projects = useProjects((s) => s.projects),
    active = useStudio((s) => s.projectId);
  const dialog = useRef<HTMLDialogElement>(null),
    input = useRef<HTMLInputElement>(null),
    menu = useRef<HTMLDetailsElement>(null);
  const nav = useRef<HTMLElement>(null);
  const [q, query] = useState('');
  const matches = destinations.filter(([id, title]) =>
    (title + ' ' + id).toLowerCase().includes(q.trim().toLowerCase()),
  );
  function close() {
    if (menu.current) menu.current.open = false;
    dialog.current?.close();
  }
  function jump() {
    close();
    query('');
    dialog.current?.showModal();
    input.current?.focus();
  }
  function go(id: StudioView) {
    close();
    useAppStore.getState().setCurrentView(id);
  }
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        jump();
      }
      if (e.key === 'Escape' && menu.current?.open) {
        menu.current.open = false;
        menu.current.querySelector('summary')?.focus();
      }
    }
    function dismiss(e: Event) {
      if (menu.current && !menu.current.contains(e.target as Node)) menu.current.open = false;
    }
    window.addEventListener('keydown', key);
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('focusin', dismiss);
    return () => {
      window.removeEventListener('keydown', key);
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('focusin', dismiss);
    };
  }, []);
  useEffect(() => {
    nav.current
      ?.querySelector('[aria-current="page"]')
      ?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [current]);
  const tool = tools.find(([id]) => id === current);
  return (
    <>
      <header className="hb-mast">
        <div className="hb-bar">
          <button className="hb-brand" onClick={() => go('projects')}>
            <Mark />
            HuggingBox
          </button>
          <label className="hb-switch">
            <select
              aria-label="Active project"
              value={active}
              onChange={(e) => {
                if (selectProject(e.target.value)) go('projects');
              }}
            >
              {projects
                .filter((p) => !p.archived)
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
            </select>
            <ChevronDown />
          </label>
          {model && (
            <button
              className="hb-return"
              title={model}
              onClick={() => useAppStore.getState().navigateToModel(model)}
            >
              <span>{model.split('/').pop()}</span>
              <ArrowUpRight />
            </button>
          )}
          <button className="hb-jump" onClick={jump}>
            <Search />
            Jump to <kbd>{navigator.platform.includes('Mac') ? '⌘' : 'Ctrl'} K</kbd>
          </button>
          <button
            className="hb-icon"
            aria-label={'Switch to ' + (theme === 'dark' ? 'light' : 'dark') + ' mode'}
            onClick={() => useAppStore.getState().setTheme(theme === 'dark' ? 'light' : 'dark')}
          >
            {theme === 'dark' ? <Sun /> : <Moon />}
          </button>
          <button
            className="hb-icon"
            aria-current={current === 'settings' ? 'page' : undefined}
            aria-label="Settings"
            onClick={() => go('settings')}
          >
            <Settings />
          </button>
        </div>
        <div className="hb-navigation">
          <nav aria-label="Main navigation" ref={nav}>
            {primary.map(([id, title]) => (
              <button
                key={id}
                aria-current={
                  current === id || (id === 'browse' && current === 'model-detail') ? 'page' : undefined
                }
                onClick={() => go(id)}
              >
                {title}
              </button>
            ))}
          </nav>
          <details ref={menu}>
            <summary className={tool ? 'is-active' : ''}>
              {tool?.[1] || 'Tools'} <ChevronDown />
            </summary>
            <div>
              {tools.map(([id, title]) => (
                <button
                  key={id}
                  aria-current={current === id ? 'page' : undefined}
                  onClick={() => go(id)}
                >
                  {title}
                  <ArrowUpRight />
                </button>
              ))}
            </div>
          </details>
        </div>
      </header>
      <dialog ref={dialog} aria-label="Jump to workspace" className="hb-dialog">
        <div>
          <Search />
          <input
            ref={input}
            aria-label="Find a workspace"
            placeholder="Find a workspace"
            value={q}
            onChange={(e) => query(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && matches[0]) go(matches[0][0]);
            }}
          />
          <button onClick={close} aria-label="Close">
            <X />
          </button>
        </div>
        {matches.map(([id, title]) => (
          <button key={id} onClick={() => go(id)}>
            {title}
            <ArrowUpRight />
          </button>
        ))}
        {matches.length === 0 && <p>No matching workspace</p>}
      </dialog>
    </>
  );
}
