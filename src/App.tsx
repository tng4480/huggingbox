import { useEffect, useRef, useState, lazy, Suspense } from 'react';
import './App.css';
import { useAppStore } from './stores/appStore';
import { useSystemInfo } from './hooks/useSystemInfo';
import { loadSettingsFromFile, saveSettingsToFile } from './services/settingsStorage';
import { useLabStatus } from './hooks/useLabStatus';
import { useExecution } from './hooks/useExecution';
import HeaderBar from './components/layout/HeaderBar';
import StatusBar from './components/layout/StatusBar';
import ErrorBoundary from './components/shared/ErrorBoundary';
import BrowseView from './components/browse/BrowseView';
import { useStudio } from './stores/studio';
import './components/layout/navigation.css';
import './styles/notebook.css';

const views = {
  browse: BrowseView,
  'model-detail': lazy(() => import('./components/detail/ModelDetailView')),
  'my-models': lazy(() => import('./components/my-models/MyModelsView')),
  lab: lazy(() => import('./components/lab/LabView')),
  settings: lazy(() => import('./components/settings/SettingsView')),
  arena: lazy(() => import('./components/arena/ArenaView')),
  playground: lazy(() => import('./components/playground/PlaygroundView')),
  datasets: lazy(() => import('./components/datasets/DatasetsView')),
  experiments: lazy(() => import('./components/experiments/ExperimentsView')),
  deploy: lazy(() => import('./components/deploy/DeployView')),
  explore: lazy(() => import('./components/explore/ExploreView')),
  portable: lazy(() => import('./components/portable/PortableView')),
  preferences: lazy(() => import('./components/preferences/PreferencesView')),
  projects: lazy(() => import('./components/projects/ProjectsView')),
};

export default function App() {
  const currentView = useAppStore((s) => s.currentView);
  const projectId = useStudio((s) => s.projectId);
  const View = views[currentView];
  const theme = useAppStore((s) => s.settings.theme);
  const settings = useAppStore((s) => s.settings);
  const updateSettings = useAppStore((s) => s.updateSettings);
  const [storageWarning, setStorageWarning] = useState(false);
  useEffect(() => {
    const warn = () => setStorageWarning(true);
    window.addEventListener('workspace-full', warn);
    return () => window.removeEventListener('workspace-full', warn);
  }, []);
  const settingsHydratedRef = useRef(false);

  // Initialise system info polling via Tauri
  useSystemInfo();
  useExecution();
  useLabStatus();

  // Load persisted app settings from app-data on startup
  useEffect(() => {
    let mounted = true;

    void (async () => {
      try {
        const stored = await loadSettingsFromFile();
        if (mounted && stored) {
          updateSettings(stored);
        }
      } catch (error) {
        console.warn('[HuggingBox] Failed to load settings:', error);
      } finally {
        settingsHydratedRef.current = true;
      }
    })();

    return () => {
      mounted = false;
      settingsHydratedRef.current = false;
    };
  }, [updateSettings]);

  // Persist settings whenever user changes them
  useEffect(() => {
    if (!settingsHydratedRef.current) return;

    const timeout = setTimeout(() => {
      void saveSettingsToFile(settings).catch((error) => {
        console.warn('[HuggingBox] Failed to save settings:', error);
      });
    }, 200);

    return () => clearTimeout(timeout);
  }, [settings]);

  // Apply theme to <html> element
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  return (
    <ErrorBoundary>
      <div className="app-shell">
        <HeaderBar />
        <main className="app-main">
          {storageWarning && (
            <div className="studio-storage" role="alert">
              Workspace storage is full. Export your draft before closing.
              <button onClick={() => setStorageWarning(false)}>Dismiss</button>
            </div>
          )}
          <ErrorBoundary key={projectId + ':' + currentView}>
            <Suspense
              fallback={
                <p role="status" className="studio-loading">
                  Opening workspace…
                </p>
              }
            >
              <View />
            </Suspense>
          </ErrorBoundary>
        </main>
        <StatusBar />
      </div>
    </ErrorBoundary>
  );
}
