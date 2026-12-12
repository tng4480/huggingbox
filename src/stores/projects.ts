import { create } from 'zustand';
import { useStudio } from './studio';

export interface Project {
  id: string;
  name: string;
  notes: string;
  archived?: boolean;
}
const key = 'huggingbox-projects-v1';
const base: Project = { id: 'default', name: 'My workspace', notes: '' };
function load() {
  try {
    const parsed = JSON.parse(localStorage.getItem(key) || '{}');
    if (
      Array.isArray(parsed.projects) &&
      parsed.projects.some((p: Project) => p.id === 'default') &&
      parsed.projects.every(
        (p: Project) =>
          typeof p.name === 'string' && typeof p.notes === 'string' && /^[a-z0-9-]+$/.test(p.id),
      )
    ) {
      return {
        projects: parsed.projects as Project[],
        active: parsed.projects.some((p: Project) => p.id === parsed.active && !p.archived)
          ? (parsed.active as string)
          : 'default',
      };
    }
  } catch {
    /* no readable project index */
  }
  return { projects: [base], active: base.id };
}
const initial = load();
useStudio.setState({ projectId: initial.active });
export const useProjects = create<{ projects: Project[]; error: string }>(() => ({
  projects: initial.projects,
  error: '',
}));

function commit(projects: Project[], active: string) {
  try {
    localStorage.setItem(key, JSON.stringify({ projects, active }));
  } catch {
    useProjects.setState({ error: 'Project storage is full. Free space before editing your projects.' });
    return false;
  }
  useProjects.setState({ projects, error: '' });
  if (active !== useStudio.getState().projectId) useStudio.setState({ projectId: active, incoming: {} });
  return true;
}
export function selectProject(id: string) {
  const { projects } = useProjects.getState();
  return projects.some((p) => p.id === id && !p.archived) && commit(projects, id);
}
export function saveProject(input: Project) {
  const name = input.name.trim().slice(0, 72);
  if (!name) return false;
  const { projects } = useProjects.getState();
  if (projects.some((p) => p.id !== input.id && p.name.toLowerCase() === name.toLowerCase())) {
    useProjects.setState({ error: 'Choose a unique project name.' });
    return false;
  }
  const id = input.id || crypto.randomUUID();
  const next = { ...input, id, name, notes: input.notes.slice(0, 2000) };
  return commit(input.id ? projects.map((p) => (p.id === id ? next : p)) : [...projects, next], id);
}
export function toggleArchive(id: string) {
  if (id === 'default') return;
  const active = useStudio.getState().projectId;
  commit(
    useProjects.getState().projects.map((p) => (p.id === id ? { ...p, archived: !p.archived } : p)),
    id === active ? 'default' : active,
  );
}
