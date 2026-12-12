import { Terrain, Figure } from './Figures';
import RecipeShelf from './RecipeShelf';
import { useState } from 'react';
import { ArrowUpRight, Archive, ArchiveRestore, Pencil, Plus } from 'lucide-react';
import { openStudio, useStudio } from '../../stores/studio';
import {
  useProjects,
  saveProject,
  selectProject,
  toggleArchive,
  type Project,
} from '../../stores/projects';
import { sample, serialize } from '../datasets/dataset';
import './projects.css';

const prompts = sample.rows
  .map(({ input, target }) =>
    JSON.stringify({
      prompt:
        'Return one category (Access, Billing or Delivery) for this support request. Reply with the category only.\n' +
        input,
      completion: target,
    }),
  )
  .join('\n');
const recipes = [
  {
    name: 'Map text clusters',
    label: 'No model needed',
    text: 'Explore a small collection of documents and see how shared words shape similarity.',
    launch: () => openStudio('explore'),
  },
  {
    name: 'Train a ticket classifier',
    label: '30 labelled examples',
    text: 'Review support requests, save a version and send it to Model Lab for head-only training.',
    launch: () =>
      openStudio('datasets', { task: sample.task, dataset: serialize(sample.task, sample.rows) }),
  },
  {
    name: 'Compare two prompts',
    label: 'Exact match',
    text: 'Use the same model twice with different system instructions. Review which requests change category.',
    launch: () => openStudio('arena', { task: 'text-generation', dataset: prompts }),
  },
  {
    name: 'Generate training pairs',
    label: 'Teacher model',
    text: 'Choose a language model, generate answers in a batch, then review them in Datasets.',
    launch: () =>
      openStudio('playground', {
        task: 'text-generation',
        dataset: prompts
          .split('\n')
          .filter((_, i) => i % 10 < 2)
          .map((s) => JSON.stringify({ prompt: JSON.parse(s).prompt }))
          .join('\n'),
      }),
  },
];
export default function ProjectsView() {
  const id = useStudio((s) => s.projectId);
  const { projects, error } = useProjects();
  const active = projects.find((p) => p.id === id) || projects[0];
  const [edit, setEdit] = useState<Project>();
  const [archive, setArchive] = useState(false);
  return (
    <div className="projects-page">
      <div>
        <div className="projects-hero">
          <div>
            <small>Project notebook</small>
            <h1>{active.name}</h1>
            <p>{active.notes || 'Start an experiment or pick up a saved run.'}</p>
          </div>
          <div className="project-actions">
            <button onClick={() => setEdit({ ...active })}>
              <Pencil /> Edit
            </button>
            <button
              className="projects-primary"
              onClick={() => setEdit({ id: '', name: '', notes: '' })}
            >
              <Plus /> New project
            </button>
            <button onClick={() => openStudio('experiments')}>
              View runs <ArrowUpRight />
            </button>
          </div>
          <Terrain />
        </div>
        {error && <p role="alert">{error}</p>}
        {edit && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (saveProject(edit)) setEdit(undefined);
            }}
          >
            <label>
              Project name
              <input
                autoFocus
                required
                maxLength={72}
                value={edit.name}
                onChange={(e) => setEdit({ ...edit, name: e.target.value })}
              />
            </label>
            <label>
              What are you testing?
              <textarea
                rows={3}
                maxLength={2000}
                value={edit.notes}
                onChange={(e) => setEdit({ ...edit, notes: e.target.value })}
              />
            </label>
            <button type="submit" disabled={!edit.name.trim()} className="projects-primary">
              Save project
            </button>
            <button type="button" onClick={() => setEdit(undefined)}>
              Cancel
            </button>
          </form>
        )}
        <h2 className="starter-heading">Starter experiments</h2>
        <div className="projects-grid">
          {recipes.map(({ name, label, text, launch }, index) => (
            <button key={name} onClick={launch}>
              <Figure index={index} />
              <small>
                Fig. 0{index + 1} &nbsp; / &nbsp; {label}
              </small>
              <strong>
                {name} <ArrowUpRight />
              </strong>
              <p>{text}</p>
            </button>
          ))}
        </div>
        <div className="project-bottom">
          <section>
            <div className="projects-row">
              <h2>{archive ? 'Archived projects' : 'Your projects'}</h2>
              <button onClick={() => setArchive(!archive)}>
                {archive ? 'Show current' : 'View archive'}
              </button>
            </div>
            {projects
              .filter((p) => !!p.archived === archive)
              .map((p) => (
                <div className="projects-list" key={p.id}>
                  <strong>{p.name}</strong>
                  {p.id === id ? (
                    <small>ACTIVE</small>
                  ) : (
                    !archive && <button onClick={() => selectProject(p.id)}>Open</button>
                  )}
                  {p.id !== 'default' && (
                    <button onClick={() => toggleArchive(p.id)}>
                      {archive ? (
                        <>
                          <ArchiveRestore /> Restore
                        </>
                      ) : (
                        <>
                          <Archive /> Archive
                        </>
                      )}
                    </button>
                  )}
                </div>
              ))}
            {archive && !projects.some((p) => p.archived) && <p>No archived projects.</p>}
          </section>
          <RecipeShelf />
        </div>
      </div>
    </div>
  );
}
