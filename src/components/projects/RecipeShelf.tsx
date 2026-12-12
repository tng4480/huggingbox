import { useRef, useState } from 'react';
import { Download, Upload } from 'lucide-react';
import { parseRecipe } from '../experiments/recipe';
import { openStudio } from '../../stores/studio';
import { exportText } from '../../services/exportFile';

type Recipe = ReturnType<typeof parseRecipe>;
type Saved = { name: string; recipe: Recipe };
const key = 'huggingbox-recipe-shelf-v1';
function portable(recipe: Recipe) {
  return JSON.stringify({ format: 'huggingbox.training/1', ...recipe }, null, 2);
}
function load(): Saved[] {
  try {
    const stored = JSON.parse(localStorage.getItem(key) || '[]');
    return stored.map((v: Saved) => ({ name: String(v.name), recipe: parseRecipe(portable(v.recipe)) }));
  } catch {
    return [];
  }
}
export default function RecipeShelf() {
  const [items, setItems] = useState(load);
  const [error, setError] = useState('');
  const [selected, select] = useState<number>();
  const file = useRef<HTMLInputElement>(null);
  const save = (rows: Saved[]) => {
    try {
      localStorage.setItem(key, JSON.stringify(rows));
      setItems(rows);
      setError('');
      select(undefined);
    } catch {
      setError('Unable to save recipe. Check local storage.');
    }
  };
  async function add(input: File) {
    try {
      if (input.size > 65536) throw Error('Choose a training recipe smaller than 64 KB.');
      const recipe = parseRecipe(await input.text());
      if (items.some((i) => portable(i.recipe) === portable(recipe)))
        throw Error('This recipe is already in the library.');
      save([{ name: input.name.replace(/\.json$/i, '').slice(0, 100), recipe }, ...items]);
    } catch (e) {
      setError(String(e));
    }
  }
  return (
    <section>
      <div className="projects-row">
        <h2>Shared recipes</h2>
        <input
          hidden
          type="file"
          accept=".json"
          ref={file}
          onChange={(e) => {
            const f = e.currentTarget.files?.[0];
            if (f) void add(f);
            e.currentTarget.value = '';
          }}
        />
        <button onClick={() => file.current?.click()}>
          <Upload /> Add recipe
        </button>
      </div>
      <p>
        Collect training recipes from other people or your own Experiments exports. This library stays on
        this device. Only settings and fingerprints are shared when you export.
      </p>
      {error && <p role="alert">{error}</p>}
      {items.map(({ name, recipe }, i) => (
        <div key={name + i}>
          <div className="projects-list">
            <strong>{name}</strong>
            <span>
              {recipe.settings.task} · {recipe.settings.steps} steps
            </span>
            <button onClick={() => select(selected === i ? undefined : i)}>Review</button>
            <button
              onClick={() =>
                void exportText('recipe.json', portable(recipe)).catch((e) => setError(String(e)))
              }
            >
              <Download /> Export
            </button>
          </div>
          {selected === i && (
            <div className="projects-list">
              <p>
                {recipe.settings.backend} · Rate {recipe.settings.learning_rate} · Batch{' '}
                {recipe.settings.batch_size} · Split seed {recipe.settings.split_seed}.{' '}
                {recipe.requiresCheckpoint ? 'Requires the original checkpoint. ' : ''}Applying replaces
                this task’s Lab draft. Choose the matching model and dataset in Lab.
              </p>
              <button
                onClick={() =>
                  openStudio('lab', {
                    model: '',
                    dataset: '',
                    task: recipe.settings.task,
                    backend: recipe.settings.backend,
                    config: {
                      ...recipe.settings,
                      expected_model_sha256: recipe.model,
                      expected_dataset_sha256: recipe.dataset,
                      expected_split_id: recipe.split,
                    },
                  })
                }
              >
                Apply to Lab
              </button>
              <button onClick={() => save(items.filter((_, j) => j !== i))}>Remove from library</button>
            </div>
          )}
        </div>
      ))}
    </section>
  );
}
