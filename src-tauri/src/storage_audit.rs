//! Read-only Library inventory. The default pass reads metadata only, except
//! for the small files describing each cache or training run.
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::Read,
    path::{Path, PathBuf},
};
use tauri::{AppHandle, Manager};

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct Inventory {
    models: Vec<Cache>,
    artifacts: Vec<Artifact>,
    cache_bytes: u64,
    lab_bytes: u64,
    linked_bytes: u64,
    duplicate_bytes: u64,
    duplicates: Vec<Duplicate>,
    skipped: u64,
    hard_link_aware: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Cache {
    id: String,
    path: PathBuf,
    bytes: u64,
    pipeline: String,
    prepared: u64,
    gguf: bool,
    dependencies: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Artifact {
    id: String,
    path: PathBuf,
    model: PathBuf,
    task: String,
    name: Option<String>,
    backend: String,
    bytes: u64,
    available: bool,
}

#[derive(Serialize)]
struct Duplicate {
    bytes: u64,
    files: Vec<PathBuf>,
}

#[derive(Default)]
struct Scan {
    report: Inventory,
    // Only populate candidates on explicit request. Never hash on navigation.
    candidates: Option<HashMap<u64, Vec<PathBuf>>>,
    #[cfg(unix)]
    links: std::collections::HashSet<(u64, u64)>,
    dependencies: HashMap<PathBuf, Vec<String>>,
    output_bytes: HashMap<PathBuf, u64>,
}

fn regular(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return false;
        } // junction or other reparse point
    }
    !meta.is_symlink()
}

fn directory(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|m| m.is_dir() && regular(&m))
}

fn info(path: &Path) -> Option<Value> {
    let m = path.symlink_metadata().ok()?;
    if !regular(&m) || !m.is_file() || m.len() > 8_500_000 {
        return None;
    }
    serde_json::from_reader(std::io::BufReader::new(fs::File::open(path).ok()?)).ok()
}

fn fingerprint(path: &Path, size: u64, buf: &mut [u8]) -> Option<[u8; 32]> {
    if !regular(&path.symlink_metadata().ok()?) {
        return None;
    }
    let mut file = fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != size {
        return None;
    }
    let mut remaining = size;
    let mut hash = Sha256::new();
    while remaining > 0 {
        let len = remaining.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..len]).ok()?;
        hash.update(&buf[..len]);
        remaining -= len as u64;
    }
    let after = file.metadata().ok()?;
    if meta.modified().ok() != after.modified().ok() || after.len() != size {
        return None;
    }
    Some(hash.finalize().into())
}

impl Scan {
    fn children(&mut self, path: &Path, mut visit: impl FnMut(&mut Self, &Path, fs::Metadata)) {
        let Ok(entries) = fs::read_dir(path) else {
            self.report.skipped += 1;
            return;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                self.report.skipped += 1;
                continue;
            };
            // DirEntry::metadata does not follow symbolic links.
            let Ok(meta) = entry.metadata() else {
                self.report.skipped += 1;
                continue;
            };
            if regular(&meta) {
                visit(self, &entry.path(), meta);
            }
        }
    }

    // Return the logical size of this folder. For totals, adjust for linked
    // files once across the entire inventory so individual rows stay meaningful.
    fn measure(&mut self, dir: &Path, depth: usize) -> u64 {
        if depth > 48 {
            self.report.skipped += 1;
            return 0;
        }
        let mut size = 0;
        self.children(dir, |scan, path, meta| {
            if meta.is_dir() {
                let bytes = scan.measure(path, depth + 1);
                if depth == 0
                    && matches!(
                        path.file_name().and_then(|s| s.to_str()),
                        Some("model" | "adapter")
                    )
                {
                    scan.output_bytes.insert(path.to_owned(), bytes);
                }
                size += bytes;
            } else if meta.is_file() {
                size += meta.len();
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if meta.nlink() > 1 && !scan.links.insert((meta.dev(), meta.ino())) {
                        scan.report.linked_bytes += meta.len();
                        return;
                    }
                }
                if let Some(candidates) = scan.candidates.as_mut() {
                    if meta.len() >= 1024 * 1024 {
                        candidates
                            .entry(meta.len())
                            .or_default()
                            .push(path.to_owned());
                    }
                }
            }
        });
        size
    }

    fn run(&mut self, path: &Path) {
        let id = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let Some(status) = info(&path.join("status.json")) else {
            return;
        };
        if (status["action"] != "train" && status["action"] != "preferences") || status["id"] != id
        {
            return;
        }
        let Some(manifest) = info(&path.join("manifest.json")) else {
            return;
        };
        let Some(base) = manifest["model"]["path"].as_str() else {
            return;
        };
        let model = PathBuf::from(base);
        let checkpoint = path.join("adapter");
        if directory(&checkpoint)
            && (checkpoint.join("adapters.safetensors").is_file()
                || checkpoint.join("adapter_model.safetensors").is_file())
        {
            if let Ok(key) = model.canonicalize() {
                self.dependencies.entry(key).or_default().push(id.clone());
            }
        }
        if status["status"] != "completed" || manifest["status"] != "trained" {
            return;
        }
        let task = manifest["task"].as_str().unwrap_or("text-generation");
        let adapter = task == "text-generation";
        let artifact = path.join(if adapter { "adapter" } else { "model" });
        let present = directory(&artifact);
        let available = present
            && if adapter {
                directory(&model)
                    && (artifact.join("adapters.safetensors").is_file()
                        || artifact.join("adapter_model.safetensors").is_file())
            } else {
                artifact.join("config.json").is_file()
                    && (artifact.join("model.safetensors").is_file()
                        || artifact.join("model.safetensors.index.json").is_file())
            };
        // The whole run (including data, logs and any resume state) is
        // accounted for separately. Just sum logical bytes here.
        let bytes = self.output_bytes.remove(&artifact).unwrap_or_default();
        self.report.artifacts.push(Artifact {
            id,
            path: artifact,
            model,
            task: task.to_owned(),
            name: status["name"].as_str().map(str::to_owned),
            backend: manifest["backend"].as_str().unwrap_or("torch").to_owned(),
            bytes,
            available,
        });
    }

    fn models(&mut self, root: &Path, parent: &Path, depth: usize) {
        if depth > 16 {
            self.report.skipped += 1;
            return;
        }
        self.children(parent, |scan, path, meta| {
            if !meta.is_dir()
                || path
                    .file_name()
                    .is_some_and(|s| s.to_string_lossy().starts_with('.'))
            {
                return;
            }
            let cache = path.join(".weights");
            if !directory(&cache) {
                scan.models(root, path, depth + 1);
                return;
            }
            let bytes = scan.measure(&cache, 0);
            scan.report.cache_bytes += bytes;
            let marker = cache.join(".huggingbox_complete");
            let Some(record) = info(&marker) else {
                return;
            };
            if !super::cache_ready(&cache, None, None) {
                return;
            }
            let Ok(relative) = path.strip_prefix(root) else {
                return;
            };
            let id = relative.to_string_lossy().replace('\\', "/");
            if super::validate_model_id(&id).is_err() {
                return;
            }
            let mut dependencies = vec![];
            for base in [path, &cache] {
                if let Ok(key) = base.canonicalize() {
                    if let Some(ids) = scan.dependencies.get(&key) {
                        dependencies.extend(ids.iter().cloned());
                    }
                }
            }
            let prepared = marker
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |t| t.as_secs());
            let metadata = info(&cache.join("huggingbox-model.json")).unwrap_or_default();
            scan.report.models.push(Cache {
                id,
                path: path.to_owned(),
                bytes,
                prepared,
                gguf: record["gguf"].as_str().is_some_and(|s| !s.is_empty()),
                pipeline: metadata["pipeline_tag"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_owned(),
                dependencies,
            });
        });
    }

    fn verify(&mut self) {
        let Some(candidates) = self.candidates.take() else {
            return;
        };
        let mut buf = vec![0; 256 * 1024];
        for (size, paths) in candidates {
            if paths.len() < 2 {
                continue;
            }
            let mut groups: HashMap<_, Vec<PathBuf>> = HashMap::new();
            for path in paths {
                match fingerprint(&path, size, &mut buf) {
                    Some(digest) => groups.entry(digest).or_default().push(path),
                    None => self.report.skipped += 1,
                }
            }
            for mut files in groups.into_values().filter(|g| g.len() > 1) {
                files.sort();
                let bytes = (files.len() as u64 - 1) * size;
                self.report.duplicate_bytes += bytes;
                self.report.duplicates.push(Duplicate { bytes, files });
            }
        }
        self.report
            .duplicates
            .sort_by_key(|d| std::cmp::Reverse(d.bytes));
    }
}

fn inventory(storage: &Path, runs: &Path, verify: bool) -> Inventory {
    let mut scan = Scan {
        candidates: verify.then(HashMap::new),
        ..Default::default()
    };
    scan.report.hard_link_aware = cfg!(unix);
    if directory(runs) {
        scan.children(runs, |s, path, meta| {
            if meta.is_dir() {
                let bytes = s.measure(path, 0);
                s.report.lab_bytes += bytes;
                s.run(path);
            }
        });
    }
    if directory(storage) {
        scan.models(storage, storage, 0);
    }
    scan.verify();
    scan.report.artifacts.sort_by(|a, b| b.id.cmp(&a.id));
    scan.report
        .models
        .sort_by(|a, b| b.prepared.cmp(&a.prepared));
    scan.report
}

/// Recheck against live disk state after the confirmation dialog. The user
/// may have trained a new adapter since the Library was last refreshed.
pub fn check_removal(app: &AppHandle, storage: &str, id: &str) -> Result<(), String> {
    let cache = super::model_cache_dir(storage, id)?;
    let runs = app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("lab/runs");
    removable(&cache, &runs)
}

fn removable(cache: &Path, runs: &Path) -> Result<(), String> {
    if !directory(cache) || !super::cache_ready(cache, None, None) {
        return Err("The managed cache has changed or is unavailable. Refresh the library.".into());
    }
    let cache = cache.canonicalize().map_err(|e| e.to_string())?;
    if !runs.try_exists().map_err(|e| e.to_string())? {
        return Ok(());
    }
    for entry in fs::read_dir(runs).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if !directory(&path) {
            continue;
        }
        let adapter = path.join("adapter");
        if !directory(&adapter)
            || !(adapter.join("adapters.safetensors").is_file()
                || adapter.join("adapter_model.safetensors").is_file())
        {
            continue;
        }
        let manifest = info(&path.join("manifest.json"))
            .ok_or("Cannot verify adapter dependencies. Check the Lab run files.")?;
        let base = Path::new(
            manifest["model"]["path"]
                .as_str()
                .ok_or("Missing base model in Lab manifest.")?,
        );
        if let Ok(base) = base.canonicalize() {
            if base.starts_with(&cache) || cache.parent() == Some(base.as_path()) {
                return Err(
                    "A saved Lab adapter depends on these weights. Keep its base model available."
                        .into(),
                );
            }
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn storage_report(
    app: AppHandle,
    storage_path: String,
    verify: bool,
) -> Result<Value, String> {
    let storage = PathBuf::from(super::expand_home_dir(&storage_path));
    if !storage.is_absolute() {
        return Err("Choose an absolute model storage folder in Settings.".into());
    }
    let runs = app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("lab/runs");
    tokio::task::spawn_blocking(move || serde_json::to_value(inventory(&storage, &runs, verify)))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hb-storage-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }
    #[test]
    fn inventory_links_the_adapter_and_validates_content() {
        let temp = fixture();
        let root = temp.join("models");
        let runs = temp.join("runs");
        let base = root.join("org/id/.weights");
        let run = runs.join("12-3");
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(run.join("adapter")).unwrap();
        let bytes = 1024 * 1024;
        fs::write(base.join("weight"), vec![1; bytes]).unwrap();
        fs::write(
            base.join(".huggingbox_complete"),
            json!({"schema":1,"files":[{"path":"weight","size":bytes}]}).to_string(),
        )
        .unwrap();
        fs::write(
            run.join("manifest.json"),
            json!({"model":{"path":base},"status":"trained"}).to_string(),
        )
        .unwrap();
        fs::write(
            run.join("status.json"),
            json!({"id":"12-3","action":"train","status":"completed"}).to_string(),
        )
        .unwrap();
        fs::write(
            run.join("adapter/adapter_model.safetensors"),
            vec![1; bytes],
        )
        .unwrap();
        fs::write(run.join("other"), vec![2; bytes]).unwrap();
        assert!(removable(&base, &runs).is_err());
        let basic = inventory(&root, &runs, false);
        assert_eq!(basic.models[0].dependencies, vec!["12-3"]);
        assert_eq!(basic.artifacts[0].bytes, bytes as u64);
        assert!(basic.artifacts[0].available);
        assert_eq!(basic.duplicate_bytes, 0);
        let verified = inventory(&root, &runs, true);
        assert_eq!(verified.duplicate_bytes, bytes as u64);
        assert_eq!(verified.duplicates[0].files.len(), 2);
        assert!(verified.lab_bytes > 2 * bytes as u64);
        fs::remove_file(run.join("adapter/adapter_model.safetensors")).unwrap();
        assert!(removable(&base, &runs).is_ok());
        fs::remove_dir_all(temp).unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn skips_link_cycles_and_counts_linked_files_once() {
        let temp = fixture();
        let run = temp.join("runs/1");
        fs::create_dir_all(&run).unwrap();
        fs::write(run.join("a"), vec![0; 1024 * 1024]).unwrap();
        fs::hard_link(run.join("a"), run.join("b")).unwrap();
        std::os::unix::fs::symlink(&run, run.join("recursive")).unwrap();
        let report = inventory(&temp.join("models"), &temp.join("runs"), true);
        assert_eq!(report.linked_bytes, 1024 * 1024);
        assert_eq!(report.lab_bytes, 2 * 1024 * 1024);
        assert_eq!(report.duplicate_bytes, 0);
        fs::remove_dir_all(temp).unwrap();
    }
}
