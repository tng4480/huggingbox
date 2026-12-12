//! A candidate holds the shared execution slot only for its current batch.
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
use tauri::{ipc::Channel, AppHandle, Manager, State};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    sync::oneshot,
};

#[derive(Default)]
pub struct ArenaState {
    active: Mutex<Option<(String, oneshot::Sender<()>)>>,
    discard_on_finish: AtomicBool,
    idle: Arc<Mutex<Option<Resident>>>,
}

// Owned pipes + kill_on_drop prevent a stale PID from ever targeting another process.
struct Resident {
    key: Option<Vec<u8>>,
    worker: Runtime,
    parked: Instant,
}
struct Runtime {
    child: tokio::process::Child,
    stdin: Option<tokio::process::ChildStdin>,
    stdout: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    diagnostics: tokio::task::JoinHandle<String>,
}

#[tauri::command]
pub fn arena_release(state: State<'_, ArenaState>) {
    state.release_idle();
}

// Fingerprint the execution configuration and the files that supply the
// checkpoint. Fail closed to a cold load for unavailable or oversized trees.
fn warm_key(config: &Value, python: &Path) -> Option<Vec<u8>> {
    use sha2::{Digest, Sha256};
    if config["keepWarm"] != true || config["prompts"].as_array()?.len() != 1 {
        return None;
    }
    let mut hash = Sha256::new();
    for (name, value) in config.as_object()? {
        if !matches!(name.as_str(), "history" | "prompts") {
            hash.update(serde_json::to_vec(&(name, value)).ok()?);
        }
    }
    let mut targets = vec![python.to_path_buf()];
    if let Some(run) = config["runPath"].as_str() {
        let run = Path::new(run);
        let manifest = run.join("manifest.json");
        let meta = read_metadata(&manifest).ok()?;
        if meta["task"].as_str().unwrap_or("text-generation") != "text-generation" {
            return None;
        }
        targets.extend([
            manifest,
            run.join("adapter"),
            PathBuf::from(meta["model"]["path"].as_str()?),
        ]);
    } else {
        targets.push(PathBuf::from(config["modelPath"].as_str()?));
        if let Some(path) = config["adapterPath"].as_str().filter(|s| !s.is_empty()) {
            targets.push(path.into());
        }
    }
    let mut files = Vec::new();
    for mut target in targets {
        if target.join(".weights").is_dir() {
            target.push(".weights");
        }
        if target.is_dir() {
            for entry in std::fs::read_dir(&target).ok()? {
                let path = entry.ok()?.path();
                if path.is_dir() {
                    if path.ends_with(".cache") {
                        continue;
                    }
                    return None;
                }
                files.push(path);
                if files.len() > 512 {
                    return None;
                }
            }
        }
        files.push(target);
    }
    files.sort();
    for path in files {
        let meta = path.metadata().ok()?;
        hash.update(serde_json::to_vec(&(path, meta.len(), meta.modified().ok()?)).ok()?);
    }
    Some(hash.finalize().to_vec())
}

impl ArenaState {
    async fn checkout(
        &self,
        key: &Option<Vec<u8>>,
        spawn: impl FnOnce() -> Result<Runtime, String>,
    ) -> Result<Runtime, String> {
        let cached = self.idle.lock().unwrap().take();
        if let Some(mut old) = cached {
            if key.is_some() && &old.key == key && old.worker.child.try_wait().ok() == Some(None) {
                return Ok(old.worker);
            }
            // Wait for the process to exit before loading any other weights.
            if let Err(e) = old.worker.child.kill().await {
                if old.worker.child.try_wait().ok().flatten().is_none() {
                    return Err(e.to_string());
                }
            }
        }
        spawn()
    }
    pub fn release_idle(&self) {
        // A user may navigate away while the interactive job is still running.
        let mut slot = self.idle.lock().unwrap();
        self.discard_on_finish.store(true, Ordering::SeqCst);
        slot.take();
    }
    fn park(&self, worker: Runtime, key: Option<Vec<u8>>, lifetime: Duration) {
        let parked = Instant::now();
        let mut idle = self.idle.lock().unwrap();
        if self.discard_on_finish.load(Ordering::SeqCst) {
            return;
        }
        *idle = Some(Resident {
            key,
            worker,
            parked,
        });
        let slot = Arc::downgrade(&self.idle);
        tokio::spawn(async move {
            tokio::time::sleep(lifetime).await;
            if let Some(slot) = slot.upgrade() {
                let mut idle = slot.lock().unwrap();
                if idle.as_ref().is_some_and(|item| item.parked == parked) {
                    idle.take();
                }
            }
        });
    }
    pub fn shutdown(&self) {
        self.release_idle();
        if let Some((_, sender)) = self.active.lock().unwrap().take() {
            let _ = sender.send(());
        }
    }
}

struct Reservation<'a> {
    state: &'a ArenaState,
    busy: &'a AtomicBool,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.state.active.lock().unwrap().take();
        self.busy.store(false, Ordering::SeqCst);
    }
}

#[tauri::command]
pub fn arena_cancel(job_id: String, state: State<'_, ArenaState>) {
    let mut job = state.active.lock().unwrap();
    if job.as_ref().is_some_and(|(id, _)| id == &job_id) {
        if let Some((_, sender)) = job.take() {
            let _ = sender.send(());
        }
    }
}

fn read_metadata(path: &Path) -> Result<Value, String> {
    let file = std::fs::File::open(path).map_err(|_| format!("Missing {}.", path.display()))?;
    if file.metadata().map_err(|e| e.to_string())?.len() > 4_000_000 {
        return Err("Model configuration exceeds 4 MB.".into());
    }
    serde_json::from_reader(file).map_err(|e| e.to_string())
}

fn backend(config: &Value) -> Result<String, String> {
    if let Some(run) = config["runPath"].as_str().filter(|s| !s.is_empty()) {
        let manifest = read_metadata(&Path::new(run).join("manifest.json"))?;
        return Ok(manifest["backend"].as_str().unwrap_or("torch").to_string());
    }
    if let Some(name) = config["backend"].as_str().filter(|s| *s != "auto") {
        return Ok(name.to_string());
    }
    let root = PathBuf::from(
        config["modelPath"]
            .as_str()
            .ok_or("Choose a local checkpoint.")?,
    );
    let path = if root.join(".weights").is_dir() {
        root.join(".weights")
    } else {
        root
    };
    if !path.exists() {
        return Err("Choose an existing local checkpoint.".into());
    }
    if read_metadata(&path.join(".huggingbox_complete"))
        .ok()
        .is_some_and(|marker| marker["runtime"] == "llama_cpp")
    {
        return Ok("gguf".into());
    }
    let metadata = path.join("config.json");
    if !metadata.is_file() {
        return Ok("gguf".into());
    }
    if path
        .to_string_lossy()
        .to_lowercase()
        .contains("mlx-community")
        || read_metadata(&metadata)?["quantization"].is_object()
    {
        return Ok("mlx".into());
    }
    Ok("torch".into())
}

/// A managed GGUF can also be selected as a file deep inside .weights.
fn prepared_environment(config: &Value) -> Option<String> {
    let root = Path::new(config["modelPath"].as_str()?);
    let folder = if root.join(".weights").is_dir() {
        root.join(".weights")
    } else {
        root.ancestors()
            .find(|p| p.ends_with(".weights"))?
            .to_owned()
    };
    let marker = read_metadata(&folder.join(".huggingbox_complete")).ok()?;
    let id = marker["model_id"].as_str()?;
    super::validate_model_id(id).ok()?;
    Some(id.to_string())
}

/// Share already prepared runtimes. Never create an environment or install
/// packages during comparison; a failed request must stay offline.
pub(crate) fn resolve_python(app: &AppHandle, config: &Value) -> Result<PathBuf, String> {
    let name = backend(config)?;
    if !matches!(name.as_str(), "torch" | "mlx" | "gguf") {
        return Err("Unsupported model runtime.".into());
    }
    let lab = super::venv_python_path(
        &app.path()
            .app_data_dir()
            .map_err(|e| e.to_string())?
            .join(format!("lab/env-{name}")),
    );
    if name != "gguf"
        && lab.is_file()
        && (name == "mlx"
            || config["runPath"].as_str().is_some_and(|v| !v.is_empty())
            || config["adapterPath"]
                .as_str()
                .is_some_and(|v| !v.is_empty()))
    {
        return Ok(lab);
    }
    let fallback = prepared_environment(config);
    let env = config["environmentId"]
        .as_str()
        .filter(|v| !v.is_empty())
        .or_else(|| config["modelId"].as_str().filter(|v| !v.is_empty()))
        .or(fallback.as_deref());
    if let Some(id) = env {
        let root = super::effective_venv_root(app, config["envStoragePath"].as_str())?;
        let python = super::venv_python_path(&super::model_venv_dir_from_root(&root, id)?);
        if python.is_file() {
            return Ok(python);
        }
    }
    if name == "gguf" {
        return Err("Prepare this GGUF model in Browse and select the downloaded model to use its llama.cpp environment.".into());
    }
    if lab.is_file() {
        return Ok(lab);
    }
    Err(format!(
        "Prepare the {name} runtime in Lab or prepare the model in Browse first."
    ))
}

fn link_run(config: &mut Value, data: &Path) -> Result<(), String> {
    let request = config.as_object_mut().ok_or("Invalid batch.")?;
    request.remove("runPath");
    if let Some(id) = request
        .get("runId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if !id.chars().all(|c| c.is_ascii_digit() || c == '-') {
            return Err("Invalid training run.".into());
        }
        let path = data.join("lab/runs").join(id);
        request.insert("runPath".into(), json!(path));
    }
    Ok(())
}

#[tauri::command]
pub async fn arena_run(
    app: AppHandle,
    state: State<'_, ArenaState>,
    handle: State<'_, super::ExecutionHandle>,
    job_id: String,
    mut config: Value,
    channel: Channel<Value>,
) -> Result<Vec<Value>, String> {
    let count = config["prompts"]
        .as_array()
        .ok_or("Missing prompts.")?
        .len();
    if !(1..=500).contains(&count) {
        return Err("Choose between 1 and 500 inputs.".into());
    }
    link_run(
        &mut config,
        &app.path().app_data_dir().map_err(|e| e.to_string())?,
    )?;
    let mut input = serde_json::to_vec(&config).map_err(|e| e.to_string())?;
    if input.len() > 8_500_000 {
        return Err("Batch exceeds 8 MB. Split it into smaller groups.".into());
    }
    let python = resolve_python(&app, &config)?;
    let root = super::hf_auto_runner_parent_dir(&app).ok_or("HuggingBox runner is missing.")?;
    let mut worker = handle
        .worker
        .try_lock()
        .map_err(|_| "Another job is starting. Try again shortly.")?;
    if handle.execution_pid.lock().unwrap().is_some()
        || handle.download_pid.lock().unwrap().is_some()
        || handle.preparation_pid.lock().unwrap().is_some()
        || handle.lab_busy.swap(true, Ordering::SeqCst)
    {
        return Err("Finish or stop the active model job first.".into());
    }
    let _guard = Reservation {
        state: &state,
        busy: &handle.lab_busy,
    };
    state.discard_on_finish.store(false, Ordering::SeqCst);
    let (sender, stop) = oneshot::channel();
    *state.active.lock().unwrap() = Some((job_id, sender));
    if let Some(old) = worker.take() {
        super::kill_pid(old.pid, true);
    }
    drop(worker);

    let key = warm_key(&config, &python);
    let interactive = key.is_some();
    let mut runtime = state
        .checkout(&key, || spawn_runtime(&python, &root, &config, interactive))
        .await?;
    input.push(b'\n');
    let process = async {
        runtime
            .stdin
            .as_mut()
            .ok_or("Missing runner input.")?
            .write_all(&input)
            .await
            .map_err(|e| e.to_string())?;
        if !interactive {
            runtime.stdin.take();
        }
        let mut rows = Vec::with_capacity(count);
        let mut bytes = 0;
        let mut failure = None;
        while let Some(line) = runtime
            .stdout
            .next_line()
            .await
            .map_err(|e| e.to_string())?
        {
            if interactive && line == "HB_DONE" {
                if rows.len() != count {
                    return Err("Incomplete interactive response.".into());
                }
                return Ok(rows);
            }
            if let Some(raw) = line.strip_prefix("HB_ERROR:") {
                failure = serde_json::from_str::<String>(raw).ok();
            } else if let Some(raw) = line.strip_prefix("HB_ROW:") {
                bytes += raw.len();
                if bytes > 16_000_000 {
                    return Err("Output exceeds 16 MB. Reduce the batch or token limit.".into());
                }
                let row: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
                if row["index"].as_u64() != Some(rows.len() as u64) || rows.len() >= count {
                    return Err("Unexpected result order.".into());
                }
                channel.send(row.clone()).map_err(|e| e.to_string())?;
                rows.push(row);
            }
        }
        let status = runtime.child.wait().await.map_err(|e| e.to_string())?;
        if let Some(message) = failure {
            if message.contains("No module named") {
                return Err(format!(
                    "{message}. Prepare the selected runtime in Lab or Browse first."
                ));
            }
            return Err(message);
        }
        if interactive || !status.success() || rows.len() != count {
            return Err(format!(
                "Model runtime stopped after {} of {count} inputs. {}",
                rows.len(),
                (&mut runtime.diagnostics).await.unwrap_or_default()
            ));
        }
        Ok(rows)
    };
    let result = tokio::select! {
        result = process => result,
        _ = stop => {
            let _ = runtime.child.kill().await;
            Err("Generation stopped.".into())
        }
    };
    if interactive
        && result
            .as_ref()
            .is_ok_and(|rows| rows.iter().all(|r| r["error"].is_null()))
    {
        state.park(runtime, key, Duration::from_secs(60));
    }
    result
}

fn spawn_runtime(
    python: &Path,
    root: &Path,
    config: &Value,
    interactive: bool,
) -> Result<Runtime, String> {
    let mut command = tokio::process::Command::new(python);
    super::apply_no_window_tokio(&mut command);
    command
        .current_dir(&root)
        .env("PYTHONPATH", &root)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("TOKENIZERS_PARALLELISM", "false")
        .env("PYTHONUTF8", "1")
        .args(["-u", "-m", "hf_auto_runner.arena"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for key in ["HF_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"] {
        command.env_remove(key);
    }
    if config["device"] == "cpu" {
        command.env("CUDA_VISIBLE_DEVICES", "-1");
    } else if let Some(gpu) = config["selectedGpuId"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        command.env("CUDA_VISIBLE_DEVICES", gpu);
    }
    if interactive {
        command.arg("--interactive");
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("Could not start the model runtime: {e}"))?;
    let stdin = child.stdin.take();
    let stdout = BufReader::new(child.stdout.take().ok_or("Missing runner output.")?).lines();
    let mut stderr = child.stderr.take().ok_or("Missing runner diagnostics.")?;
    // Progress bars may emit unbounded lines. Drain independently and bound the error tail.
    let diagnostics = tokio::spawn(async move {
        let mut tail = Vec::new();
        let mut buf = [0u8; 4096];
        while let Ok(n) = stderr.read(&mut buf).await {
            if n == 0 {
                break;
            }
            tail.extend_from_slice(&buf[..n]);
            tail.drain(..tail.len().saturating_sub(4096));
        }
        String::from_utf8_lossy(&tail).trim().to_owned()
    });

    Ok(Runtime {
        child,
        stdin,
        stdout,
        diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_key_excludes_history_but_detects_model_and_setting_changes() {
        let folder = std::env::temp_dir().join(format!("hb-warm-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("model.safetensors");
        std::fs::write(&file, b"a").unwrap();
        let python = std::env::current_exe().unwrap();
        let mut request = json!({"modelPath":folder, "prompts":["hi"], "temperature":0});
        assert!(warm_key(&request, &python).is_none());
        request["keepWarm"] = json!(true);
        let key = warm_key(&request, &python);
        assert!(key.is_some());
        request["prompts"] = json!(["next"]);
        request["history"] = json!([{"role":"user","content":"hi"}]);
        assert_eq!(key, warm_key(&request, &python));
        request["temperature"] = json!(1);
        assert_ne!(key, warm_key(&request, &python));
        request["temperature"] = json!(0);
        std::fs::write(&file, b"different").unwrap();
        assert_ne!(key, warm_key(&request, &python));
        request["prompts"] = json!(["x", "y"]);
        assert!(warm_key(&request, &python).is_none());
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir(folder).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn one_resident_is_reused_evicted_and_released() {
        fn stub() -> Result<Runtime, String> {
            let mut child = tokio::process::Command::new("/bin/cat")
                .kill_on_drop(true)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            Ok(Runtime {
                stdin: child.stdin.take(),
                stdout: BufReader::new(child.stdout.take().unwrap()).lines(),
                child,
                diagnostics: tokio::spawn(async { String::new() }),
            })
        }
        let state = ArenaState::default();
        let key = Some(vec![1]);
        let first = state.checkout(&key, stub).await.unwrap();
        let pid = first.child.id();
        state.park(first, key.clone(), Duration::from_secs(5));
        let reused = state.checkout(&key, stub).await.unwrap();
        assert_eq!(pid, reused.child.id());
        state.park(reused, key, Duration::from_secs(5));
        let new_key = Some(vec![2]);
        let replaced = state.checkout(&new_key, stub).await.unwrap();
        assert_ne!(pid, replaced.child.id());
        state.park(replaced, new_key.clone(), Duration::from_millis(10));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(state.idle.lock().unwrap().is_none());
        state.park(stub().unwrap(), new_key, Duration::from_secs(5));
        state.release_idle();
        assert!(state.idle.lock().unwrap().is_none());
        state.park(stub().unwrap(), Some(vec![2]), Duration::from_secs(5));
        assert!(state.idle.lock().unwrap().is_none());
    }

    #[test]
    fn run_id_must_stay_in_managed_storage() {
        let mut request = json!({"runId":"../../other","runPath":"/other"});
        assert!(link_run(&mut request, Path::new("data")).is_err());
        let mut request = json!({"runId":"123-4","runPath":"/other"});
        link_run(&mut request, Path::new("data")).unwrap();
        assert_eq!(
            Path::new(request["runPath"].as_str().unwrap()),
            Path::new("data/lab/runs/123-4")
        );
    }
}
