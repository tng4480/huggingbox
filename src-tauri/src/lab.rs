mod history;
use history::{now, write_json};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

#[derive(Default)]
pub struct LabState {
    active: Arc<Mutex<Option<(String, u32)>>>,
    cancelled: Arc<AtomicBool>,
    draft: Mutex<HashMap<PathBuf, u64>>,
}
impl LabState {
    fn active_id(&self) -> Option<String> {
        self.active.lock().unwrap().as_ref().map(|v| v.0.clone())
    }
    pub fn shutdown(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some((_, pid)) = self.active.lock().unwrap().take() {
            if pid != 0 {
                super::kill_pid(pid, true);
            }
        }
    }
}
fn root(app: &AppHandle) -> Result<PathBuf, String> {
    let p = app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("lab/runs");
    std::fs::create_dir_all(&p).map_err(|e| e.to_string())?;
    Ok(p)
}
fn run_path(app: &AppHandle, id: &str) -> Result<PathBuf, String> {
    if !history::valid_id(id) {
        return Err("Invalid Lab run ID".into());
    }
    let p = root(app)?.join(id);
    if p.is_symlink() {
        return Err("Lab run cannot be a symbolic link".into());
    }
    Ok(p)
}

#[tauri::command]
pub fn lab_read_dataset(path: String) -> Result<String, String> {
    let p = PathBuf::from(path);
    let size = std::fs::metadata(&p).map_err(|e| e.to_string())?.len();
    if size > 8_000_000 {
        return Err("Dataset must be at most 8 MB".into());
    }
    std::fs::read_to_string(p).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn lab_runs(
    app: AppHandle,
    state: State<'_, LabState>,
    offset: Option<usize>,
    limit: Option<usize>,
    project_id: Option<String>,
) -> Result<Vec<Value>, String> {
    let base = root(&app)?;
    let active = state.active_id();
    tokio::task::spawn_blocking(move || {
        history::list(
            &base,
            active.as_deref(),
            project_id.as_deref(),
            offset.unwrap_or(0),
            limit.unwrap_or(50),
        )
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn lab_active(app: AppHandle, state: State<'_, LabState>) -> Result<Option<Value>, String> {
    let Some(id) = state.active_id() else {
        return Ok(None);
    };
    let path = run_path(&app, &id)?;
    if !path.join("status.json").is_file() {
        return Ok(None);
    }
    history::status(&path, Some(&id)).map(Some)
}

#[tauri::command]
pub async fn lab_run_detail(
    app: AppHandle,
    state: State<'_, LabState>,
    id: String,
    metrics_offset: Option<u64>,
) -> Result<Value, String> {
    let p = run_path(&app, &id)?;
    let active = state.active_id();
    tokio::task::spawn_blocking(move || {
        history::detail(&p, active.as_deref(), metrics_offset.unwrap_or(0))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn lab_training_config(app: AppHandle, id: String) -> Result<Value, String> {
    let p = run_path(&app, &id)?;
    tokio::task::spawn_blocking(move || history::training_config(&p))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn lab_cancel(state: State<'_, LabState>, id: Option<String>) -> Result<(), String> {
    let active = state.active.lock().unwrap();
    if let Some((current, pid)) = active.as_ref() {
        if id.as_ref().is_some_and(|target| target != current) {
            return Err("That run is no longer active".into());
        }
        state.cancelled.store(true, Ordering::SeqCst);
        if *pid != 0 {
            super::kill_pid(*pid, true);
        }
    }
    Ok(())
}

fn status_record(p: &Path, id: &str, action: &str, backend: &str, config: &Value) -> Value {
    let mut value = json!({
        "id":id, "action":action, "backend":backend, "status":"running", "path":p,
        "task":config["task"].as_str().unwrap_or("text-generation"),
        "projectId":config["project_id"].as_str().unwrap_or("default")
    });
    let source = match action {
        "evaluate" => "run_id",
        "inspect" | "fit_lens" => "inspection_run_id",
        _ => "resume_id",
    };
    for (key, name) in [
        ("name", "name"),
        ("sweep_id", "sweepId"),
        (source, "sourceId"),
    ] {
        if let Some(text) = config[key]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            value[name] = json!(text.chars().take(160).collect::<String>());
        }
    }
    if let Some(path) = config["model_path"].as_str().map(Path::new) {
        let dir = if path.ends_with(".weights") {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        if let Some(name) = dir.file_name() {
            value["model"] = json!(name.to_string_lossy());
        }
    }
    value
}

async fn pump<R: tokio::io::AsyncRead + Unpin>(
    stream: R,
    log: Arc<tokio::sync::Mutex<tokio::fs::File>>,
) -> Result<(), String> {
    // Drain even after an I/O failure, or the subprocess can deadlock waiting
    // for its stdout pipe. A single locked write preserves event boundaries.
    let mut reader = tokio::io::BufReader::new(stream);
    let mut line = Vec::new();
    let mut error = None;
    loop {
        line.clear();
        let n = reader
            .read_until(b'\n', &mut line)
            .await
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if line.last() != Some(&b'\n') {
            line.push(b'\n');
        }
        if error.is_none() {
            if let Err(e) = log.lock().await.write_all(&line).await {
                error = Some(e.to_string());
            }
        }
    }
    if let Some(e) = error {
        return Err(e);
    }
    log.lock().await.flush().await.map_err(|e| e.to_string())
}

async fn prepare_command(
    app: &AppHandle,
    p: &Path,
    action: &str,
    backend: &str,
    config: &mut Value,
) -> Result<tokio::process::Command, String> {
    let override_path = config["python_path"]
        .as_str()
        .filter(|s| !s.trim().is_empty());
    let python = if action == "validate" {
        super::find_python(app).await?
    } else if let Some(path) = override_path {
        if action == "setup" {
            return Err(
                "Clear the Python override before setting up the isolated Lab runtime.".into(),
            );
        }
        if !Path::new(path).is_absolute() || !Path::new(path).is_file() {
            return Err("Choose an existing Python executable.".into());
        }
        path.to_string()
    } else {
        let env = app
            .path()
            .app_data_dir()
            .map_err(|e| e.to_string())?
            .join(format!("lab/env-{backend}"));
        super::ensure_venv_python_at_dir(app, &env).await?
    };
    let mut command = tokio::process::Command::new(&python);
    super::apply_no_window_tokio(&mut command);
    if let Some(parent) = super::hf_auto_runner_parent_dir(app) {
        command.env("PYTHONPATH", parent);
    }
    command
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .env("TOKENIZERS_PARALLELISM", "false")
        .env("WANDB_DISABLED", "true");
    for key in ["HF_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"] {
        command.env_remove(key);
    }
    if action == "setup" {
        command.args(["-m", "pip", "install"]);
        if backend == "mlx" {
            command.arg("mlx-lm[train]>=0.32,<0.33");
        } else {
            const JLENS: &str = concat!(
                "jlens @ git+https://github.com/anthropics/jacobian-lens.git@",
                "581d398613e5602a5af361e1c34d3a92ea82ba8e"
            );
            command.args([
                "torch>=2.6,<3",
                "transformers>=5.5,<6",
                "peft>=0.17,<1",
                "pillow>=10,<13",
                JLENS,
            ]);
        }
    } else {
        command
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1");
        let module = match action {
            "explore" => "hf_auto_runner.explore",
            "preferences" => "hf_auto_runner.preferences",
            _ => "hf_auto_runner.lab",
        };
        config.as_object_mut().unwrap().remove("python_path");
        // Keep potentially large compression and file writes off async workers.
        let mut input = config.take();
        let dir = p.to_path_buf();
        *config = tokio::task::spawn_blocking(move || {
            history::save_config(&dir, &mut input)?;
            input.as_object_mut().unwrap().remove("dataset");
            Ok::<_, String>(input)
        })
        .await
        .map_err(|e| e.to_string())??;
        command
            .args(["-u", "-m", module])
            .arg(p.join("config.json"));
    }
    Ok(command)
}

#[tauri::command]
pub async fn lab_start(
    app: AppHandle,
    state: State<'_, LabState>,
    handle: State<'_, super::ExecutionHandle>,
    mut config: Value,
) -> Result<String, String> {
    let action = config["action"]
        .as_str()
        .ok_or("Missing action")?
        .to_string();
    if ![
        "validate",
        "setup",
        "train",
        "evaluate",
        "inspect",
        "fit_lens",
        "preferences",
        "explore",
    ]
    .contains(&action.as_str())
    {
        return Err("Unsupported Lab action".into());
    }
    if !matches!(
        action.as_str(),
        "train" | "validate" | "preferences" | "explore"
    ) {
        config.as_object_mut().unwrap().remove("dataset");
    }
    if config["dataset"]
        .as_str()
        .is_some_and(|d| d.len() > history::DATA_LIMIT)
    {
        return Err("Dataset must be at most 8 MB".into());
    }
    if config.to_string().len() > 17_000_000 {
        return Err("Request is too large".into());
    }
    let backend = config["backend"].as_str().unwrap_or("torch").to_string();
    if !["mlx", "torch"].contains(&backend.as_str()) {
        return Err("Unknown backend".into());
    }
    if backend == "mlx" && !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("MLX requires Apple Silicon. Choose PyTorch on this machine.".into());
    }
    if ["inspect", "fit_lens", "explore", "preferences"].contains(&action.as_str())
        && backend != "torch"
    {
        return Err("This action requires a PyTorch environment.".into());
    }
    let mut worker = handle.worker.lock().await;
    if handle.execution_pid.lock().unwrap().is_some()
        || handle.download_pid.lock().unwrap().is_some()
        || handle.preparation_pid.lock().unwrap().is_some()
    {
        return Err("Finish the current model job before starting Lab work.".into());
    }
    if handle.lab_busy.swap(true, Ordering::SeqCst) {
        return Err("A Lab job is already running.".into());
    }
    app.state::<super::arena::ArenaState>().release_idle();
    if let Some(old) = worker.take() {
        super::kill_pid(old.pid, true);
    }
    drop(worker);
    state.cancelled.store(false, Ordering::SeqCst);
    let busy = handle.lab_busy.clone();
    let active = state.active.clone();
    let cancelled = state.cancelled.clone();
    let id = format!("{}-{}", now(), std::process::id());
    *active.lock().unwrap() = Some((id.clone(), 0));
    let mut created = None;
    let started: Result<String, String> = async {
        let p = run_path(&app, &id)?;
        fs::create_dir(&p).map_err(|e| e.to_string())?;
        let mut status = status_record(&p, &id, &action, &backend, &config);
        if action == "evaluate" {
            if let Some(source) = config["run_id"].as_str() {
                if let Ok(original) = history::status(&run_path(&app, source)?, None) {
                    for field in ["model", "splitId"] {
                        if !original[field].is_null() {
                            status[field] = original[field].clone();
                        }
                    }
                }
            }
        }
        created = Some((p.clone(), status.clone()));
        write_json(&p.join("status.json"), &status)?;
        let _ = app.emit("lab-status", &status);
        for (key, dest) in [
            ("run_id", "run_path"),
            ("resume_id", "resume_path"),
            ("inspection_run_id", "inspection_run_path"),
        ] {
            config.as_object_mut().unwrap().remove(dest);
            if let Some(source) = config[key].as_str().filter(|s| !s.is_empty()) {
                config[dest] = json!(run_path(&app, source)?);
            }
        }
        let mut command = prepare_command(&app, &p, &action, &backend, &mut config).await?;
        if cancelled.load(Ordering::SeqCst) {
            return Err("Lab start cancelled".into());
        }
        let log = Arc::new(tokio::sync::Mutex::new(
            tokio::fs::File::create(p.join("log.txt"))
                .await
                .map_err(|e| e.to_string())?,
        ));
        let mut child = command
            .current_dir(&p)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| e.to_string())?;
        let pid = child.id().ok_or("No process ID")?;
        *active.lock().unwrap() = Some((id.clone(), pid));
        if cancelled.load(Ordering::SeqCst) {
            super::kill_pid(pid, true);
        }
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let notify = app.clone();
        tokio::spawn(async move {
            let out = tokio::spawn(pump(stdout, log.clone()));
            let err = tokio::spawn(pump(stderr, log));
            let result = child.wait().await;
            // The PID may be recycled as soon as wait returns.
            if let Some((_, pid)) = active.lock().unwrap().as_mut() {
                *pid = 0;
            }
            let (out, err) = tokio::join!(out, err);
            let log_error = [out, err]
                .into_iter()
                .find_map(|v| v.unwrap_or_else(|e| Err(e.to_string())).err());
            let outcome = if cancelled.load(Ordering::SeqCst) {
                "cancelled"
            } else if result.as_ref().is_ok_and(|s| s.success()) {
                "completed"
            } else {
                "failed"
            };
            if outcome == "failed" && !p.join("error.json").exists() {
                let reason = match result {
                    Ok(s) => format!("Process exited with {s}. See the run log."),
                    Err(e) => e.to_string(),
                };
                let _ = write_json(&p.join("error.json"), &json!({"message":reason}));
            }
            if matches!(status["action"].as_str(), Some("validate" | "explore")) {
                let _ = write_json(&p.join("config.json"), &config);
            }
            let mut final_status = status;
            if let Some(message) = log_error {
                final_status["logError"] = json!(message);
            }
            let record = history::finish(&p, final_status, outcome);
            *active.lock().unwrap() = None;
            busy.store(false, Ordering::SeqCst);
            let _ = notify.emit("lab-status", &record);
        });
        Ok(id.clone())
    }
    .await;
    if let Err(ref error) = started {
        *state.active.lock().unwrap() = None;
        let outcome = if state.cancelled.load(Ordering::SeqCst) {
            "cancelled"
        } else {
            "failed"
        };
        let record = created.map(|(p, status)| {
            let _ = write_json(&p.join("error.json"), &json!({"message":error}));
            history::finish(&p, status, outcome)
        });
        handle.lab_busy.store(false, Ordering::SeqCst);
        if let Some(record) = record {
            let _ = app.emit("lab-status", &record);
        }
    }
    started
}

#[tauri::command]
pub fn lab_dataset_draft(
    app: AppHandle,
    state: State<'_, LabState>,
    text: Option<String>,
    task: Option<String>,
    project_id: Option<String>,
    revision: Option<u64>,
) -> Result<String, String> {
    let base = root(&app)?
        .parent()
        .ok_or("Lab directory missing")?
        .to_path_buf();
    let mut revisions = state.draft.lock().unwrap();
    draft(base, &mut revisions, text, task, project_id, revision)
}
fn draft(
    mut base: PathBuf,
    revisions: &mut HashMap<PathBuf, u64>,
    text: Option<String>,
    task: Option<String>,
    project_id: Option<String>,
    revision: Option<u64>,
) -> Result<String, String> {
    let task = task.unwrap_or_else(|| "text-generation".into());
    if ![
        "text-generation",
        "text-classification",
        "image-classification",
    ]
    .contains(&task.as_str())
    {
        return Err("Unsupported task".into());
    }
    if let Some(project) = project_id.filter(|s| s != "default") {
        if project.is_empty()
            || project.len() > 128
            || !project
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        {
            return Err("Invalid project identifier".into());
        }
        base = base.join("drafts").join(project);
    }
    let path = base.join(if task == "text-generation" {
        "dataset-draft.jsonl".to_string()
    } else {
        format!("dataset-{task}.jsonl")
    });
    if path.is_symlink() {
        return Err("Draft cannot be a symbolic link".into());
    }
    if let Some(text) = text {
        if text.len() > 8_000_000 {
            return Err("Dataset must be at most 8 MB".into());
        }
        if revision.is_some_and(|stamp| revisions.get(&path).is_some_and(|last| *last > stamp)) {
            return Err("A newer draft was already saved".into());
        }
        fs::create_dir_all(base).map_err(|e| e.to_string())?;
        if fs::metadata(&path).is_ok_and(|m| m.len() == text.len() as u64)
            && fs::read(&path).is_ok_and(|bytes| bytes == text.as_bytes())
        {
            if let Some(stamp) = revision {
                revisions.insert(path, stamp);
            }
            return Ok(text);
        }
        let temporary = path.with_extension("tmp");
        if temporary.is_symlink() {
            return Err("Draft cannot be a symbolic link".into());
        }
        std::fs::write(&temporary, &text).map_err(|e| e.to_string())?;
        std::fs::rename(temporary, &path).map_err(|e| e.to_string())?;
        if let Some(stamp) = revision {
            revisions.insert(path, stamp);
        }
        return Ok(text);
    }
    if path.exists() {
        std::fs::read_to_string(path).map_err(|e| e.to_string())
    } else {
        Ok(String::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drafts_are_private_to_each_project_and_reject_stale_writes() {
        let dir = std::env::temp_dir().join(format!("hb-draft-{}-{}", std::process::id(), now()));
        let mut revisions = HashMap::new();
        let mut save = |project: &str, text: Option<&str>, rev: u64| {
            draft(
                dir.clone(),
                &mut revisions,
                text.map(str::to_string),
                None,
                Some(project.into()),
                Some(rev),
            )
        };
        save("default", Some("current"), 2).unwrap();
        assert!(save("default", Some("stale"), 1).is_err());
        assert!(save("../invalid", Some("no"), 1).is_err());
        assert_eq!(save("other", None, 1).unwrap(), "");
        save("other", Some("second"), 1).unwrap();
        assert_eq!(save("other", None, 2).unwrap(), "second");
        assert_eq!(save("default", None, 3).unwrap(), "current");
        fs::remove_dir_all(dir).unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn shutdown_terminates_active_process() {
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let state = LabState::default();
        *state.active.lock().unwrap() = Some(("running".into(), child.id()));
        let started = std::time::Instant::now();
        state.shutdown();
        assert!(!child.wait().unwrap().success());
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
    }
    #[test]
    fn shutdown_cancels_even_before_process_spawn() {
        let state = LabState::default();
        *state.active.lock().unwrap() = Some(("pending".into(), 0));
        state.shutdown();
        assert!(state.cancelled.load(Ordering::SeqCst));
        assert!(state.active.lock().unwrap().is_none());
    }
}

#[tauri::command]
pub fn lab_import_image_folder(path: String) -> Result<String, String> {
    let root = PathBuf::from(path)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    let mut classes = std::fs::read_dir(&root)
        .map_err(|e| e.to_string())?
        .flatten()
        .collect::<Vec<_>>();
    classes.sort_by_key(|e| e.file_name());
    for class in classes {
        if !class.file_type().map_err(|e| e.to_string())?.is_dir() {
            continue;
        }
        let label = class.file_name().to_string_lossy().to_string();
        if label.starts_with('.') {
            continue;
        }
        let mut files = std::fs::read_dir(class.path())
            .map_err(|e| e.to_string())?
            .flatten()
            .collect::<Vec<_>>();
        files.sort_by_key(|e| e.file_name());
        for file in files {
            let p = file.path();
            let ext = p
                .extension()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            if p.is_file() && ["jpg", "jpeg", "png", "webp", "bmp"].contains(&ext.as_str()) {
                rows.push(json!({"image":p,"label":label}).to_string());
                if rows.len() > 10000 {
                    return Err("Maximum 10,000 images".into());
                }
            }
        }
    }
    if rows.is_empty() {
        return Err("Choose a folder containing one subfolder per class, with images directly inside each class folder.".into());
    }
    Ok(rows.join("\n"))
}
