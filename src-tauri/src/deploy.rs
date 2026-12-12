use serde_json::{json, Value};
use std::{
    process::Stdio,
    sync::{atomic::Ordering, Arc, Mutex},
};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[derive(Default)]
struct Session {
    pid: Option<u32>,
    info: Value,
}

#[derive(Default)]
pub struct DeployState(Arc<Mutex<Session>>);

impl DeployState {
    pub fn shutdown(&self) {
        let mut session = self.0.lock().unwrap();
        if let Some(pid) = session.pid {
            session.info = json!({"event":"stopping"});
            super::kill_pid(pid, true);
        }
    }
}

#[tauri::command]
pub fn deploy_status(state: State<'_, DeployState>) -> Value {
    let session = state.0.lock().unwrap();
    json!({"active":session.pid.is_some(), "info":session.info})
}

#[tauri::command]
pub fn deploy_stop(state: State<'_, DeployState>) -> Result<(), String> {
    let mut session = state.0.lock().unwrap();
    if let Some(pid) = session.pid {
        if session.info["action"] != "serve" {
            return Err("Allow the export to finish.".to_string());
        }
        session.info = json!({"event":"stopping"});
        super::kill_pid(pid, true);
    }
    Ok(())
}

#[tauri::command]
pub async fn deploy_start(
    app: AppHandle,
    state: State<'_, DeployState>,
    handle: State<'_, super::ExecutionHandle>,
    mut config: Value,
) -> Result<(), String> {
    let request = config
        .as_object_mut()
        .ok_or("Invalid deployment request.")?;
    request.remove("runPath");
    if let Some(id) = request.get("runId").and_then(Value::as_str) {
        if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
            return Err("Invalid training run.".into());
        }
        let run = app
            .path()
            .app_data_dir()
            .map_err(|e| e.to_string())?
            .join("lab/runs")
            .join(id);
        request.insert("runPath".to_string(), json!(run));
    }
    let action = config["action"].as_str().unwrap_or_default();
    let python = match action {
        "serve" | "merge" => super::arena::resolve_python(&app, &config)?,
        "mlx4" | "mlx8" => super::venv_python_path(
            &app.path()
                .app_data_dir()
                .map_err(|e| e.to_string())?
                .join("lab/env-mlx"),
        ),
        "export" => super::find_python(&app).await?.into(),
        _ => return Err("Unknown deployment operation.".into()),
    };
    if action.starts_with("mlx") && !python.is_file() {
        return Err("Prepare the MLX runtime in Lab first.".into());
    }
    let root = super::hf_auto_runner_parent_dir(&app)
        .ok_or("HuggingBox runner is missing. Rebuild the desktop bundle.")?;
    let mut worker = handle.worker.lock().await;
    if handle.execution_pid.lock().unwrap().is_some()
        || handle.download_pid.lock().unwrap().is_some()
        || handle.preparation_pid.lock().unwrap().is_some()
        || handle.lab_busy.swap(true, Ordering::SeqCst)
    {
        return Err("Finish the active model job or stop the existing server first.".into());
    }
    app.state::<super::arena::ArenaState>().release_idle();
    if let Some(warm) = worker.take() {
        super::kill_pid(warm.pid, true);
    }
    drop(worker);
    let mut command = tokio::process::Command::new(python);
    super::apply_no_window_tokio(&mut command);
    command
        .args(["-u", "-m", "hf_auto_runner.deploy"])
        .current_dir(&root)
        .env("PYTHONPATH", &root)
        .env("PYTHONUTF8", "1")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("TOKENIZERS_PARALLELISM", "false")
        .env_remove("HF_TOKEN")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|e| {
        handle.lab_busy.store(false, Ordering::SeqCst);
        e.to_string()
    })?;
    let current = state.0.clone();
    let busy = handle.lab_busy.clone();
    {
        let mut session = current.lock().unwrap();
        session.pid = child.id();
        session.info = json!({"event":"starting","action":action,"label":config["label"]});
    }
    let _ = app.emit("deployment-active", true);
    tokio::spawn(async move {
        let mut stdin = child.stdin.take().unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        if stdin
            .write_all(format!("{config}\n").as_bytes())
            .await
            .is_ok()
        {
            while let Ok(Some(line)) = lines.next_line().await {
                let Some(payload) = line.strip_prefix("HB_DEPLOY ") else {
                    continue;
                };
                let Ok(mut event) = serde_json::from_str::<Value>(payload) else {
                    continue;
                };
                let mut session = current.lock().unwrap();
                if session.info["event"] == "stopping" {
                    continue;
                }
                match event["event"].as_str() {
                    Some("ready" | "exported" | "failed") => {
                        event["label"] = config["label"].clone();
                        event["action"] = config["action"].clone();
                        session.info = event;
                    }
                    Some("requests") => session.info["count"] = event["count"].clone(),
                    _ => {}
                }
            }
        } else {
            let _ = child.start_kill();
        }
        let _ = child.wait().await;
        let mut session = current.lock().unwrap();
        session.pid = None;
        session.info = match session.info["event"].as_str() {
            Some("stopping") => Value::Null,
            Some("failed" | "exported") => session.info.clone(),
            _ => {
                json!({"event":"failed","message":"The deployment process exited. Verify the runtime and available memory."})
            }
        };
        busy.store(false, Ordering::SeqCst);
        let _ = app.emit("deployment-active", false);
    });
    Ok(())
}
