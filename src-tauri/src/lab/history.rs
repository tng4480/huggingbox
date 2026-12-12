// Run directories are the source of truth. In particular no secondary index
// needs repair after a crash, an interrupted import or removal of a run.
use super::*;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};

pub(super) const DATA_LIMIT: usize = 8_000_000;

pub(super) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let temp = path.with_extension("json.pending");
    fs::write(&temp, value.to_string()).map_err(|e| e.to_string())?;
    fs::rename(temp, path).map_err(|e| e.to_string())
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}

pub(super) fn status(p: &Path, active: Option<&str>) -> Result<Value, String> {
    let mut value = read_json(&p.join("status.json"))?;
    if !value.is_object()
        || value["id"].as_str().is_none()
        || value["id"].as_str() != p.file_name().and_then(|s| s.to_str())
    {
        return Err("Invalid Lab run status".into());
    }
    if value["status"] == "running" && active != value["id"].as_str() {
        value["status"] = json!("interrupted");
    }
    if value["projectId"].is_null() {
        value["projectId"] = json!("default");
    }
    if value["task"].is_null() {
        value["task"] = json!("text-generation");
    }
    value["checkpointAvailable"] = json!(
        p.join("adapter/adapters.safetensors").is_file()
            || p.join("adapter/adapter_model.safetensors").is_file()
    );
    Ok(value)
}

pub(super) fn list(
    root: &Path,
    active: Option<&str>,
    project: Option<&str>,
    offset: usize,
    limit: usize,
) -> Result<Vec<Value>, String> {
    let mut paths = fs::read_dir(root)
        .map_err(|e| e.to_string())?
        .flatten()
        .filter(|entry| {
            entry.file_type().is_ok_and(|t| t.is_dir())
                && valid_id(&entry.file_name().to_string_lossy())
        })
        .map(|e| e.path())
        .collect::<Vec<_>>();
    paths.sort_unstable_by(|a, b| b.cmp(a));
    Ok(paths
        .into_iter()
        .filter_map(|p| status(&p, active).ok())
        .filter(|s| project.is_none_or(|id| s["projectId"] == id))
        .skip(offset)
        .take(limit.min(500))
        .collect())
}

// A cursor into the durable log avoids duplicating metrics on disk, also
// recovering the full training curve for pre-0.4 runs. Do not acknowledge
// partial records; the next refresh needs to read them again.
fn metrics(file: &mut fs::File, offset: u64) -> std::io::Result<(Vec<Value>, u64)> {
    let mut reader = BufReader::new(file);
    reader.seek(SeekFrom::Start(offset))?;
    let mut next = offset;
    let mut row = Vec::new();
    let mut values = Vec::new();
    loop {
        row.clear();
        let len = reader.read_until(b'\n', &mut row)?;
        if row.last() != Some(&b'\n') {
            break;
        }
        next += len as u64;
        if let Some(json) = row.strip_prefix(b"HB_LAB:") {
            if let Ok(metric) = serde_json::from_slice::<Value>(json) {
                if matches!(metric["kind"].as_str(), Some("metric" | "validation")) {
                    values.push(metric);
                }
            }
        }
    }
    Ok((values, next))
}

fn log(p: &Path, offset: u64, read_metrics: bool) -> std::io::Result<(String, Vec<Value>, u64)> {
    let mut file = match fs::File::open(p.join("log.txt")) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((String::new(), vec![], 0))
        }
        Err(e) => return Err(e),
    };
    let size = file.metadata()?.len();
    let (events, cursor) = if read_metrics {
        metrics(&mut file, offset.min(size))?
    } else {
        (Vec::new(), size)
    };
    file.seek(SeekFrom::Start(size.saturating_sub(64000)))?;
    let mut bytes = Vec::new();
    file.take(64000).read_to_end(&mut bytes)?;
    Ok((String::from_utf8_lossy(&bytes).into_owned(), events, cursor))
}

pub(super) fn detail(p: &Path, active: Option<&str>, offset: u64) -> Result<Value, String> {
    let run = status(p, active)?;
    let read = |name: &str| -> Result<Value, String> {
        let path = p.join(name);
        if path.exists() {
            read_json(&path)
        } else {
            Ok(Value::Null)
        }
    };
    let (log, events, cursor) = log(
        p,
        offset,
        matches!(run["action"].as_str(), Some("train" | "preferences")),
    )
    .map_err(|e| e.to_string())?;
    Ok(
        json!({"status":run,"result":read("result.json")?,"error":read("error.json")?,"manifest":read("manifest.json")?,
        "log":log,"metrics":events,"metricsOffset":cursor,"path":p}),
    )
}

// Replay is deliberately separate from detail. Do not transfer examples to
// the frontend merely to view a chart or list completed experiments.
pub(super) fn training_config(p: &Path) -> Result<Value, String> {
    let mut config = read_json(&p.join("config.json"))?;
    if !matches!(config["action"].as_str(), Some("train" | "preferences")) {
        return Err("Choose a training run to replay".into());
    }
    let values = config
        .as_object_mut()
        .ok_or("Invalid training configuration")?;
    for key in [
        "python_path",
        "run_path",
        "resume_path",
        "inspection_run_path",
    ] {
        values.remove(key);
    }
    if !values.get("dataset").is_some_and(Value::is_string) {
        let file = fs::File::open(p.join("dataset.jsonl.gz"))
            .map_err(|e| format!("Cannot load training examples: {e}"))?;
        let mut dataset = String::new();
        GzDecoder::new(file)
            .take(DATA_LIMIT as u64 + 1)
            .read_to_string(&mut dataset)
            .map_err(|e| format!("Invalid dataset snapshot: {e}"))?;
        if dataset.len() > DATA_LIMIT {
            return Err("Dataset exceeds 8 MB".into());
        }
        values.insert("dataset".into(), Value::String(dataset));
    }
    Ok(config)
}

pub(super) fn save_config(p: &Path, config: &mut Value) -> Result<(), String> {
    if matches!(config["action"].as_str(), Some("train" | "preferences")) {
        let dataset = config["dataset"].take();
        let text = dataset.as_str().ok_or("Choose training examples")?;
        if text.len() > DATA_LIMIT {
            return Err("Dataset exceeds 8 MB".into());
        }
        let file = fs::File::create(p.join("dataset.jsonl.gz")).map_err(|e| e.to_string())?;
        let mut encoder = GzEncoder::new(file, Compression::fast());
        encoder
            .write_all(text.as_bytes())
            .map_err(|e| e.to_string())?;
        encoder.finish().map_err(|e| e.to_string())?;
        config.as_object_mut().unwrap().remove("dataset");
    }
    write_json(&p.join("config.json"), config)
}

fn logical_bytes(p: &Path) -> u64 {
    let mut sum = 0_u64;
    if let Ok(entries) = fs::read_dir(p) {
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                sum = sum.saturating_add(logical_bytes(&entry.path()));
            }
            if kind.is_file() {
                sum = sum.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or_default());
            }
        }
    }
    sum
}

pub(super) fn finish(p: &Path, mut record: Value, outcome: &str) -> Value {
    record["status"] = json!(outcome);
    record["finishedAt"] = json!(now());
    if let Ok(manifest) = read_json(&p.join("manifest.json")) {
        for (from, to) in [
            ("best_val_loss", "bestValLoss"),
            ("full_val_loss", "fullValLoss"),
            ("split_id", "splitId"),
            ("best_step", "bestStep"),
            ("device", "device"),
        ] {
            if !manifest[from].is_null() {
                record[to] = manifest[from].clone();
            }
        }
    }
    // Include the final metadata itself, not the smaller running status.
    let status_size = fs::metadata(p.join("status.json"))
        .map(|m| m.len())
        .unwrap_or_default();
    let files = logical_bytes(p).saturating_sub(status_size);
    record["bytes"] = json!(files);
    for _ in 0..3 {
        let size = files.saturating_add(record.to_string().len() as u64);
        if record["bytes"] == size {
            break;
        }
        record["bytes"] = json!(size);
    }
    if let Err(error) = write_json(&p.join("status.json"), &record) {
        record["status"] = json!("failed");
        record["error"] = json!(error);
    }
    record
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new(test: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "huggingbox-history-{test}-{}-{}",
                std::process::id(),
                now()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn pages_isolate_projects_skip_invalid_entries_and_recover_interrupted_runs() {
        let scratch = Scratch::new("pages");
        for i in 100..155 {
            let id = format!("{i}-1");
            let p = scratch.0.join(&id);
            fs::create_dir(&p).unwrap();
            let mut record = json!({"id":id,"action":"train","status":"running"});
            if i == 145 {
                record["projectId"] = json!("another");
            }
            write_json(&p.join("status.json"), &record).unwrap();
        }
        fs::create_dir(scratch.0.join("155-1")).unwrap();
        let page = list(&scratch.0, Some("154-1"), Some("default"), 0, 50).unwrap();
        assert_eq!(page.len(), 50);
        assert_eq!(page[0]["status"], "running");
        assert_eq!(page[1]["status"], "interrupted");
        assert_eq!(page[49]["id"], "104-1");
        let tail = list(&scratch.0, None, Some("default"), 50, 50).unwrap();
        assert_eq!(tail.len(), 4);
        assert_eq!(tail[0]["id"], "103-1");
        assert_eq!(
            list(&scratch.0, None, Some("another"), 0, 50).unwrap()[0]["id"],
            "145-1"
        );
        assert!(!valid_id("../100-1"));
    }

    #[test]
    fn cursor_recovers_full_curve_even_when_log_tail_is_truncated() {
        let scratch = Scratch::new("metrics");
        let path = scratch.0.join("log.txt");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file, "HB_LAB:{{\"kind\":\"metric\",\"train_loss\":1}}").unwrap();
        writeln!(file, "{}", "x".repeat(66000)).unwrap();
        writeln!(file, "HB_LAB:malformed").unwrap();
        write!(file, "HB_LAB:{{\"kind\":\"validation\",").unwrap();
        let (text, series, cursor) = log(&scratch.0, 0, true).unwrap();
        assert_eq!(text.len(), 64000);
        assert_eq!(series.len(), 1);
        assert_eq!(series[0]["train_loss"], 1);
        writeln!(file, "\"val_loss\":2}}").unwrap();
        let (_, added, end) = log(&scratch.0, cursor, true).unwrap();
        assert_eq!(added.len(), 1);
        assert_eq!(added[0]["val_loss"], 2);
        assert!(log(&scratch.0, end, true).unwrap().1.is_empty());
    }

    #[test]
    fn snapshots_round_trip_exact_utf8_and_read_legacy_configs() {
        let scratch = Scratch::new("snapshot");
        let dataset = (0..10000)
            .map(|i| {
                format!(
                    "{{\"prompt\":\"Classify example {i} café\",\"completion\":\"class {}\"}}\r\n",
                    i % 4
                )
            })
            .collect::<String>();
        let mut config = json!({"action":"train","dataset":dataset,"resume_path":"hidden","python_path":"hidden","model_path":"model-folder"});
        let path = scratch.0.join("config.json");
        write_json(&path, &config).unwrap();
        let legacy = training_config(&scratch.0).unwrap();
        assert!(legacy.get("python_path").is_none());
        assert!(legacy.get("resume_path").is_none());
        assert_eq!(legacy["model_path"], "model-folder");
        let before = logical_bytes(&scratch.0);
        save_config(&scratch.0, &mut config).unwrap();
        let after = logical_bytes(&scratch.0);
        assert!(after < before / 2);
        eprintln!("10k synthetic examples, replay bytes: {before} -> {after}");
        assert!(read_json(&path).unwrap().get("dataset").is_none());
        assert_eq!(training_config(&scratch.0).unwrap(), legacy);
        fs::write(scratch.0.join("dataset.jsonl.gz"), "damaged").unwrap();
        assert!(training_config(&scratch.0).is_err());
    }

    #[test]
    fn completed_status_reports_storage_and_split_without_loading_data() {
        let scratch = Scratch::new("finish");
        let p = scratch.0.join("123-3");
        fs::create_dir(&p).unwrap();
        let config = json!({"model_path":"/models/base/.weights","project_id":"dev","name":"Trial","sweep_id":"abc"});
        let record = status_record(&p, "123-3", "train", "torch", &config);
        write_json(&p.join("status.json"), &record).unwrap();
        write_json(
            &p.join("manifest.json"),
            &json!({"best_val_loss":0.8,"split_id":"fixed"}),
        )
        .unwrap();
        let end = finish(&p, record, "completed");
        assert_eq!(end["model"], "base");
        assert_eq!(end["bestValLoss"], 0.8);
        assert_eq!(end["splitId"], "fixed");
        assert_eq!(end["sweepId"], "abc");
        assert_eq!(end["bytes"].as_u64().unwrap(), logical_bytes(&p));
        assert_eq!(status(&p, None).unwrap()["status"], "completed");
    }
}
