//! Package only bundled worker code and explicitly selected text examples.
//! The return path accepts bounded numeric reports, never archives or code.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

fn hash_ok(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn text_task(task: &str) -> bool {
    matches!(task, "text-generation" | "text-classification")
}

fn recipe(config: Value) -> Result<Vec<u8>, String> {
    if !text_task(config["task"].as_str().unwrap_or_default()) || config["backend"] != "torch" {
        return Err("Choose PyTorch text generation or text classification.".into());
    }
    if ["resume_id", "resume_path"]
        .iter()
        .any(|&key| config[key].as_str().is_some_and(|v| !v.is_empty()))
    {
        return Err("GPU jobs start from a base model. Clear the continuation first.".into());
    }
    let dataset = config["dataset"].as_str().ok_or("Missing dataset")?;
    if dataset.trim().is_empty() || dataset.len() > 8_000_000 {
        return Err("Select a nonempty dataset up to 8 MB.".into());
    }
    let mut count = 0;
    for line in dataset.lines().filter(|line| !line.trim().is_empty()) {
        count += 1;
        let row: Value =
            serde_json::from_str(line).map_err(|_| format!("Invalid JSON at example {count}"))?;
        if !row.is_object() {
            return Err(format!("Expected an object at example {count}"));
        }
    }
    if !(6..=10_000).contains(&count) {
        return Err("Use 6–10,000 examples.".into());
    }
    let mut job = json!({"schema":1, "task":config["task"], "dataset": dataset});
    for key in [
        "steps",
        "max_length",
        "rank",
        "layers",
        "seed",
        "split_seed",
        "max_tokens",
        "batch_size",
        "eval_every",
        "validation_limit",
        "learning_rate",
    ] {
        if config.get(key).is_some() {
            if !config[key].is_number() {
                return Err(format!("Expected a number for {key}."));
            }
            job[key] = config[key].clone();
        }
    }
    if config["task"] == "text-classification" {
        match config["training_method"].as_str().unwrap_or("head") {
            "full" | "head" => {
                job["training_method"] = json!(config["training_method"].as_str().unwrap_or("head"))
            }
            _ => return Err("Select head or full training.".into()),
        }
    }
    for key in ["model_sha256", "split_id"] {
        if !config[key].is_null() {
            if !hash_ok(config[key].as_str().unwrap_or("")) {
                return Err(format!("Invalid {key}."));
            }
            job[key] = config[key].clone();
        }
    }
    let raw = serde_json::to_vec(&job).map_err(|e| e.to_string())?;
    if raw.len() > 18_000_000 {
        return Err("Encoded job exceeds 18 MB.".into());
    }
    Ok(raw)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut f| f.write_all(bytes))
        .map_err(|e| e.to_string())
}

fn export(parent: &Path, config: Value) -> Result<Value, String> {
    if !parent.is_absolute() || !parent.is_dir() || parent.is_symlink() {
        return Err("Select a local destination folder.".into());
    }
    let raw = recipe(config)?;
    let id = format!("{:x}", Sha256::digest(&raw));
    let path = parent.join(format!("HuggingBox-{}", &id[..16]));
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&path).map_err(|e| {
        format!("Could not create a fresh job folder. Choose another destination. {e}")
    })?;
    let package = path.join("hf_auto_runner");
    fs::create_dir(&package).map_err(|e| e.to_string())?;
    for (name, source) in [
        ("__init__.py", ""),
        ("lab.py", include_str!("../../hf_auto_runner/lab.py")),
        (
            "training.py",
            include_str!("../../hf_auto_runner/training.py"),
        ),
        (
            "classification.py",
            include_str!("../../hf_auto_runner/classification.py"),
        ),
        (
            "portable.py",
            include_str!("../../hf_auto_runner/portable.py"),
        ),
    ] {
        write_new(&package.join(name), source.as_bytes())?;
    }
    write_new(
        &path.join("README.md"),
        include_bytes!("../../hf_auto_runner/PORTABLE.md"),
    )?;
    write_new(
        &path.join("requirements.txt"),
        b"torch>=2.6,<3\ntransformers>=5.5,<6\npeft>=0.17,<1\nsafetensors>=0.5\n",
    )?;
    write_new(&path.join("JOB.sha256"), id.as_bytes())?;
    write_new(&path.join("job.json"), &raw)?;
    Ok(json!({"path":path,"id":id}))
}

#[tauri::command]
pub async fn portable_export(parent: String, config: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || export(Path::new(&parent), config))
        .await
        .map_err(|e| e.to_string())?
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    schema: u8,
    job_id: String,
    task: String,
    model_sha256: String,
    split_id: String,
    device: String,
    steps: u32,
    seconds: f64,
    test_count: u32,
    base: f64,
    trained: f64,
}

fn parse_report(raw: &[u8]) -> Result<Report, String> {
    let r: Report = serde_json::from_slice(raw).map_err(|_| "Select a valid report.json.")?;
    if r.schema != 1
        || !text_task(&r.task)
        || !matches!(r.device.as_str(), "cuda" | "cpu")
        || !hash_ok(&r.job_id)
        || !hash_ok(&r.model_sha256)
        || !hash_ok(&r.split_id)
        || !(1..=10_000).contains(&r.test_count)
        || !(1..=10_000).contains(&r.steps)
        || !(0.0..=1.0).contains(&r.base)
        || !(0.0..=1.0).contains(&r.trained)
        || !(0.0..=31_536_000.0).contains(&r.seconds)
    {
        return Err("Report contains invalid metrics or IDs.".into());
    }
    Ok(r)
}

#[tauri::command]
pub async fn portable_import(path: String) -> Result<Report, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let file = PathBuf::from(path);
        if !file.is_absolute()
            || !file.is_file()
            || file.is_symlink()
            || file.extension().and_then(|s| s.to_str()) != Some("json")
        {
            return Err("Choose a regular JSON file.".into());
        }
        let mut raw = Vec::new();
        fs::File::open(file)
            .and_then(|f| f.take(8193).read_to_end(&mut raw))
            .map_err(|e| e.to_string())?;
        if raw.len() > 8192 {
            return Err("Report exceeds 8 KB.".into());
        }
        parse_report(&raw)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Value {
        json!({"task":"text-generation","backend":"torch","dataset":(0..6).map(|i|json!({"prompt":i.to_string(),"completion":"yes"}).to_string()).collect::<Vec<_>>().join("\n"),
            "name":"sensitive","model_path":"/sensitive","python_path":"/sensitive","token":"sensitive","steps":1})
    }

    #[test]
    fn no_paths_or_credentials_in_job() {
        let mut cfg = sample();
        let raw = recipe(cfg.clone()).unwrap();
        assert!(!std::str::from_utf8(&raw).unwrap().contains("sensitive"));
        cfg["steps"] = json!("hidden path");
        assert!(recipe(cfg).is_err());
    }

    #[test]
    fn creates_a_complete_new_folder_without_overwriting() {
        let parent = std::env::temp_dir().join(format!(
            "hb-export-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&parent).unwrap();
        let result = export(&parent, sample()).unwrap();
        let dir = Path::new(result["path"].as_str().unwrap());
        for relative in [
            "hf_auto_runner/portable.py",
            "hf_auto_runner/lab.py",
            "hf_auto_runner/classification.py",
            "hf_auto_runner/training.py",
            "requirements.txt",
            "README.md",
        ] {
            assert!(dir.join(relative).is_file());
        }
        let raw = fs::read(dir.join("job.json")).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(&raw)), result["id"]);
        assert_eq!(
            fs::read_to_string(dir.join("JOB.sha256")).unwrap(),
            result["id"]
        );
        assert!(export(&parent, sample()).is_err());
        fs::remove_dir_all(&parent).unwrap();
    }

    #[test]
    fn report_is_metrics_only() {
        let mut report = json!({"schema":1,"task":"text-generation","job_id":"0".repeat(64),"model_sha256":"a".repeat(64),"split_id":"1".repeat(64),"device":"cuda","steps":32,"seconds":1.1,"test_count":2,"base":0.5,"trained":1.0});
        assert!(parse_report(report.to_string().as_bytes()).is_ok());
        report["trained"] = json!(1.01);
        assert!(parse_report(report.to_string().as_bytes()).is_err());
        report["trained"] = json!(0.95);
        report["script"] = json!("untrusted");
        assert!(parse_report(report.to_string().as_bytes()).is_err());
    }
}
