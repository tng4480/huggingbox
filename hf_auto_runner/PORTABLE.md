# Run a HuggingBox job on a separate machine

This folder contains the complete text dataset in plain text. Keep it private.
Transfer the entire folder to a trusted machine. Use only your own original
export. JOB.sha256 checks for accidental changes to job.json and does not
authenticate the Python code. Do not run a folder supplied by someone else.

## Prepare the host

Use Python 3.11+ in a clean, local virtual environment with a CUDA-enabled
PyTorch 2.6+ installation, Transformers 5.5+, PEFT 0.17+, and safetensors.
To install from an existing local wheel directory, use

    python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt

Use a local, trusted Transformers safetensors checkpoint, including its
tokenizer and chat template for generation. The base weights and Python
dependencies are intentionally excluded to avoid copying large files.
For a replay, copy or reuse the identical checkpoint. For a fresh Lab draft,
select an appropriate checkpoint on the host. MLX and GGUF are unsupported.
Training starts from the base model and does not resume a prior checkpoint.

## Train and evaluate

From the folder containing job.json run

    python -m hf_auto_runner.portable --model "/path/to/checkpoint"

Add --cpu only for CPU testing. The worker uses local files and runs no
dependency installer. It writes to a new output folder. Move that folder
before retrying. The output includes dataset splits and model artifacts,
so protect it like the original data.

## Return scores

Copy only output/report.json back and choose Import report in HuggingBox.
The report contains the model and split fingerprints, job ID, device, step
count, timing, held-out count and two scores. It contains no model weights
or raw examples. Scores are self-reported by the host. For classification
the baseline is a newly initialized task head. For generation the metric is
exact match after trimming whitespace. Use a fresh test set after tuning.
