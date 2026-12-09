"""Run evaluate.py on one Modal H100 in the Halo image: the base model, or the base model with a trained adapter.

    modal run bountyforge_triage/modal_evaluate.py --data <hf user>/bountyforge-secret-triage --name base
    modal run bountyforge_triage/modal_evaluate.py --data <local .jsonl> --name base-withheld
    modal run bountyforge_triage/modal_evaluate.py --general --name sft-v4 --adapter /mnt/halo/checkpoints/sft-v4/checkpoint-827
    modal run bountyforge_triage/modal_evaluate.py --data <hf user>/bountyforge-secret-triage --name sft-v1 \
        --adapter /mnt/halo/checkpoints/sft-v1
"""

import json
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
HERE = Path(__file__).resolve().parent

app = modal.App("bountyforge-triage-eval")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(HERE, "/bountyforge_triage", ignore=["**/__pycache__", "data/**"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_eval(data: str, name: str, adapter: str, split: str, limit: int, seed: int, rows: str = "") -> dict:
    import subprocess

    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    if rows:  # a local file sent with the call, never stored on the volume
        data = f"/tmp/{name}-{split}.jsonl"
        Path(data).write_text(rows)
    out = Path(f"/mnt/halo/evals/{name}-{split}-seed{seed}.json")
    cmd = ["python", "/bountyforge_triage/evaluate.py", "--model", MODEL, "--data", data, "--split", split,
           "--seed", str(seed), "--out", str(out)]
    if adapter:
        cmd += ["--adapter", adapter]
    if limit:
        cmd += ["--limit", str(limit)]
    subprocess.run(cmd, check=True)
    volume.commit()
    return json.loads(out.read_text())


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_general(name: str, adapter: str, seed: int) -> dict:
    import subprocess

    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    out = Path(f"/mnt/halo/evals/general-{name}-seed{seed}.json")
    cmd = ["python", "/bountyforge_triage/general_check.py", "--model", MODEL, "--seed", str(seed), "--out", str(out)]
    if adapter:
        cmd += ["--adapter", adapter]
    subprocess.run(cmd, check=True)
    volume.commit()
    return json.loads(out.read_text())

@app.local_entrypoint()
def main(name: str, data: str = "", adapter: str = "", split: str = "test", limit: int = 0, seed: int = 0,
         general: bool = False) -> None:
    if general:  # MMLU and GSM8K instead of the triage eval
        result = run_general.remote(name, adapter, seed)
        local = HERE / "results" / f"general-{name}-seed{seed}.json"
        local.parent.mkdir(exist_ok=True)
        local.write_text(json.dumps(result, indent=1))
        print(json.dumps({k: result[k] for k in ("mmlu", "gsm8k")}))
        print(f"saved {local}")
        return
    # A local JSONL (such as the withheld real leaks) is sent with the call rather than uploaded anywhere.
    rows = Path(data).read_text() if Path(data).is_file() else ""
    result = run_eval.remote(data, name, adapter, split, limit, seed, rows)
    local = HERE / "results" / f"{name}-{split}-seed{seed}.json"
    local.parent.mkdir(exist_ok=True)
    local.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("model_scores", "rule_baseline_scores")}, indent=1)[:3000])
    print(f"saved {local}")

