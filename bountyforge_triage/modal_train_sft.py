"""Run the BountyForge triage recipe with Halo's sft.py on one Modal H100, as on any single-GPU host.

    modal run --detach bountyforge_triage/modal_train_sft.py --run-name sft-v4 \
        [--recipe examples/sft/ministral3/ministral3-8b-bountyforge-triage-lora.yaml] [--epochs 1]

The adapter lands in /mnt/halo/checkpoints/<run-name> on the halo-runs volume.
"""

from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REPO = Path(__file__).resolve().parent.parent
RECIPE = "examples/sft/ministral3/ministral3-8b-bountyforge-triage-lora.yaml"

app = modal.App("bountyforge-triage-sft")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(REPO / "examples/sft/ministral3", "/recipes")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train(recipe: str, run_name: str, epochs: float) -> int:
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    cmd = ["python", "scripts/training/sft.py", f"/recipes/{Path(recipe).name}",
           f"--output_dir=/mnt/halo/checkpoints/{run_name}"]
    if epochs:
        cmd.append(f"--num_train_epochs={epochs}")
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.local_entrypoint()
def main(run_name: str, recipe: str = RECIPE, epochs: float = 0.0) -> None:
    rc = train.remote(recipe, run_name, epochs)
    print(f"train finished with return code {rc}")
    if rc != 0:
        raise SystemExit(rc)
