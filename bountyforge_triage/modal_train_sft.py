"""LoRA SFT of Ministral 3 8B on the BountyForge triage dataset, with Halo, on one Modal H100.

    modal run --detach bountyforge_triage/modal_train_sft.py --dataset <hf user>/bountyforge-secret-triage \
        --run-name sft-v1 [--epochs 2] [--lr 1e-4] [--hub-model-id <hf user>/bountyforge-triage-ministral3-8b-lora]
"""

from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"

app = modal.App("bountyforge-triage-sft")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",  # run Halo directly; Modal containers have no Docker
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train(dataset: str, run_name: str, epochs: float, lr: float, lora_r: int, hub_model_id: str) -> int:
    import os

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    entries = [
        ("use_liger_kernel", False),
        ("conversation_field", "messages"),
        ("assistant_message_template", "[/INST]"),
        ("test_size", 0.02),
        ("use_peft", True),
        ("lora_r", lora_r),
        ("lora_alpha", 2 * lora_r),
        ("lora_target_modules", LORA_TARGETS),
        ("per_device_train_batch_size", 8),
        ("per_device_eval_batch_size", 8),
        ("gradient_accumulation_steps", 2),
        ("num_train_epochs", epochs),
        ("learning_rate", lr),
        ("lr_scheduler_type", "cosine"),
        ("warmup_steps", 20),
        ("max_length", 1024),
        ("packing", False),
        ("eval_strategy", "steps"),
        ("eval_steps", 100),
        ("save_strategy", "epoch"),
        ("save_only_model", True),
        ("logging_steps", 5),
        ("seed", 42),
        ("report_to", "none"),
    ]
    if hub_model_id:
        entries += [("push_to_hub", True), ("hub_model_id", hub_model_id), ("hub_private_repo", True)]
    cfg = wh.InlineConfig(
        model_name_or_path=MODEL,
        output_dir=Path(f"/mnt/halo/checkpoints/{run_name}"),
        dataset=(f"{dataset}@train",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries),
    )
    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(dataset: str, run_name: str, epochs: float = 2.0, lr: float = 1e-4, lora_r: int = 32, hub_model_id: str = "") -> None:
    rc = train.remote(dataset, run_name, epochs, lr, lora_r, hub_model_id)
    print(f"train finished with return code {rc}")
    if rc != 0:
        raise SystemExit(rc)
