"""Smoke test: a short LoRA SFT of Ministral 3 8B with Halo on one Modal H100.

It proves the chain works end to end (Halo image, Hugging Face access, training,
checkpoint on the Modal volume) before the real BountyForge triage runs.

    modal run --detach bountyforge_triage/modal_smoke_sft.py
"""

from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # H100 and H200 are Hopper
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
OUTPUT_DIR = "/mnt/halo/checkpoints/smoke-ministral3-8b-lora"

app = modal.App("bountyforge-smoke-sft")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # Only needed on Modal's legacy image builder; harmless on the current one.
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
    timeout=60 * 60,
)
def smoke_sft() -> int:
    import os

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    cfg = wh.InlineConfig(
        model_name_or_path=MODEL,
        output_dir=Path(OUTPUT_DIR),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:400]",),
        extra=(
            wh.ConfigEntry(key="use_liger_kernel", value=False),
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="[/INST]"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=16),
            wh.ConfigEntry(key="lora_alpha", value=32),
            wh.ConfigEntry(
                key="lora_target_modules",
                value=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
            ),
            wh.ConfigEntry(key="per_device_train_batch_size", value=2),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=1),
            wh.ConfigEntry(key="max_steps", value=20),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="max_length", value=2048),
            wh.ConfigEntry(key="packing", value=False),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=20),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )

    result = wh.sft(cfg)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke_sft.remote()
    print(f"smoke_sft finished with return code {rc}")
    if rc != 0:
        raise SystemExit(rc)
