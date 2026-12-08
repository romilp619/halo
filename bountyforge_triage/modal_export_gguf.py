"""Export a trained adapter as one GGUF file that runs on a laptop GPU with llama.cpp.

Merges the LoRA adapter into Ministral 3 8B with Halo's merge_peft_adapters.py, converts the merged model with
llama.cpp's convert_hf_to_gguf.py and quantizes it (Q4_K_M by default, about 5 GB, fits an 8 GB GPU).

    modal run bountyforge_triage/modal_export_gguf.py --adapter /mnt/halo/checkpoints/sft-v2/checkpoint-726 --name sft-v2-ep1
    modal volume get halo-runs gguf/sft-v2-ep1-Q4_K_M.gguf .
"""

from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LLAMA_CPP = "https://github.com/ggml-org/llama.cpp"

app = modal.App("bountyforge-triage-export")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
)
gguf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "cmake", "build-essential")
    .run_commands(
        f"git clone --depth 1 {LLAMA_CPP} /llama.cpp",
        "pip install -r /llama.cpp/requirements/requirements-convert_hf_to_gguf.txt",
        # Halo saves the tokenizer in the transformers 5 format, which the converter's pinned 4.x cannot read.
        "pip install -U 'transformers>=5.0'",
        "cmake -S /llama.cpp -B /llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF",
        "cmake --build /llama.cpp/build --target llama-quantize -j 8",
    )
)


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")],
              cpu=8, memory=65536, timeout=3600)
def merge(adapter: str, name: str) -> str:
    import subprocess

    out = f"/mnt/halo/merged/{name}"
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "/workspace/scripts/after_training/merge_peft_adapters.py",
                    "--adapter_dir", adapter, "--output_dir", out], check=True, cwd="/workspace")
    volume.commit()
    return out


@app.function(image=gguf_image, volumes={"/mnt/halo": volume}, cpu=8, memory=65536, timeout=3600)
def to_gguf(merged: str, name: str, quant: str) -> str:
    import subprocess

    volume.reload()
    Path("/mnt/halo/gguf").mkdir(parents=True, exist_ok=True)
    full = f"/mnt/halo/gguf/{name}-bf16.gguf"
    out = f"/mnt/halo/gguf/{name}-{quant}.gguf"
    subprocess.run(["python", "/llama.cpp/convert_hf_to_gguf.py", merged, "--outtype", "bf16", "--outfile", full], check=True)
    subprocess.run(["/llama.cpp/build/bin/llama-quantize", full, out, quant], check=True)
    Path(full).unlink()
    volume.commit()
    return out


@app.local_entrypoint()
def main(adapter: str, name: str, quant: str = "Q4_K_M", skip_merge: bool = False) -> None:
    merged = f"/mnt/halo/merged/{name}" if skip_merge else merge.remote(adapter, name)
    print(f"merged -> {merged}")
    print(f"gguf -> {to_gguf.remote(merged, name, quant)}")
