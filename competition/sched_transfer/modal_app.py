"""Run the whole pipeline on Modal, on the public Halo trainer image (the same image the judges rerun on).

  modal run competition/sched_transfer/modal_app.py::upload_data --src DIR     # JSONL files -> volume rota-data
  modal run competition/sched_transfer/modal_app.py::evaluate --name base
  modal run competition/sched_transfer/modal_app.py::pipeline                  # stage 1 -> merge -> runs A and B -> evals

Training uses the Halo configs in configs/; their dataset line names the Hub dataset and is pointed at the same
JSONL on the volume here, so nothing needs a token. Checkpoints stay on volume rota-ckpt.
"""
from __future__ import annotations

import os
import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
HALO = HERE.parent.parent  # the halo checkout

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/cache/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "TOKENIZERS_PARALLELISM": "false", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(HALO), "/workspace",
                   ignore=[".git", "**/__pycache__", "tests", "agent-docs", "checkpoints", "**/data_out", "*.jsonl"])
)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(HALO), "/workspace",
                   ignore=[".git", "**/__pycache__", "tests", "agent-docs", "checkpoints", "**/data_out", "*.jsonl"])
)
app = modal.App("halo-rota-transfer", image=image)
data_vol = modal.Volume.from_name("rota-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("rota-ckpt", create_if_missing=True)
cache_vol = modal.Volume.from_name("rota-hf-cache", create_if_missing=True)
VOLS = {"/data": data_vol, "/ckpt": ckpt_vol, "/cache": cache_vol}
BASE = "Qwen/Qwen3-4B-Instruct-2507"
LOCAL_DATA = {"aungkomyint/halo-rota-transfer:stage1_puzzles@train": "/data/stage1_puzzles.jsonl",
              "aungkomyint/halo-rota-transfer:bridge_rota@train": "/data/bridge_rota.jsonl",
              "aungkomyint/halo-rota-transfer:bridge_distill@train": "/data/bridge_distill.jsonl",
              "aungkomyint/deepseek-reasoning-rota-sudoku:rota@train": "/data/bridge_distill.jsonl",
              "aungkomyint/halo-rota-transfer:bridge_bias3x@train": "/data/bridge_bias3x.jsonl",
              "aungkomyint/halo-rota-transfer:stage1_v2@train": "/data/stage1_v2.jsonl",
              "aungkomyint/halo-rota-transfer:stage1_v3@train": "/data/stage1_v3.jsonl"}


def _sh(cmd: str, log: str | None = None):
    import subprocess
    print("+", cmd, flush=True)
    if log:
        cmd = f"set -o pipefail; {cmd} 2>&1 | tee {log}"
    subprocess.run(["bash", "-lc", cmd], cwd="/workspace", check=True)


@app.function(volumes=VOLS, timeout=600)
def upload(files: dict[str, bytes]):
    for name, blob in files.items():
        pathlib.Path("/data", name).write_bytes(blob)
    data_vol.commit()
    return sorted(os.listdir("/data"))


@app.local_entrypoint()
def upload_data(src: str):
    import json
    files = {}
    for name in ["stage1_puzzles.jsonl", "bridge_rota.jsonl", "eval.jsonl"]:
        lines = open(os.path.join(src, name), encoding="utf-8").read().splitlines()
        if name != "eval.jsonl":  # trainers read the messages column only
            lines = [json.dumps({"messages": json.loads(x)["messages"]}) for x in lines]
        files[name] = ("\n".join(lines) + "\n").encode()
    print(upload.remote(files))


@app.function(gpu="H100", volumes=VOLS, timeout=4 * 3600)
def train(config: str, out: str, model: str = BASE, extra: str = ""):
    import re
    text = pathlib.Path("/workspace/competition/sched_transfer/configs", config).read_text()
    for hub, local in LOCAL_DATA.items():
        text = text.replace(hub, local)
    text = re.sub(r"(?m)^model_name_or_path: .*$", f"model_name_or_path: {model}", text)
    text = re.sub(r"(?m)^output_dir: .*$", f"output_dir: {out}", text)
    cfg = f"/tmp/{config}"
    pathlib.Path(cfg).write_text(text)
    os.makedirs("/ckpt/logs", exist_ok=True)
    _sh(f"python scripts/training/sft.py {cfg} {extra}", log=f"/ckpt/logs/{pathlib.Path(out).name}.log")
    ckpt_vol.commit()
    cache_vol.commit()
    return out


@app.function(gpu="H100", volumes=VOLS, timeout=3600)
def merge(adapter: str, out: str):
    _sh(f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {adapter} --output_dir {out}")
    ckpt_vol.commit()
    return out


@app.function(gpu="H100", volumes=VOLS, timeout=6 * 3600)
def run_eval(name: str, model: str = BASE, adapter: str = "", extra: str = ""):
    out = f"/ckpt/eval/{name}"
    ad = f"--adapter {adapter}" if adapter else ""
    _sh(f"python competition/sched_transfer/eval.py --model {model} {ad} --data /data/eval.jsonl --out {out} {extra}",
        log=f"/tmp/eval-{name}.log")
    pathlib.Path(out, "eval.log").write_text(pathlib.Path(f"/tmp/eval-{name}.log").read_text())
    ckpt_vol.commit()
    cache_vol.commit()
    return pathlib.Path(out, "summary.json").read_text()


@app.function(gpu="H100", volumes=VOLS, timeout=6 * 3600, image=vllm_image)
def run_eval_fast(name: str, model: str = BASE, adapter: str = "", extra: str = ""):
    """The same eval.py with --engine vllm: identical prompts, sampling settings and grader, ~10x faster."""
    out = f"/ckpt/eval/{name}"
    ad = f"--adapter {adapter}" if adapter else ""
    _sh(f"python competition/sched_transfer/eval.py --engine vllm --model {model} {ad} --data /data/eval.jsonl "
        f"--out {out} {extra}", log=f"/tmp/eval-{name}.log")
    pathlib.Path(out, "eval.log").write_text(pathlib.Path(f"/tmp/eval-{name}.log").read_text())
    ckpt_vol.commit()
    cache_vol.commit()
    return pathlib.Path(out, "summary.json").read_text()


@app.local_entrypoint()
def evaluate_fast(name: str = "base", model: str = BASE, adapter: str = "", extra: str = ""):
    print(run_eval_fast.remote(name, model, adapter, extra))


@app.local_entrypoint()
def evaluate(name: str = "base", model: str = BASE, adapter: str = "", extra: str = ""):
    print(run_eval.remote(name, model, adapter, extra))


@app.local_entrypoint()
def train_one(config: str, out: str, model: str = BASE, extra: str = ""):
    print(train.remote(config, out, model, extra))


@app.local_entrypoint()
def merge_one(adapter: str, out: str):
    print(merge.remote(adapter, out))


@app.local_entrypoint()
def pipeline(skip_stage1: bool = False):
    s1 = "/ckpt/stage1-lora"
    s1m = "/ckpt/stage1-merged"
    run_a = train.spawn("stage2-bridge.yaml", "/ckpt/runA-lora", BASE)  # control: base -> bridge
    if not skip_stage1:
        train.remote("stage1-puzzles.yaml", s1)
        merge.remote(s1, s1m)
    run_b = train.spawn("stage2-bridge.yaml", "/ckpt/runB-lora", s1m)  # puzzles -> bridge
    ev_c = run_eval.spawn("C-puzzles-only", s1m)
    run_a.get()
    ev_a = run_eval.spawn("A-bridge-only", BASE, "/ckpt/runA-lora")
    run_b.get()
    ev_b = run_eval.spawn("B-puzzles-then-bridge", s1m, "/ckpt/runB-lora")
    for name, h in [("C", ev_c), ("A", ev_a), ("B", ev_b)]:
        print(name, h.get())
