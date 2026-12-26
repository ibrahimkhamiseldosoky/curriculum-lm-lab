"""Stage 4: train and freeze the small reference model for difficulty scores.

The reference model trains on a fixed random subset of train-split blocks
only. Validation and test data are never used. The frozen model is written to
artifacts/reference_model/ and is not overwritten.

Example:
    python scripts/train_reference.py
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curriculum_lab.config import load_config, resolve_paths, save_yaml  # noqa: E402
from curriculum_lab.data.download import sha256_file  # noqa: E402
from curriculum_lab.data.pack import PackedBlocks  # noqa: E402
from curriculum_lab.model.transformer import GPT, GPTConfig  # noqa: E402
from curriculum_lab.samplers import ShuffledSampler  # noqa: E402
from curriculum_lab.training.checkpoint import save_checkpoint  # noqa: E402
from curriculum_lab.training.train import set_global_seed  # noqa: E402
from curriculum_lab.training.scheduler import build_scheduler  # noqa: E402
from curriculum_lab.training.optimizer import build_optimizer  # noqa: E402


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[reference] requested device '{requested}' but CUDA is not available; using cpu")
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the frozen Stage 4 reference model")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "reference_model.yaml"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "reference_model"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    meta_path = out_dir / "reference_model_meta.json"
    if meta_path.exists():
        raise SystemExit(
            f"{meta_path} already exists. The reference model is frozen; "
            "pass a new --out-dir to train another one."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg["training"]
    mcfg = cfg["model"]
    cal_cfg = cfg.get("calibration") or {}
    paths = resolve_paths(cfg)
    blocks = PackedBlocks.from_processed_dir(paths["processed_dir"], "train")
    context_length = int(mcfg["context_length"])
    if blocks.context_length != context_length:
        raise SystemExit(
            f"Packed context length {blocks.context_length} != model context_length {context_length}"
        )

    seed = int(tcfg["seed"])
    set_global_seed(seed)
    device = resolve_device(str(tcfg.get("device", "cuda")))
    precision = str(tcfg.get("precision", "fp16")).lower()
    if device.type != "cuda":
        precision = "fp32"
    if precision not in ("fp32", "fp16", "bf16"):
        raise SystemExit(f"Unsupported precision: {precision}")
    use_amp = precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    def autocast_ctx():
        return torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=amp_dtype, enabled=use_amp)

    model_cfg = GPTConfig.from_dict(mcfg)
    model = GPT(model_cfg)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.init_weights(generator=gen)
    param_count = model.num_parameters()
    model.to(device)

    batch_cfg = tcfg["batch"]
    micro_batch_size = int(batch_cfg["micro_batch_size"])
    grad_accum = int(batch_cfg["grad_accum_steps"])
    tokens_per_step = micro_batch_size * grad_accum * context_length
    max_tokens = int(tcfg["budget"]["max_tokens"])
    if max_tokens < tokens_per_step:
        raise SystemExit(
            f"reference budget.max_tokens ({max_tokens}) < one full step ({tokens_per_step})"
        )
    total_steps = max_tokens // tokens_per_step

    # Fixed train-only calibration blocks.
    n_calibration = min(int(cal_cfg.get("blocks", 4096)), blocks.num_blocks)
    if n_calibration <= 0:
        raise SystemExit("calibration.blocks must be positive")
    cal_seed = int(cal_cfg.get("seed", 4242))
    rng = np.random.default_rng(cal_seed)
    cal_ids = np.sort(rng.choice(blocks.num_blocks, size=n_calibration, replace=False)).astype(np.int64)
    cal_sha256 = hashlib.sha256(cal_ids.astype("<i8").tobytes()).hexdigest()

    sampler = ShuffledSampler(num_examples=n_calibration, seed=seed)
    optimizer = build_optimizer(model, tcfg)
    scheduler = build_scheduler(tcfg, total_steps)
    grad_clip = float(tcfg["optimizer"].get("grad_clip", 1.0))
    scaler_enabled = use_amp and precision == "fp16"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    log_every = max(1, int(tcfg.get("logging", {}).get("interval_steps", 25)))
    log_path = out_dir / "reference_train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    print(
        f"[reference] params={param_count} device={device} precision={precision} "
        f"calibration_blocks={n_calibration} (seed {cal_seed}) steps={total_steps} "
        f"tokens={total_steps * tokens_per_step}",
        flush=True,
    )
    model.train()
    t0 = time.perf_counter()
    steps_since_log = 0
    loss_sum = 0.0
    last_log = {}
    with open(log_path, "a", encoding="utf-8") as log_f:
        for step in range(total_steps):
            lr = scheduler.lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            micro_sum = 0.0
            for _ in range(grad_accum):
                local_ids = sampler.next_ids(micro_batch_size)
                x, y = blocks.get_batch(cal_ids[local_ids], device)
                with autocast_ctx():
                    _, loss = model(x, y)
                scaler.scale(loss / float(grad_accum)).backward()
                micro_sum += float(loss.item())
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            loss_sum += micro_sum / float(grad_accum)
            steps_since_log += 1
            done = step + 1
            if done % log_every == 0 or done == total_steps:
                elapsed = time.perf_counter() - t0
                last_log = {
                    "step": done,
                    "tokens_seen": done * tokens_per_step,
                    "lr": lr,
                    "train_loss": loss_sum / float(steps_since_log),
                    "grad_norm": grad_norm,
                    "elapsed_s": elapsed,
                    "tokens_per_sec": (done * tokens_per_step) / max(elapsed, 1e-9),
                }
                log_f.write(json.dumps(last_log) + "\n")
                log_f.flush()
                print(
                    f"[reference] step {done}/{total_steps} tokens={last_log['tokens_seen']} "
                    f"loss={last_log['train_loss']:.4f} tok/s={last_log['tokens_per_sec']:.0f}",
                    flush=True,
                )
                loss_sum = 0.0
                steps_since_log = 0

    wall = time.perf_counter() - t0
    model_path = out_dir / "reference_model.pt"
    save_checkpoint(
        model_path,
        {
            "model": model.state_dict(),
            "model_config": model_cfg.to_dict(),
            "step": total_steps,
            "tokens_seen": total_steps * tokens_per_step,
        },
    )
    save_yaml(cfg, out_dir / "reference_config.yaml")
    gpu_name = None
    if torch.cuda.is_available() and device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
    meta = {
        "name": cfg.get("name", "reference_model"),
        "role": "Stage 4 frozen reference model for story difficulty scores; not one of the four arms",
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "seed": seed,
        "model_config": model_cfg.to_dict(),
        "param_count": param_count,
        "device": str(device),
        "precision": precision,
        "gpu": gpu_name,
        "train_split": "train",
        "validation_or_test_used": False,
        "calibration": {
            "selection": "random subset of train-split packed blocks without replacement",
            "blocks": n_calibration,
            "seed": cal_seed,
            "block_ids_sha256": cal_sha256,
            "first_block_id": int(cal_ids[0]),
            "last_block_id": int(cal_ids[-1]),
        },
        "training": {
            "micro_batch_size": micro_batch_size,
            "grad_accum_steps": grad_accum,
            "tokens_per_step": tokens_per_step,
            "total_steps": total_steps,
            "tokens_seen": total_steps * tokens_per_step,
            "budget_max_tokens": max_tokens,
            "final_train_loss": last_log.get("train_loss"),
            "tokens_per_sec": (total_steps * tokens_per_step) / max(wall, 1e-9),
            "wall_time_seconds": wall,
        },
        "files": {
            "model": "reference_model.pt",
            "model_sha256": sha256_file(model_path),
            "train_log": "reference_train_log.jsonl",
            "train_log_sha256": sha256_file(log_path),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[reference] saved -> {model_path} ({model_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"[reference] meta  -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
