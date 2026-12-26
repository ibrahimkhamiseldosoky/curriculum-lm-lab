"""Shared training loop. Every arm uses this loop; only the sampler differs."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from ..config import ROOT, load_yaml, resolve_paths, save_yaml
from ..data.pack import PackedBlocks
from ..evaluation.generation import generate
from ..evaluation.metrics import ExposureTracker, current_rss_mb
from ..evaluation.validation import evaluate
from ..model.transformer import GPT, GPTConfig
from ..samplers import build_sampler
from ..samplers.probes import (
    DEFAULT_MIN_PROBE_BLOCKS_PER_BUCKET,
    DEFAULT_PROBE_BLOCKS_PER_BUCKET,
    DEFAULT_PROBE_SEED,
    is_sha1_hex,
    probe_set_fingerprint,
    validate_probe_sets,
)
from .checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from .optimizer import build_optimizer
from .scheduler import build_scheduler

logger_name = "curriculum_lab.train"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10
        )
        if commit.returncode == 0:
            info["commit"] = commit.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True, timeout=10
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
    except Exception:
        pass
    return info


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "git": _git_info(),
    }
    for mod in ("tokenizers", "huggingface_hub", "yaml", "psutil"):
        try:
            info[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:
            info[mod] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "total_memory_mb": float(props.total_memory) / (1024.0 * 1024.0),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        }
    return info


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[train] requested device '{requested}' but CUDA is not available; using cpu")
        return torch.device("cpu")
    return torch.device(requested)


class Trainer:
    def __init__(self, cfg: Dict[str, Any], run_dir: Path, resume_path: Optional[Path] = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.resume_path = Path(resume_path) if resume_path else None
        if self.run_dir.exists() and any(self.run_dir.iterdir()) and self.resume_path is None:
            raise FileExistsError(
                f"Run directory {self.run_dir} is not empty. Choose a new run_name (runs are never overwritten)."
            )
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.log = self._setup_logger()

        self.training = cfg["training"]
        self.seed = int(self.training["seed"])
        self.device = resolve_device(str(self.training.get("device", "cuda")))
        self.device_type = "cuda" if self.device.type == "cuda" else "cpu"
        precision = str(self.training.get("precision", "fp32")).lower()
        if self.device.type != "cuda":
            precision = "fp32"
        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"Unsupported precision: {precision}")
        self.precision = precision
        self.use_amp = precision in ("fp16", "bf16")
        self.amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

        set_global_seed(self.seed)

        # ---- model (identical architecture + init rule for every arm) ----
        self.model_cfg_dict = cfg["model"]
        self.model_cfg = GPTConfig.from_dict(self.model_cfg_dict)
        self.model = GPT(self.model_cfg)
        init_seed = self.training.get("model_init_seed")
        init_seed = self.seed if init_seed is None else int(init_seed)
        self.model_init_seed = int(init_seed)
        gen = torch.Generator(device="cpu").manual_seed(self.model_init_seed)
        self.model.init_weights(generator=gen)
        self.param_count = self.model.num_parameters()
        self.param_count_non_embedding = self.model.num_parameters(exclude_embeddings=True)
        self.model.to(self.device)

        # ---- data ----
        paths = resolve_paths(cfg)
        self.paths = paths
        processed_dir = paths["processed_dir"]
        self.train_blocks = PackedBlocks.from_processed_dir(processed_dir, "train")
        self.val_blocks = PackedBlocks.from_processed_dir(processed_dir, "validation")
        self.test_blocks = None
        test_meta = processed_dir / "test_blocks_meta.json"
        if test_meta.exists():
            self.test_blocks = PackedBlocks.from_processed_dir(processed_dir, "test")
        if self.train_blocks.context_length != self.model_cfg.context_length:
            raise ValueError(
                f"Packed context length {self.train_blocks.context_length} != model context_length {self.model_cfg.context_length}"
            )
        self.context_length = self.model_cfg.context_length
        self._check_tokenizer(cfg)

        # ---- batching and budget ----
        batch_cfg = self.training["batch"]
        self.micro_batch_size = int(batch_cfg["micro_batch_size"])
        self.grad_accum = int(batch_cfg["grad_accum_steps"])
        self.tokens_per_step = self.micro_batch_size * self.grad_accum * self.context_length
        max_tokens = int(self.training["budget"]["max_tokens"])
        if max_tokens < self.tokens_per_step:
            raise ValueError(
                f"budget.max_tokens ({max_tokens}) is smaller than one full step "
                f"({self.tokens_per_step} = micro_batch_size {self.micro_batch_size} x "
                f"grad_accum_steps {self.grad_accum} x context_length {self.context_length})"
            )
        self.max_tokens = max_tokens
        self.total_steps = max_tokens // self.tokens_per_step
        self.planned_tokens = self.total_steps * self.tokens_per_step
        self.effective_batch_tokens = self.tokens_per_step

        # ---- optimizer / scheduler / scaler ----
        self.optimizer = build_optimizer(self.model, self.training)
        self.scheduler = build_scheduler(self.training, self.total_steps)
        self.grad_clip = float(self.training["optimizer"].get("grad_clip", 1.0))
        self.scaler = self._build_scaler()

        # ---- sampler / exposure tracker ----
        probe_cfg = cfg.get("probe") or self.training.get("probe") or {}
        self.sampler = build_sampler(
            cfg["sampler"],
            num_examples=self.train_blocks.num_blocks,
            seed=self.seed,
            probe_cfg=probe_cfg,
            difficulty_cfg=self.training.get("difficulty"),
        )
        self.sampler.on_train_start(
            total_steps=self.total_steps,
            tokens_per_step=self.tokens_per_step,
            context_length=self.context_length,
        )
        self.tracker = ExposureTracker(self.train_blocks.num_blocks)

        # ---- probe sets: train-only, fixed, never used for gradient updates ----
        eval_cfg = self.training["evaluation"]
        self.min_probe_blocks = int(
            eval_cfg.get("min_probe_blocks_per_bucket", DEFAULT_MIN_PROBE_BLOCKS_PER_BUCKET)
        )
        self.probe_seed = int(probe_cfg.get("seed", DEFAULT_PROBE_SEED))
        self.probe_blocks_per_bucket = int(
            probe_cfg.get("blocks_per_bucket", DEFAULT_PROBE_BLOCKS_PER_BUCKET)
        )
        raw_probes = self.sampler.probe_sets()
        self.probe_sets: Dict[str, np.ndarray] = {}
        self.probe_mask: Optional[np.ndarray] = None
        self.probe_fingerprint: Optional[str] = None
        self.candidate_buckets_sha1: Optional[str] = None
        if raw_probes is not None:
            if self.probe_blocks_per_bucket < self.min_probe_blocks:
                raise ValueError(
                    f"probe.blocks_per_bucket ({self.probe_blocks_per_bucket}) is smaller than "
                    f"evaluation.min_probe_blocks_per_bucket ({self.min_probe_blocks})"
                )
            self.probe_sets = validate_probe_sets(
                raw_probes, self.train_blocks.num_blocks, self.min_probe_blocks
            )
            sizes = {k: int(len(v)) for k, v in self.probe_sets.items()}
            if any(size != self.probe_blocks_per_bucket for size in sizes.values()):
                raise ValueError(
                    f"Every probe bucket must have exactly probe.blocks_per_bucket "
                    f"({self.probe_blocks_per_bucket}) blocks; got {sizes}"
                )
            info = self.sampler.probe_info()
            if not isinstance(info, dict):
                raise TypeError("sampler.probe_info() must return a dict")
            if info.get("seed") is None or int(info["seed"]) != self.probe_seed:
                raise ValueError(
                    f"Sampler probe seed ({info.get('seed')}) != configured probe.seed "
                    f"({self.probe_seed}); all arms and run seeds must use the fixed probe seed"
                )
            if info.get("blocks_per_bucket") is None or int(info["blocks_per_bucket"]) != self.probe_blocks_per_bucket:
                raise ValueError(
                    f"Sampler probe blocks_per_bucket ({info.get('blocks_per_bucket')}) != "
                    f"configured probe.blocks_per_bucket ({self.probe_blocks_per_bucket})"
                )
            candidate_sha1 = info.get("candidate_buckets_sha1")
            if not is_sha1_hex(candidate_sha1):
                raise ValueError(
                    "sampler.probe_info() must include candidate_buckets_sha1 as a "
                    "40-character lowercase hex SHA-1 (use samplers.probes.bucket_map_fingerprint "
                    "on the frozen bucket map)"
                )
            self.candidate_buckets_sha1 = candidate_sha1
            self.probe_mask = np.zeros(self.train_blocks.num_blocks, dtype=bool)
            for ids in self.probe_sets.values():
                self.probe_mask[ids] = True
            self.probe_fingerprint = probe_set_fingerprint(self.probe_sets)
            if not is_sha1_hex(self.probe_fingerprint):
                raise ValueError("Probe set fingerprint is not a hex SHA-1")

        # ---- logging cadence ----
        ckpt_cfg = self.training["checkpoint"]
        log_cfg = self.training["logging"]
        self.eval_interval = int(eval_cfg["interval_tokens"])
        self.eval_batch_size = int(eval_cfg.get("batch_size", 32))
        self.max_val_blocks = eval_cfg.get("max_validation_blocks")
        if "final_max_validation_blocks" in eval_cfg:
            self.final_max_val_blocks = eval_cfg.get("final_max_validation_blocks")
        else:
            self.final_max_val_blocks = self.max_val_blocks
        self.max_test_blocks = eval_cfg.get("max_test_blocks")
        self.run_test_at_end = bool(eval_cfg.get("run_test_at_end", True))
        self.ckpt_interval = int(ckpt_cfg["interval_tokens"])
        self.ckpt_keep_last = int(ckpt_cfg.get("keep_last", 3))
        self.log_every_steps = int(log_cfg.get("interval_steps", 10))
        self.sample_prompts = list(log_cfg.get("sample_prompts") or [])
        self.max_new_tokens = int(log_cfg.get("max_new_tokens", 64))
        self.temperature = float(log_cfg.get("temperature", 0.8))
        self.top_k = log_cfg.get("top_k", 50)
        self.generation_seed = int(log_cfg.get("generation_seed", 1234))
        self.tokenizer = None
        self.tokenizer_cfg = None
        if self.sample_prompts:
            from ..data.tokenize import load_tokenizer, load_tokenizer_config

            self.tokenizer = load_tokenizer(cfg)
            self.tokenizer_cfg = load_tokenizer_config(cfg)
            self.eos_id = int(self.tokenizer_cfg["eos_id"])

        # ---- run state ----
        self.step = 0
        self.tokens_seen = 0
        self.prior_wall_s = 0.0
        self.prior_eval_s = 0.0
        self.best_val_loss: Optional[float] = None
        self._eval_time_s = 0.0
        self.last_val_record: Optional[Dict[str, Any]] = None
        self.last_test_record: Optional[Dict[str, Any]] = None
        self._t_run_start: Optional[float] = None
        self._reset_interval_stats()
        self.next_eval_tokens = self.eval_interval
        self.next_ckpt_tokens = self.ckpt_interval

        if self.resume_path is not None:
            self._load_resume(self.resume_path)
        else:
            self._write_run_metadata()
        self.log.info(
            "run_dir=%s device=%s precision=%s params=%d tokens/step=%d total_steps=%d "
            "max_tokens=%d planned_tokens=%d unused_budget_tokens=%d",
            self.run_dir, self.device, self.precision, self.param_count,
            self.tokens_per_step, self.total_steps, self.max_tokens,
            self.planned_tokens, self.max_tokens - self.planned_tokens,
        )
        if self.probe_fingerprint is not None:
            self.log.info(
                "probe sets: %d buckets, sizes=%s, probe_seed=%d, probe_sets_sha1=%s, "
                "candidate_buckets_sha1=%s (excluded from gradient updates)",
                len(self.probe_sets),
                {k: int(len(v)) for k, v in self.probe_sets.items()},
                self.probe_seed,
                self.probe_fingerprint,
                self.candidate_buckets_sha1,
            )

    # ------------------------------------------------------------------ setup
    def _setup_logger(self) -> logging.Logger:
        name = f"{logger_name}.{self.run_dir.name}.{id(self)}"
        log = logging.getLogger(name)
        log.setLevel(logging.INFO)
        log.propagate = False
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh = logging.FileHandler(self.run_dir / "train.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)
        return log

    def _check_tokenizer(self, cfg: Dict[str, Any]) -> None:
        from ..data.tokenize import tokenizer_dir_for

        tok_dir = tokenizer_dir_for(cfg)
        cfg_path = tok_dir / "tokenizer_config.json"
        if cfg_path.exists():
            tok_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if int(tok_cfg["vocab_size"]) != int(self.model_cfg.vocab_size):
                raise ValueError(
                    f"Tokenizer vocab {tok_cfg['vocab_size']} != model vocab_size {self.model_cfg.vocab_size}"
                )

    def _build_scaler(self):
        enabled = self.use_amp and self.precision == "fp16"
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            try:
                return torch.amp.GradScaler("cuda", enabled=enabled)
            except TypeError:
                pass
        return torch.cuda.amp.GradScaler(enabled=enabled)

    def _autocast_ctx(self):
        return torch.autocast(device_type=self.device_type, dtype=self.amp_dtype, enabled=self.use_amp)

    def _write_run_metadata(self) -> None:
        save_yaml(self.cfg, self.run_dir / "run_config.yaml")
        env = environment_info()
        (self.run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
        model_info = {
            "param_count": self.param_count,
            "param_count_excluding_embeddings": self.param_count_non_embedding,
            "vocab_size": self.model_cfg.vocab_size,
            "model_init_seed": self.model_init_seed,
            "config": self.model_cfg.to_dict(),
            "trainable_tensors": len({id(p) for p in self.model.parameters()}),
        }
        (self.run_dir / "model_info.json").write_text(json.dumps(model_info, indent=2), encoding="utf-8")
        self._write_provenance_metadata(env)

    def _write_provenance_metadata(self, env: Dict[str, Any]) -> None:
        """Write reproducible provenance: hashes, fingerprints, environment."""
        paths = self.paths
        manifests = paths["manifests_dir"]
        tokenizer_name = str(self.cfg["data"]["tokenizer"]["name"])
        tok_dir = paths["tokenizer_dir"] / tokenizer_name
        difficulty_cfg = self.training.get("difficulty") or {}
        packing_meta: Dict[str, Any] = {}
        packing_path = manifests / "packing_manifest.json"
        if packing_path.exists():
            raw = json.loads(packing_path.read_text(encoding="utf-8"))
            packing_meta = {
                "splits": {
                    name: {
                        "num_blocks": split.get("num_blocks"),
                        "blocks_sha256": split.get("blocks_sha256"),
                    }
                    for name, split in (raw.get("splits") or {}).items()
                }
            }
        tokenizer_manifest: Dict[str, Any] = {}
        tok_manifest_path = manifests / "tokenizer_manifest.json"
        if tok_manifest_path.exists():
            raw = json.loads(tok_manifest_path.read_text(encoding="utf-8"))
            tokenizer_manifest = {
                "name": raw.get("name"),
                "vocab_size": raw.get("vocab_size"),
                "tokenizer_sha256": raw.get("tokenizer_sha256"),
                "trained_on_split": raw.get("trained_on_split"),
            }
        difficulty_meta = {
            "candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_sets_sha1": self.probe_fingerprint,
            "probe_seed": self.probe_seed if self.probe_fingerprint is not None else None,
            "probe_blocks_per_bucket": (
                self.probe_blocks_per_bucket if self.probe_fingerprint is not None else None
            ),
            "min_probe_blocks_per_bucket": self.min_probe_blocks,
            "num_blocks": self.train_blocks.num_blocks,
            "meta_file_sha256": _sha256_file(
                Path(difficulty_cfg["meta_path"])
                if difficulty_cfg.get("meta_path") and Path(difficulty_cfg["meta_path"]).is_absolute()
                else ROOT / difficulty_cfg["meta_path"]
            ) if difficulty_cfg.get("meta_path") else None,
            "buckets_file_sha256": _sha256_file(
                Path(difficulty_cfg["buckets_path"])
                if difficulty_cfg.get("buckets_path") and Path(difficulty_cfg["buckets_path"]).is_absolute()
                else ROOT / difficulty_cfg["buckets_path"]
            ) if difficulty_cfg.get("buckets_path") else None,
            "probes_file_sha256": _sha256_file(
                Path(difficulty_cfg["probes_path"])
                if difficulty_cfg.get("probes_path") and Path(difficulty_cfg["probes_path"]).is_absolute()
                else ROOT / difficulty_cfg["probes_path"]
            ) if difficulty_cfg.get("probes_path") else None,
        }
        metadata = {
            "schema_version": 1,
            "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "run_name": self.run_dir.name,
            "arm": self.cfg.get("name"),
            "description": self.cfg.get("description"),
            "seed": self.seed,
            "model_init_seed": self.model_init_seed,
            "device": str(self.device),
            "precision": self.precision,
            "sampler_type": self.cfg["sampler"]["type"],
            "sampler_config": self.cfg["sampler"],
            "probe_config": self.cfg.get("probe") or self.training.get("probe") or {},
            "budget": {
                "max_tokens": self.max_tokens,
                "tokens_per_step": self.tokens_per_step,
                "total_steps": self.total_steps,
                "planned_tokens": self.planned_tokens,
            },
            "config_sha256": _canonical_sha256(self.cfg),
            "model_config_sha256": _canonical_sha256(self.model_cfg.to_dict()),
            "git": env.get("git"),
            "environment": env,
            "fingerprints": {
                "dataset": {
                    "revision": self.cfg["data"]["dataset"].get("revision"),
                    "packing": packing_meta,
                    "tokenizer_manifest": tokenizer_manifest,
                },
                "tokenizer": {
                    "name": tokenizer_name,
                    "tokenizer_json_sha256": _sha256_file(tok_dir / "tokenizer.json"),
                    "tokenizer_config_sha256": _sha256_file(tok_dir / "tokenizer_config.json"),
                },
                "difficulty": difficulty_meta,
            },
            "full_config": self.cfg,
        }
        (self.run_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def _reset_interval_stats(self) -> None:
        self._int_steps = 0
        self._int_loss_sum = 0.0
        self._int_time = 0.0
        self._int_tokens = 0
        self._int_last_time = None

    # ------------------------------------------------------------------ resume
    def _load_resume(self, path: Path) -> None:
        ckpt = load_checkpoint(path, map_location="cpu")
        if ckpt.get("model_config") != self.model_cfg.to_dict():
            raise ValueError("Checkpoint model configuration does not match the current config")
        saved_sampler_type = ckpt.get("sampler", {}).get("type")
        if saved_sampler_type != self.cfg["sampler"]["type"]:
            raise ValueError(
                f"Checkpoint sampler '{saved_sampler_type}' != configured sampler '{self.cfg['sampler']['type']}'"
            )
        saved_total_steps = ckpt.get("total_steps", ckpt.get("trainer_state", {}).get("total_steps"))
        if saved_total_steps is not None and int(saved_total_steps) != self.total_steps:
            raise ValueError(
                f"Checkpoint total_steps ({saved_total_steps}) != configured total_steps "
                f"({self.total_steps}); the learning-rate schedule needs the same budget"
            )
        saved_probe = ckpt.get("probe_sets_sha1")
        if saved_probe != self.probe_fingerprint:
            raise ValueError(
                f"Checkpoint probe_sets_sha1 ({saved_probe}) != current probe sets "
                f"({self.probe_fingerprint}); probe sets must stay fixed across resume"
            )
        saved_candidates = ckpt.get("probe_candidate_buckets_sha1")
        if saved_candidates != self.candidate_buckets_sha1:
            raise ValueError(
                f"Checkpoint probe_candidate_buckets_sha1 ({saved_candidates}) != current buckets "
                f"({self.candidate_buckets_sha1}); difficulty buckets must stay fixed across resume"
            )
        saved_probe_seed = ckpt.get("probe_seed")
        if saved_probe_seed is not None and int(saved_probe_seed) != self.probe_seed:
            raise ValueError(
                f"Checkpoint probe_seed ({saved_probe_seed}) != configured probe.seed ({self.probe_seed})"
            )
        saved_probe_count = ckpt.get("probe_blocks_per_bucket")
        if saved_probe_count is not None and int(saved_probe_count) != self.probe_blocks_per_bucket:
            raise ValueError(
                f"Checkpoint probe.blocks_per_bucket ({saved_probe_count}) != configured "
                f"probe.blocks_per_bucket ({self.probe_blocks_per_bucket})"
            )
        saved_min_probe = ckpt.get("min_probe_blocks_per_bucket")
        if saved_min_probe is not None and int(saved_min_probe) != self.min_probe_blocks:
            raise ValueError(
                f"Checkpoint evaluation.min_probe_blocks_per_bucket ({saved_min_probe}) != configured "
                f"({self.min_probe_blocks})"
            )
        saved_config = ckpt.get("config")
        if saved_config is not None and json.dumps(saved_config, sort_keys=True, default=str) != json.dumps(
            self.cfg, sort_keys=True, default=str
        ):
            raise ValueError(
                "Checkpoint configuration does not match the current configuration; "
                "resume only with identical config"
            )
        saved_config_sha = ckpt.get("config_sha256")
        if saved_config_sha is not None and saved_config_sha != _canonical_sha256(self.cfg):
            raise ValueError("Checkpoint config_sha256 does not match the current configuration")
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device)
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.sampler.load_state_dict(ckpt["sampler"])
        self.tracker.load_state_dict(ckpt["tracker"])
        restore_rng_state(ckpt["rng"])
        self.step = int(ckpt["step"])
        self.tokens_seen = int(ckpt["tokens_seen"])
        self._truncate_jsonl_after_step(self.step)
        ts = ckpt.get("trainer_state", {})
        self.prior_wall_s = float(ts.get("wall_time_seconds", 0.0))
        self.prior_eval_s = float(ts.get("eval_time_seconds", 0.0))
        self.best_val_loss = ts.get("best_val_loss")
        # Restore the logging-interval accumulators so a log record spanning
        # the resume boundary has the same windowed mean as an uninterrupted run.
        self._int_steps = int(ts.get("int_steps", 0))
        self._int_loss_sum = float(ts.get("int_loss_sum", 0.0))
        self._int_time = float(ts.get("int_time", 0.0))
        self._int_tokens = int(ts.get("int_tokens", 0))
        self.next_eval_tokens = max(self.eval_interval, ((self.tokens_seen // self.eval_interval) + 1) * self.eval_interval)
        self.next_ckpt_tokens = max(self.ckpt_interval, ((self.tokens_seen // self.ckpt_interval) + 1) * self.ckpt_interval)
        self.log.info("resumed from %s at step=%d tokens_seen=%d", path, self.step, self.tokens_seen)

    def _truncate_jsonl_after_step(self, step: int) -> None:
        """Drop log records past a resume checkpoint (crash-recovery safety).

        Records at the checkpoint step are kept because the checkpoint was
        written after they were flushed. Later records were produced after
        the checkpoint and would otherwise be duplicated on resume.
        """
        for name in (
            "metrics.jsonl",
            "evals.jsonl",
            "sampler_stats.jsonl",
            "generations.jsonl",
            "sampled_ids.jsonl",
        ):
            path = self.run_dir / name
            if not path.exists():
                continue
            kept = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec_step = rec.get("step")
                if rec_step is not None and int(rec_step) > step:
                    continue
                kept.append(line)
            path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

    # ------------------------------------------------------------------ helpers
    def elapsed_s(self) -> float:
        base = self.prior_wall_s
        if self._t_run_start is not None:
            base += time.perf_counter() - self._t_run_start
        return base

    def _vram_stats(self) -> Dict[str, float]:
        if self.device.type != "cuda":
            return {"vram_allocated_mb": 0.0, "vram_reserved_mb": 0.0, "vram_peak_mb": 0.0}
        mb = 1024.0 * 1024.0
        return {
            "vram_allocated_mb": torch.cuda.memory_allocated() / mb,
            "vram_reserved_mb": torch.cuda.memory_reserved() / mb,
            "vram_peak_mb": torch.cuda.max_memory_allocated() / mb,
        }

    def _append_jsonl(self, name: str, record: Dict[str, Any]) -> None:
        with open(self.run_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _fsync_jsonl_logs(self) -> None:
        for name in (
            "metrics.jsonl",
            "evals.jsonl",
            "sampler_stats.jsonl",
            "generations.jsonl",
            "sampled_ids.jsonl",
        ):
            path = self.run_dir / name
            if not path.exists():
                continue
            try:
                with open(path, "r+b") as f:
                    f.flush()
                    os.fsync(f.fileno())
            except OSError:
                pass

    # ------------------------------------------------------------------ checkpoint
    def _save_checkpoint(self, filename: str) -> Path:
        payload = {
            "version": 1,
            "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "sampler": self.sampler.state_dict(),
            "tracker": self.tracker.state_dict(),
            "rng": capture_rng_state(),
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "total_steps": self.total_steps,
            "max_tokens": self.max_tokens,
            "probe_sets_sha1": self.probe_fingerprint,
            "probe_candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_seed": self.probe_seed,
            "probe_blocks_per_bucket": self.probe_blocks_per_bucket,
            "min_probe_blocks_per_bucket": self.min_probe_blocks,
            "config": self.cfg,
            "config_sha256": _canonical_sha256(self.cfg),
            "model_config": self.model_cfg.to_dict(),
            "trainer_state": {
                "wall_time_seconds": self.elapsed_s(),
                "eval_time_seconds": self.eval_time_s,
                "best_val_loss": self.best_val_loss,
                "total_steps": self.total_steps,
                "max_tokens": self.max_tokens,
                "int_steps": self._int_steps,
                "int_loss_sum": self._int_loss_sum,
                "int_time": self._int_time,
                "int_tokens": self._int_tokens,
            },
        }
        ckpt_dir = self.run_dir / "checkpoints"
        # Make JSONL records up to this step durable before the checkpoint is
        # committed; resume truncates anything written after the checkpoint.
        self._fsync_jsonl_logs()
        path = save_checkpoint(ckpt_dir / filename, payload)
        # Prune old periodic checkpoints, keep the newest `keep_last`.
        periodic = sorted(ckpt_dir.glob("step_*.pt"))
        if len(periodic) > self.ckpt_keep_last:
            for old in periodic[: len(periodic) - self.ckpt_keep_last]:
                try:
                    old.unlink()
                except OSError:
                    pass
        self.log.info("checkpoint saved: %s (%.1f MB)", path.name, path.stat().st_size / (1024.0 * 1024.0))
        return path

    @property
    def eval_time_s(self) -> float:
        return getattr(self, "_eval_time_s", 0.0)

    @eval_time_s.setter
    def eval_time_s(self, value: float) -> None:
        self._eval_time_s = value

    # ------------------------------------------------------------------ eval
    def _generate_samples(self) -> None:
        if not self.sample_prompts or self.tokenizer is None:
            return
        for prompt in self.sample_prompts:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
            if not prompt_ids:
                continue
            gen = torch.Generator(device=self.device.type)
            gen.manual_seed(self.generation_seed + self.step)
            out_ids = generate(
                self.model,
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                eos_id=getattr(self, "eos_id", None),
                generator=gen,
            )
            completion_ids = out_ids[len(prompt_ids):]
            record = {
                "step": self.step,
                "tokens_seen": self.tokens_seen,
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "completion_ids": completion_ids,
                "completion": self.tokenizer.decode(completion_ids, skip_special_tokens=True),
            }
            self._append_jsonl("generations.jsonl", record)

    def _run_eval(self, final: bool = False) -> Dict[str, Any]:
        t0 = time.perf_counter()
        val = evaluate(
            self.model,
            self.val_blocks,
            self.device,
            batch_size=self.eval_batch_size,
            autocast_ctx=self._autocast_ctx,
            max_blocks=self.final_max_val_blocks if final else self.max_val_blocks,
        )
        record = {
            "split": "validation",
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            **val,
            **self._vram_stats(),
            "elapsed_s": self.elapsed_s() + (time.perf_counter() - t0),
        }
        self._append_jsonl("evals.jsonl", record)
        self.last_val_record = record
        if self.best_val_loss is None or val["loss"] < self.best_val_loss:
            self.best_val_loss = val["loss"]
        self.log.info(
            "eval step=%d tokens=%d val_loss=%.4f val_ppl=%.2f (%.1fs)",
            self.step, self.tokens_seen, val["loss"], val["perplexity"], time.perf_counter() - t0,
        )

        if final and self.run_test_at_end and self.test_blocks is not None and self.test_blocks.num_blocks > 0:
            test = evaluate(
                self.model,
                self.test_blocks,
                self.device,
                batch_size=self.eval_batch_size,
                autocast_ctx=self._autocast_ctx,
                max_blocks=self.max_test_blocks,
            )
            test_record = {"split": "test", "step": self.step, "tokens_seen": self.tokens_seen, **test}
            self._append_jsonl("evals.jsonl", test_record)
            self.last_test_record = test_record
            self.log.info("eval step=%d tokens=%d test_loss=%.4f", self.step, self.tokens_seen, test["loss"])

        self._generate_samples()

        # Optional train-only probe losses for adaptive samplers. The sampler
        # declares the probe block IDs; the loop only evaluates them.
        probes = self.sampler.probe_sets()
        probe_losses = None
        probe_records = None
        if self.probe_mask is None:
            if probes is not None:
                raise ValueError("Sampler returned probe sets at eval but declared none at start")
        else:
            if probes is None:
                raise ValueError("Sampler stopped returning probe sets at eval")
            current = validate_probe_sets(probes, self.train_blocks.num_blocks, 1)
            if probe_set_fingerprint(current) != self.probe_fingerprint:
                raise ValueError("Sampler probe sets changed during the run; probe sets must stay fixed")
            probe_losses = {}
            probe_records = {}
            for name in sorted(self.probe_sets):
                # evaluate() uses no_grad, eval mode (dropout off) and a fixed
                # block order, so probe losses are comparable across evals.
                res = evaluate(
                    self.model,
                    self.train_blocks,
                    self.device,
                    batch_size=self.eval_batch_size,
                    autocast_ctx=self._autocast_ctx,
                    indices=self.probe_sets[name],
                )
                probe_losses[name] = float(res["loss"])
                probe_records[name] = res
            self.log.info(
                "eval step=%d tokens=%d probe_losses=%s",
                self.step, self.tokens_seen,
                {k: round(v, 4) for k, v in probe_losses.items()},
            )
        self.sampler.on_eval(self.step, self.tokens_seen, probe_losses=probe_losses)
        sampler_record = {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "sampler": self.sampler.stats(),
            "exposure": self.tracker.summary(),
            "probe_sets_sha1": self.probe_fingerprint,
            "probe_candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_seed": self.probe_seed,
            "probe_losses": probe_records,
        }
        self._append_jsonl("sampler_stats.jsonl", sampler_record)
        self._eval_time_s += time.perf_counter() - t0
        return val

    def _check_gradient_ids(self, ids: np.ndarray) -> None:
        """Validate a gradient batch and reject probe blocks.

        Range checks run before indexing the probe mask, so negative IDs cannot
        use NumPy negative indexing to bypass probe protection.
        """
        raw = np.asarray(ids)
        if raw.ndim != 1:
            raise ValueError("Sampler IDs must be a one-dimensional array")
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(
                f"Sampler IDs must be integers (got {raw.dtype}); non-integer IDs are rejected"
            )
        ids = raw.astype(np.int64, copy=False)
        if ids.size != self.micro_batch_size:
            raise ValueError(
                f"Sampler returned {ids.size} IDs; expected micro_batch_size {self.micro_batch_size}"
            )
        if np.any(ids < 0) or np.any(ids >= self.train_blocks.num_blocks):
            raise ValueError(
                f"Sampler returned out-of-range training block IDs "
                f"(valid range 0..{self.train_blocks.num_blocks - 1})"
            )
        if self.probe_mask is None:
            return
        bad = ids[self.probe_mask[ids]]
        if bad.size:
            raise RuntimeError(
                f"Sampler '{self.cfg['sampler']['type']}' returned {bad.size} probe block ID(s) "
                f"for gradient training (e.g. {int(bad[0])}); probe blocks are reserved for "
                "loss measurement"
            )

    # ------------------------------------------------------------------ train
    def train(self, stop_after_steps: Optional[int] = None) -> Dict[str, Any]:
        """Train to the token budget. If stop_after_steps is set, stop early and
        save a resumable checkpoint (used to simulate an interrupted run)."""
        self.log.info("training start (resume step=%d)", self.step)
        self._t_run_start = time.perf_counter()
        self._eval_time_s = self.prior_eval_s
        if self.step == 0:
            self._reset_interval_stats()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.model.train()

        target_steps = self.total_steps
        if stop_after_steps is not None:
            target_steps = min(self.total_steps, int(stop_after_steps))
        while self.step < target_steps:
            lr = self.scheduler.lr_at(self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            t_step = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            micro_loss_sum = 0.0
            step_draw_ids = []
            for _ in range(self.grad_accum):
                ids = self.sampler.next_ids(self.micro_batch_size)
                self._check_gradient_ids(ids)
                x, y = self.train_blocks.get_batch(ids, self.device)
                with self._autocast_ctx():
                    _, loss = self.model(x, y)
                self.tracker.update(ids)
                step_draw_ids.append(np.asarray(ids, dtype=np.int64).copy())
                self.scaler.scale(loss / float(self.grad_accum)).backward()
                micro_loss_sum += float(loss.item())
            train_loss = micro_loss_sum / float(self.grad_accum)

            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip))
            if self.scaler.is_enabled():
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            step_time = time.perf_counter() - t_step
            self.step += 1
            self.tokens_seen += self.tokens_per_step
            flat_draw_ids = np.concatenate(step_draw_ids).astype(np.int64)
            self._append_jsonl(
                "sampled_ids.jsonl",
                {
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "num_draws": int(flat_draw_ids.size),
                    "ids": flat_draw_ids.tolist(),
                },
            )

            self._int_steps += 1
            self._int_loss_sum += train_loss
            self._int_time += step_time
            self._int_tokens += self.tokens_per_step

            if self.step % self.log_every_steps == 0 or self.step == self.total_steps:
                now = time.perf_counter()
                tokens_per_sec = self._int_tokens / max(self._int_time, 1e-9)
                record = {
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "lr": lr,
                    "train_loss": self._int_loss_sum / self._int_steps,
                    "grad_norm": grad_norm,
                    "grad_scale": self.scaler.get_scale() if self.scaler.is_enabled() else 1.0,
                    "step_time_s": self._int_time / self._int_steps,
                    "tokens_per_sec": tokens_per_sec,
                    "elapsed_s": self.elapsed_s(),
                    "ram_rss_mb": current_rss_mb(),
                    **self._vram_stats(),
                }
                self._append_jsonl("metrics.jsonl", record)
                self.log.info(
                    "step %d/%d tokens=%d loss=%.4f lr=%.2e gnorm=%.2f tok/s=%.0f",
                    self.step, self.total_steps, self.tokens_seen, record["train_loss"], lr,
                    grad_norm, tokens_per_sec,
                )
                self._int_steps = 0
                self._int_loss_sum = 0.0
                self._int_time = 0.0
                self._int_tokens = 0

            is_final = self.step == self.total_steps
            if is_final or self.tokens_seen >= self.next_eval_tokens:
                self._run_eval(final=is_final)
                while self.next_eval_tokens <= self.tokens_seen:
                    self.next_eval_tokens += self.eval_interval
            if not is_final and self.tokens_seen >= self.next_ckpt_tokens:
                self._save_checkpoint(f"step_{self.step:07d}.pt")
                while self.next_ckpt_tokens <= self.tokens_seen:
                    self.next_ckpt_tokens += self.ckpt_interval

        if self.step < self.total_steps:
            ckpt = self._save_checkpoint(f"step_{self.step:07d}.pt")
            self.log.info("stopped early at step %d/%d; resumable checkpoint %s", self.step, self.total_steps, ckpt)
            return {
                "status": "interrupted",
                "step": self.step,
                "total_steps": self.total_steps,
                "tokens_seen": self.tokens_seen,
                "checkpoint": str(ckpt),
            }

        train_time_s = self.elapsed_s() - self.eval_time_s
        self.log.info(
            "training done: step=%d tokens=%d wall=%.1fs train=%.1fs eval=%.1fs overall_tok/s=%.0f",
            self.step, self.tokens_seen, self.elapsed_s(), train_time_s, self.eval_time_s,
            self.tokens_seen / max(self.elapsed_s(), 1e-9),
        )
        final_ckpt = self._save_checkpoint("final.pt")
        return self._write_summary(final_ckpt, train_time_s)

    def _write_summary(self, final_ckpt: Path, train_time_s: float) -> Dict[str, Any]:
        summary = {
            "run_name": self.run_dir.name,
            "arm": self.cfg.get("name"),
            "description": self.cfg.get("description"),
            "seed": self.seed,
            "model_init_seed": self.model_init_seed,
            "status": "completed",
            "finished_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "step": self.step,
            "total_steps": self.total_steps,
            "tokens_seen": self.tokens_seen,
            "max_tokens": self.max_tokens,
            "budget_requested_tokens": self.max_tokens,
            "budget_planned_tokens": self.planned_tokens,
            "tokens_unused_from_budget": self.max_tokens - self.tokens_seen,
            "budget_utilization_fraction": self.tokens_seen / float(self.max_tokens),
            "tokens_per_step": self.tokens_per_step,
            "effective_batch_tokens": self.effective_batch_tokens,
            "micro_batch_size": self.micro_batch_size,
            "grad_accum_steps": self.grad_accum,
            "context_length": self.context_length,
            "param_count": self.param_count,
            "device": str(self.device),
            "precision": self.precision,
            "final_validation_loss": self.last_val_record["loss"] if self.last_val_record else None,
            "final_validation_perplexity": self.last_val_record["perplexity"] if self.last_val_record else None,
            "final_test_loss": self.last_test_record["loss"] if self.last_test_record else None,
            "best_validation_loss": self.best_val_loss,
            "wall_time_seconds": self.elapsed_s(),
            "train_time_seconds": train_time_s,
            "eval_time_seconds": self.eval_time_s,
            "tokens_per_sec_overall": self.tokens_seen / max(self.elapsed_s(), 1e-9),
            "peak_vram_mb": self._vram_stats()["vram_peak_mb"],
            "sampler_final_stats": self.sampler.stats(),
            "exposure_final": self.tracker.summary(),
            "sampled_ids_sha256": _sha256_file(self.run_dir / "sampled_ids.jsonl"),
            "run_metadata_sha256": _sha256_file(self.run_dir / "run_metadata.json"),
            "git": _git_info(),
            "probe_sets_sha1": self.probe_fingerprint,
            "probe_candidate_buckets_sha1": self.candidate_buckets_sha1,
            "probe_seed": self.probe_seed,
            "probe_blocks_per_bucket": {k: int(len(v)) for k, v in self.probe_sets.items()},
            "probe_blocks_selected_per_bucket": self.probe_blocks_per_bucket,
            "min_probe_blocks_per_bucket": self.min_probe_blocks,
            "final_checkpoint": str(final_ckpt.relative_to(self.run_dir)).replace("\\", "/"),
            "sampler_config": self.cfg["sampler"],
            "model_config": self.model_cfg.to_dict(),
        }
        path = self.run_dir / "summary.json"
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(summary, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
        self.log.info("summary -> %s", path)
        return summary
