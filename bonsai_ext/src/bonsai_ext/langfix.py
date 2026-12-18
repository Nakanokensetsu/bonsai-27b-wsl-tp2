"""Language-aware logit correction at the output layer (BONSAI_LANGFIX=1).

Method of LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA (Apache-2.0): logits += B @ (A @ h),
h = the final normed hidden state that feeds lm_head. A (37 x hidden) are language detectors
(here re-fitted on Bonsai's own activations, ~/model_cand/langfix/fit.py); B (vocab x 37) are
the published per-language token masks (same 248,077-token vocabulary as Bonsai). The detector
outputs are clamped to [0, CLAMP] so a detector can only damp, never boost, foreign tokens.

Off by default: a request opts in with vllm_xargs {"lang_fix": 1}; requests without the key
follow the control file BONSAI_LANGFIX_CTL (default /dev/shm/bonsai_langfix, "1" = on).
The per-request flags live in a V2 logits processor (LangFixState, added next to the custom
logits processors); the correction itself is applied in GPUModelRunner.sample, where the
sampled hidden states are available. Draft (MTP) logits are not corrected. Steps without a
corrected row cost nothing (host-side check).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

logger = logging.getLogger("bonsai_ext")
DATA = os.environ.get("BONSAI_LANGFIX_DATA", str(Path(__file__).with_name("data") / "langfix.safetensors"))
CTL = os.environ.get("BONSAI_LANGFIX_CTL", "/dev/shm/bonsai_langfix")
CLAMP = float(os.environ.get("BONSAI_LANGFIX_CLAMP", "1.2"))
KEY = "lang_fix"
STATE: "LangFixState | None" = None


def enabled() -> bool:
    return os.environ.get("BONSAI_LANGFIX") == "1"


def _flag(v):
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("1", "true", "on", "0", "false", "off"):
        return v.strip().lower() in ("1", "true", "on")
    raise ValueError("lang_fix must be 1/0")


class _Ctl:
    def __init__(self):
        self.t, self.v = 0.0, False

    def get(self) -> bool:
        now = time.monotonic()
        if now - self.t > 1.0:
            self.t = now
            try:
                self.v = open(CTL).read().strip() == "1"
            except OSError:
                self.v = False
        return self.v


class LangFixState(LogitsProcessor):
    """Holds A/B and the per-slot on/off flags. apply() is a no-op (the correction needs the
    hidden states and is done in sample())."""

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        _flag(((getattr(sampling_params, "extra_args", None) or {}).get(KEY)))

    def __init__(self, vllm_config, req_states):
        global STATE
        self.ok = False
        self.host_on = np.zeros(req_states.max_num_reqs, dtype=bool)
        self.dirty = False
        self.ctl = _Ctl()
        try:
            import torch
            from safetensors.torch import load_file

            w = load_file(DATA)
            self.A = w["A"].to(req_states.device, torch.bfloat16).contiguous()      # [R, H]
            self.B = w["B"].to(req_states.device, torch.float32).contiguous()       # [V, R] (37 MB)
            self.on_gpu = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device=req_states.device)
            self.torch = torch
            self.ok = True
            STATE = self
            logger.info("LangFix ready: A %s B %s clamp %.2f (off by default; ctl %s)",
                        tuple(self.A.shape), tuple(self.B.shape), CLAMP, CTL)
        except Exception:
            logger.exception("LangFix disabled: failed to load %s", DATA)

    def add_request(self, req_idx: int, sampling_params) -> bool:
        if not self.ok:
            return False
        try:
            f = _flag((getattr(sampling_params, "extra_args", None) or {}).get(KEY))
        except ValueError:
            f = False
        on = bool(f) if f is not None else self.ctl.get()
        if self.host_on[req_idx] != on:
            self.host_on[req_idx] = on
            self.dirty = True
        return False                 # never touches logits in the sampler stage

    def apply_staged_writes(self) -> None:
        if self.ok and self.dirty:
            self.on_gpu.copy_(self.torch.from_numpy(self.host_on), non_blocking=False)
            self.dirty = False

    def apply(self, logits, ctx):
        return logits

    def correct(self, logits, hidden, rows_slot):
        """logits [R, V'] (in place), hidden [R, H], rows_slot [R] (slot per logits row)."""
        torch = self.torch
        on = self.on_gpu[rows_slot.long()]
        d = (hidden.to(torch.bfloat16) @ self.A.T).float().clamp_(0.0, CLAMP)
        d = d * on[:, None]
        V = min(logits.shape[1], self.B.shape[0])
        logits[:, :V] += (d @ self.B[:V].T).to(logits.dtype)
        return logits


def install() -> None:
    """Add LangFixState to the custom logits processors and wrap GPUModelRunner.sample."""
    if not enabled():
        return
    from vllm.v1.worker.gpu import model_runner as mr
    from vllm.v1.worker.gpu.sample.logits_processor import loader

    if not getattr(loader._load_v2_logitsprocs, "_bonsai_lf", False):
        orig_load = loader._load_v2_logitsprocs

        def load(logits_processors):
            return orig_load(logits_processors) + [LangFixState]

        load._bonsai_lf = True
        if getattr(orig_load, "_bonsai_ja", False):
            load._bonsai_ja = True              # keep ja_guard's "already installed" mark
        loader._load_v2_logitsprocs = load
        loader._cached_load_v2_logitsprocs.cache_clear()

    cls = mr.GPUModelRunner
    if getattr(cls.sample, "__bonsai_lf__", False):
        return
    orig_sample = cls.sample

    def sample(self, hidden_states, input_batch, grammar_output):
        st = STATE
        if (st is None or not st.ok or self.batch_sharder is not None
                or not st.host_on[input_batch.idx_mapping_np[: input_batch.num_reqs]].any()):
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        ms = self.model_state
        orig_csl = ms.compute_sample_logits
        had = "compute_sample_logits" in vars(ms)

        def csl(h):
            return st.correct(orig_csl(h), h, input_batch.expanded_idx_mapping)

        ms.compute_sample_logits = csl
        try:
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        finally:
            if had:
                ms.compute_sample_logits = orig_csl
            else:
                del ms.compute_sample_logits

    sample.__bonsai_lf__ = True
    cls.sample = sample
    logger.info("bonsai_ext: LangFix installed")
