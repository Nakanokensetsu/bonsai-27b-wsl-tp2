"""Japanese script / sub-word mixing guard for the V2 model runner (BONSAI_JA_GUARD=1).

Adapted from skill-bridge/qwen4-ja-clean guard/vllm_ja_guard.py
(Copyright 2026 SkillBridge Inc., Apache License 2.0). Qwen4-35B-A3B and Bonsai share the
same 248,077-token vocabulary (checked id by id), so the token-class table
data/ja_guard_meta.json is used as published.

Changes from the original:
  - Off by default. A request opts in with vllm_xargs {"ja_guard": true}; requests without
    the key follow the control file BONSAI_JA_GUARD_CTL (default /dev/shm/bonsai_jaguard,
    "1" = on, re-read at most once a second). {"ja_guard": false} always disables.
  - Steps with no guarded row return without a device sync (host-side slot flags).
  - A failure while building the tables disables the guard instead of killing the engine.
  - Optional per-request "ja_guard_parts": subset of "zh,ko,other,sub" (default all).

What it does for a guarded request whose prompt is Japanese: after </think>, subtract
lam (default 9) from the logits of simplified-Chinese / Hangul / other-script tokens, and
min(7, lam) from lower-case Latin sub-word tokens that directly follow kana/kanji
("インtranet"). Tokens that appear in the prompt, and foreign tokens made only of
characters in the prompt, are exempt. Languages the prompt asks for are exempt.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("bonsai_ext")

META = os.environ.get("BONSAI_JA_GUARD_META", str(Path(__file__).with_name("data") / "ja_guard_meta.json"))
CTL = os.environ.get("BONSAI_JA_GUARD_CTL", "/dev/shm/bonsai_jaguard")
KANA_RE = re.compile(r"[぀-ゟ゠-ヿ]")
ASK_JA_RE = re.compile(r"日本語|和訳|Write in Japanese|in Japanese|Japanese", re.I)
SOLE_LATIN_OUT_RE = re.compile(
    r"(英語|フランス語|スペイン語|ドイツ語)(に|へ)(翻訳|訳し|書き換え)"
    r"|英訳して|和文英訳|Translate (into|to) (English|French|Spanish|German)",
    re.I,
)
WANT_ZH_RE = re.compile(r"中国語|中文|簡体字|繁体字|漢詩|漢文|ピンイン|pinyin|Chinese", re.I)
WANT_KO_RE = re.compile(r"韓国語|朝鮮語|ハングル|Korean", re.I)
WANT_OTHER_RE = re.compile(
    r"ロシア|キリル|IPA|国際音声記号|音声記号|母音|アラビア|タイ語|ヒンディー|ヘブライ|ギリシャ|Cyrillic|Russian|phonetic",
    re.I,
)
PARTS = ("zh", "ko", "other", "sub")
MAX_EXEMPT_SLOTS = 1024


class _Ctl:
    def __init__(self, path):
        self.path, self.t, self.v = path, 0.0, False

    def get(self) -> bool:
        now = time.monotonic()
        if now - self.t > 1.0:
            self.t = now
            try:
                self.v = open(self.path).read().strip() == "1"
            except OSError:
                self.v = False
        return self.v


def _flag(v):
    """vllm_xargs coerces JSON true/false to 1/0 (its values are str | int | float), so accept
    bool, 0/1 and "true"/"false"/"on"/"off". None = key absent."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("1", "true", "on", "0", "false", "off"):
        return v.strip().lower() in ("1", "true", "on")
    raise ValueError("ja_guard must be true/false (or 1/0)")


def _parts(extra):
    v = extra.get("ja_guard_parts")
    if v is None:
        return set(PARTS)
    names = v if isinstance(v, list) else str(v).split(",")
    return {str(n).strip() for n in names if str(n).strip()}


class JaScriptGuard(LogitsProcessor):
    @classmethod
    def validate_params(cls, sampling_params) -> None:
        extra = getattr(sampling_params, "extra_args", None) or {}
        _flag(extra.get("ja_guard"))
        if "ja_guard_lam" in extra and not isinstance(extra["ja_guard_lam"], (int, float)):
            raise ValueError("ja_guard_lam must be numeric")
        if "ja_guard_parts" in extra and not _parts(extra) <= set(PARTS):
            raise ValueError(f"ja_guard_parts must be a subset of {','.join(PARTS)}")

    def __init__(self, vllm_config, req_states: LogitsProcRequestState):
        self.ok = False
        self.max_reqs = req_states.max_num_reqs
        self.host_active = np.zeros(self.max_reqs, dtype=bool)
        self.pending_slots: dict[int, tuple[float, set]] = {}
        self.reset_slots: set[int] = set()
        self.ctl = _Ctl(CTL)
        try:
            self._build(req_states)
            self.ok = True
            logger.info("JaScriptGuard ready (off by default; ctl %s)", CTL)
        except Exception:
            logger.exception("JaScriptGuard disabled: failed to build tables")

    def _build(self, req_states):
        import torch

        self.torch = torch
        self.req_states = req_states
        self.device = req_states.device
        self.V = req_states.vocab_size
        meta = json.loads(Path(META).read_text(encoding="utf-8"))
        self.think_end_id = int(meta["think_end_id"])
        self.tok_strings: list[str] = meta["tok_strings"]
        cls_ids = [[i for i in meta[k] if i < self.V] for k in ("zh_bad_ids", "ko_bad_ids", "other_bad_ids", "nospace_latin_ids")]
        class_mat = torch.zeros((4, self.V), dtype=torch.float32, device=self.device)
        for c, ids in enumerate(cls_ids):
            if ids:
                class_mat[c, torch.tensor(ids, dtype=torch.long, device=self.device)] = 1.0
        self.class_mat = class_mat
        ends_ja = torch.zeros(self.V, dtype=torch.float32, device=self.device)
        ej = [i for i in meta["ends_ja_ids"] if i < self.V]
        if ej:
            ends_ja[torch.tensor(ej, dtype=torch.long, device=self.device)] = 1.0
        self.ends_ja = ends_ja
        self.foreign_tok_chars = [(t, self.tok_strings[t]) for t in cls_ids[0] + cls_ids[1] + cls_ids[2] if self.tok_strings[t]]
        self.slot_active = torch.zeros(self.max_reqs, dtype=torch.bool, device=self.device)
        self.slot_past_think = torch.zeros(self.max_reqs, dtype=torch.bool, device=self.device)
        self.slot_lams = torch.zeros((self.max_reqs, 4), dtype=torch.float32, device=self.device)
        self.slot_exempt = torch.zeros((self.max_reqs, MAX_EXEMPT_SLOTS), dtype=torch.long, device=self.device)
        self.slot_has_exempt = torch.zeros(self.max_reqs, dtype=torch.bool, device=self.device)
        self.slot_prompt_len: dict[int, int] = {}
        self.watching_think: set[int] = set()

    def _off(self, req_idx):
        self.host_active[req_idx] = False
        self.reset_slots.add(req_idx)            # device flags of the slot's previous occupant
        self.pending_slots.pop(req_idx, None)
        self.watching_think.discard(req_idx)

    def add_request(self, req_idx: int, sampling_params) -> bool:
        if not self.ok:
            return False
        extra = getattr(sampling_params, "extra_args", None) or {}
        try:
            flag = _flag(extra.get("ja_guard"))
        except ValueError:
            flag = False
        self._off(req_idx)
        if flag is False or (flag is None and not self.ctl.get()):
            return False
        self.pending_slots[req_idx] = (float(extra.get("ja_guard_lam", 9.0)), _parts(extra))
        return True

    def apply_staged_writes(self) -> None:
        if not self.ok:
            return
        torch = self.torch
        if self.reset_slots:
            r = torch.tensor(sorted(self.reset_slots), dtype=torch.long, device=self.device)
            self.slot_active[r] = False
            self.slot_past_think[r] = False
            self.slot_has_exempt[r] = False
            self.reset_slots.clear()
        if not self.pending_slots:
            return
        pending = list(self.pending_slots.items())
        self.pending_slots.clear()
        for req_idx, (lam_hard, parts) in pending:
            plen = int(self.req_states.prompt_len.np[req_idx])
            self.slot_prompt_len[req_idx] = plen
            if plen <= 0:
                continue
            p_ids = self.req_states.all_token_ids.gpu[req_idx, :plen].tolist()
            body = "".join(self.tok_strings[i] for i in p_ids if 0 <= i < self.V)
            if not (KANA_RE.search(body) or ASK_JA_RE.search(body)):
                continue
            lam_zh = 0.0 if ("zh" not in parts or WANT_ZH_RE.search(body)) else lam_hard
            lam_ko = 0.0 if ("ko" not in parts or WANT_KO_RE.search(body)) else lam_hard
            lam_other = 0.0 if ("other" not in parts or WANT_OTHER_RE.search(body)) else lam_hard
            lam_sub = 0.0 if ("sub" not in parts or SOLE_LATIN_OUT_RE.search(body)) else min(7.0, lam_hard)
            if lam_zh == lam_ko == lam_other == lam_sub == 0.0:
                continue
            self.slot_lams[req_idx] = torch.tensor([lam_zh, lam_ko, lam_other, lam_sub], dtype=torch.float32, device=self.device)
            past_think = self.think_end_id in p_ids[max(0, plen - 5):]
            self.slot_past_think[req_idx] = past_think
            if not past_think:
                self.watching_think.add(req_idx)
            exempt = {i for i in p_ids if 0 <= i < self.V}
            p_chars = set(body)
            for tid, s in self.foreign_tok_chars:
                if all(ch in p_chars for ch in s):
                    exempt.add(tid)
            ex = sorted(exempt)[:MAX_EXEMPT_SLOTS]
            ex.extend([ex[0]] * (MAX_EXEMPT_SLOTS - len(ex)))
            self.slot_exempt[req_idx] = torch.tensor(ex, dtype=torch.long, device=self.device)
            self.slot_has_exempt[req_idx] = True
            self.slot_active[req_idx] = True
            self.host_active[req_idx] = True

    def apply(self, logits, ctx: LogitsContext):
        if not self.ok or not self.host_active[ctx.idx_mapping_np].any():
            return logits                                   # no guarded row: no device work, no sync
        torch = self.torch
        if self.watching_think:
            for req_idx in list(self.watching_think):
                if not self.host_active[req_idx]:
                    self.watching_think.discard(req_idx)
                    continue
                tlen = int(self.req_states.total_len.gpu[req_idx].item())
                plen = self.slot_prompt_len.get(req_idx, 0)
                if tlen > plen and bool((self.req_states.all_token_ids.gpu[req_idx, plen:tlen] == self.think_end_id).any().item()):
                    self.slot_past_think[req_idx] = True
                    self.watching_think.discard(req_idx)
        slots = ctx.expanded_idx_mapping.long()
        row_ready = self.slot_active[slots] & (self.slot_past_think[slots] | (ctx.input_ids == self.think_end_id))
        act_rows = torch.nonzero(row_ready, as_tuple=False).squeeze(-1)
        if act_rows.numel() == 0:
            return logits
        act_slots = slots[act_rows]
        prev = ctx.input_ids[act_rows].clamp(0, self.V - 1)
        lams = self.slot_lams[act_slots].clone()
        lams[:, 3] = lams[:, 3] * self.ends_ja[prev]
        has_ex = self.slot_has_exempt[act_slots]
        ex_idx = self.slot_exempt[act_slots]
        saved = logits[act_rows.unsqueeze(1), ex_idx]
        logits[act_rows] = logits[act_rows] - (lams @ self.class_mat)
        logits[act_rows.unsqueeze(1), ex_idx] = torch.where(has_ex.unsqueeze(1), saved, logits[act_rows.unsqueeze(1), ex_idx])
        return logits
