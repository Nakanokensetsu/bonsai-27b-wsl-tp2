# SPDX-License-Identifier: Apache-2.0
"""Per-request switch for the freekv decode (BONSAI_FREEKV=1).

A request opts in with ``"vllm_xargs": {"freekv_tokens": N}``, optionally
``"freekv_carry": C`` (C more tokens kept from the tiles the request attended in the
last few steps; per-slot history, reset on the request's first decode step) (token budget per KV
head; 0 = stock decode). Requests without it use the default read from the
control file ``BONSAI_FREEKV_CTL`` (default /dev/shm/bonsai_freekv: one integer,
re-read at most once a second; missing = 0). So the selection can be tried on a
running server, per request or for everything, without a restart.

Each step, after the runner prepares its inputs, the per-token budgets are copied
into freekv.ROW_K (fixed address, read by the decode kernels inside the CUDA
graphs). Decode rows are the first tokens of the batch, in batch order.
"""

import os
import time

import numpy as np

from bonsai_ext.vendor import freekv

KEY = "freekv_tokens"
CARRY = "freekv_carry"   # extra tokens chosen from the request's recent attention (see freekv)
CTL = os.environ.get("BONSAI_FREEKV_CTL", "/dev/shm/bonsai_freekv")


class _Ctl:
    def __init__(self):
        self.t = 0.0
        self.value = 0

    def get(self) -> int:
        now = time.monotonic()
        if now - self.t >= 1.0:
            self.t = now
            try:
                with open(CTL) as f:
                    self.value = max(0, int(f.read().strip() or 0))
            except (OSError, ValueError):
                self.value = 0
        return self.value


def install() -> None:
    if not freekv.enabled():
        return
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.gpu import model_runner as mr

    cls = mr.GPUModelRunner
    if getattr(cls.prepare_inputs, "__bonsai_ext__", False):
        return
    orig_add = cls.add_requests
    orig_prep = cls.prepare_inputs
    ctl = _Ctl()

    def add_requests(self, scheduler_output):
        req = getattr(self, "_fk_req", None)
        if req is None:
            req = self._fk_req = {}
        car = getattr(self, "_fk_carry", None)
        if car is None:
            car = self._fk_carry = {}
            self._fk_seen = set()
        for nr in scheduler_output.scheduled_new_reqs:
            sp = nr.sampling_params
            ex = (sp.extra_args or {}) if sp is not None else {}
            v = ex.get(KEY)
            if v is None:
                req.pop(nr.req_id, None)
            else:
                req[nr.req_id] = max(0, int(v))
            c = ex.get(CARRY)
            if c is None:
                car.pop(nr.req_id, None)
            else:
                car[nr.req_id] = max(0, int(c)) // freekv.TILE
            self._fk_seen.discard(nr.req_id)
        for rid in scheduler_output.finished_req_ids:
            req.pop(rid, None)
            car.pop(rid, None)
            self._fk_seen.discard(rid)
        return orig_add(self, scheduler_output)

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        ib = orig_prep(self, scheduler_output, batch_req_state, batch_desc, num_active_loras)
        buf = freekv.row_buffer(self.device)
        req = getattr(self, "_fk_req", {})
        default = ctl.get()
        budgets = np.fromiter(
            (req.get(r, default) for r in ib.req_ids), dtype=np.int32, count=ib.num_reqs
        )
        any_on = bool(budgets.any())
        car = getattr(self, "_fk_carry", {})
        if any_on or getattr(self, "_fk_dirty", False):
            n = ib.num_tokens_after_padding
            rows = np.zeros(n, dtype=np.int32)
            qsl = ib.query_start_loc_np[: ib.num_reqs + 1]
            cnt = np.diff(qsl)
            ctiles = np.fromiter(
                (car.get(r, 0) if b else 0 for r, b in zip(ib.req_ids, budgets)),
                dtype=np.int32, count=ib.num_reqs,
            )
            # the carried tiles come on top of the fresh budget
            rows[: qsl[-1]] = np.repeat(budgets + ctiles * freekv.TILE, cnt)
            async_tensor_h2d(rows, out=buf[:n])
            if getattr(self, "_fk_dirty_n", 0) > n:
                buf[n : self._fk_dirty_n].zero_()
            if ctiles.any() or getattr(self, "_fk_xdirty", False):
                xb = freekv.row_extra(self.device)
                x = np.zeros((3, n), dtype=np.int32)
                x[1] = -1
                x[0, : qsl[-1]] = np.repeat(ctiles, cnt)
                slots = ib.idx_mapping_np[: ib.num_reqs].astype(np.int32)
                x[1, : qsl[-1]] = np.repeat(np.where(ctiles > 0, slots, -1), cnt)
                seen = self._fk_seen
                new = np.fromiter((r not in seen for r in ib.req_ids), dtype=bool, count=ib.num_reqs)
                last = np.zeros(qsl[-1], dtype=bool)
                last[qsl[1:] - 1] = True                       # last row of each request writes
                x[2, : qsl[-1]] = last.astype(np.int32) + 2 * np.repeat(new, cnt)
                async_tensor_h2d(x, out=xb[:, :n])
                if getattr(self, "_fk_xdirty_n", 0) > n:
                    xb[0, n : self._fk_xdirty_n].zero_()
                    xb[1, n : self._fk_xdirty_n].fill_(-1)
                pre = ib.is_prefilling_np[: ib.num_reqs]
                for r, c, pf in zip(ib.req_ids, ctiles, pre):
                    if c and not pf:          # history starts at the first decode step
                        seen.add(r)
                self._fk_xdirty = bool(ctiles.any())
                self._fk_xdirty_n = n if self._fk_xdirty else 0
            self._fk_dirty = any_on
            self._fk_dirty_n = n if any_on else 0
        return ib

    add_requests.__bonsai_ext__ = True
    prepare_inputs.__bonsai_ext__ = True
    cls.add_requests = add_requests
    cls.prepare_inputs = prepare_inputs
