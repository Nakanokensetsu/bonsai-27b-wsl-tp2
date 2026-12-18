# SPDX-License-Identifier: Apache-2.0
"""FreeKV-style tile selection for the OSCAR decode (stage A: selection only,
all KV stays on the GPU).

The quantized range [s0, r0) of a request (between the attention sink and the
recent window, see oscar_kv) is cut into 64-token tiles aligned to absolute
positions. Each tile has a summary: the mean of its dequantized keys in the
rotated (Hadamard) space. Decode scores every complete tile with
``max_g q_g . mean`` over the query heads of a KV head, keeps the top ``K``
tiles per KV head, and attends only to those plus the two edge tiles (the
partial tile after the sink and the partial tile before the recent window).
The sink and recent window are attended exactly as before.

Summaries live per physical page (``(num_pages, Hk, page // 64, D)`` fp16), so
prefix-shared pages share them. They are built lazily by the scoring kernel:
each summary carries a tag (checksum of the first and last K record of the
tile); when the tag does not match the cache (new tile, page reused, KV loaded
by a connector, spec-decode rewrite) the summary is recomputed from the codes.
No host sync, fixed shapes: graph capturable.
"""

import os
import sys

import torch

from vllm.triton_utils import tl, triton

# Under the plugin, oscar_kv is installed as vllm.v1.attention.ops.oscar_kv: use that
# copy (one set of kernels); standalone tests import the vendored file directly.
_ok = sys.modules.get("vllm.v1.attention.ops.oscar_kv")
if _ok is None or not getattr(_ok, "__bonsai_ext__", False):
    import bonsai_ext.vendor.oscar_kv as _ok
DECODE_BLOCK_N = _ok.DECODE_BLOCK_N
_code = _ok._code
_code_hash = _ok._code_hash
_oscar_decode_stage1 = _ok._oscar_decode_stage1
_oscar_decode_stage2 = _ok._oscar_decode_stage2
_planes = _ok._planes
_rot_q_kernel = _ok._rot_q_kernel
_softmax_step = _ok._softmax_step
cache_strides = _ok.cache_strides
splits_for = _ok.splits_for

TILE = 64
assert TILE == DECODE_BLOCK_N


def enabled() -> bool:
    return os.environ.get("BONSAI_FREEKV", "0") == "1"


def max_tiles() -> int:
    """Largest per-request budget (tiles); sizes the selection buffers."""
    return int(os.environ.get("BONSAI_FREEKV_MAX_TOKENS", "8192")) // TILE


ROW_K: torch.Tensor | None = None
ROW_K_SIZE = 65536


def row_buffer(device) -> torch.Tensor:
    """Per-token budgets of the current step (int32, fixed address for the graphs),
    written by freekv_runner, read by the decode."""
    global ROW_K
    if ROW_K is None:
        ROW_K = torch.zeros(ROW_K_SIZE, dtype=torch.int32, device=device)
    return ROW_K


ROW_X: torch.Tensor | None = None


def row_extra(device) -> torch.Tensor:
    """Per-token carry state of the current step (int32 [3, ROW_K_SIZE], fixed address):
    [0] carry tiles (0 = no carry), [1] request slot (-1 = none),
    [2] flags: 1 = this row writes the slot's history, 2 = first decode step (history = 0).
    Written by freekv_runner."""
    global ROW_X
    if ROW_X is None:
        ROW_X = torch.zeros((3, ROW_K_SIZE), dtype=torch.int32, device=device)
        ROW_X[1].fill_(-1)
    return ROW_X


def hist_slots() -> int:
    return int(os.environ.get("BONSAI_FREEKV_SLOTS", "64"))


def hist_tiles() -> int:
    """Tiles of history kept per slot (default 4096 = 262K tokens)."""
    return int(os.environ.get("BONSAI_FREEKV_HIST_TILES", "4096"))


CARRY_DECAY = float(os.environ.get("BONSAI_FREEKV_CARRY_DECAY", "0.5"))


def dense_below() -> int:
    """Layers with index < this keep the full (dense) decode. Default 12 = the first
    three full-attention layers of Bonsai (3, 7, 11), whose attention is the least
    concentrated (2K-token recall 59-73% vs 74-88% elsewhere)."""
    return int(os.environ.get("BONSAI_FREEKV_DENSE_BELOW", "12"))


def layer_index(layer_name: str) -> int:
    for part in layer_name.split("."):
        if part.isdigit():
            return int(part)
    return -1


class TileSummaries:
    """One layer's tile summaries and tags."""

    def __init__(self, num_pages: int, num_kv_heads: int, page: int, d: int, device):
        assert page % TILE == 0, page
        tpp = page // TILE
        self.mean = torch.zeros(
            (num_pages, num_kv_heads, tpp, d), dtype=torch.float16, device=device
        )
        # 0x7fffffff: never equal to a fresh tag in practice -> computed on first use
        self.tag = torch.full(
            (num_pages, num_kv_heads, tpp), 0x7FFFFFFF, dtype=torch.int32, device=device
        )
        # carry history per request slot: decayed max over past steps of the softmax of
        # the tile scores (see _fk_select_kernel)
        self.hist = torch.zeros(
            (hist_slots(), num_kv_heads, hist_tiles()), dtype=torch.float32, device=device
        )


@triton.jit
def _rec_tag(base, W: tl.constexpr, SO: tl.constexpr):
    """int32 checksum of one K record (scale/min word ^ hash of the low plane)."""
    word = tl.load((base + SO).to(tl.pointer_type(tl.int32), bitcast=True))
    lo = tl.load(base + tl.arange(0, W)).to(tl.int32)
    return word ^ tl.sum(lo * ((2 * tl.arange(0, W) + 1) * -1640531535), 0)


@triton.jit
def _fk_update_kernel(
    KV,
    BT,
    SEQ,
    ROWK,
    MEAN,
    TAG,
    s_kvb,
    s_kvh,
    s_bt,
    s_mp,
    s_mh,
    s_mt,
    s_tp,
    s_th,
    PAGE: tl.constexpr,
    RECENT: tl.constexpr,
    KBITS: tl.constexpr,
    S_POS: tl.constexpr,
    D: tl.constexpr,
    NCH: tl.constexpr,
):
    """Grid (B, Hk, NCH). Refreshes stale summaries of tiles [1, r0 // 64) of the
    rows that select (ROWK > 0); program c takes tiles 1 + c, 1 + c + NCH, ...
    Separate from the selection kernel: rows can share pages (prefix sharing, the
    spec-decode rows of one request), so a reader could otherwise see a summary
    another program is still writing; the kernel boundary orders the two."""
    W: tl.constexpr = D // 4
    SO: tl.constexpr = W + W // 2 if KBITS == 3 else (2 * W if KBITS == 4 else W)
    b = tl.program_id(0)
    hk = tl.program_id(1)
    c = tl.program_id(2)
    on = tl.load(ROWK + b) > 0
    L = tl.load(SEQ + b)
    nfull = tl.maximum(L - RECENT, 0) // 64
    tend = tl.where(on, nfull, 0)
    offs_j = tl.arange(0, W)
    offs_n = tl.arange(0, 64)
    kv_head = KV + hk * s_kvh
    for t in range(1 + c, tend, NCH):
        pos0 = t * 64
        blk = tl.load(BT + b * s_bt + pos0 // PAGE).to(tl.int64)
        tp = (pos0 % PAGE) // 64
        base0 = kv_head + blk * s_kvb + (tp * 64) * S_POS
        tag = _rec_tag(base0, W, SO) * 31 + _rec_tag(base0 + 63 * S_POS, W, SO)
        tptr = TAG + blk * s_tp + hk * s_th + tp
        # Rows sharing this page may be rewriting the tag right now, so threads of
        # this program can read different values: agree through a reduction, or
        # the reductions below run with only some threads and return garbage.
        cur = tl.load(tptr + tl.zeros([W], tl.int32))
        stale = tl.max((cur != tag).to(tl.int32), 0)
        if stale > 0:
            mp = MEAN + blk * s_mp + hk * s_mh + tp * s_mt + offs_j
            base = base0 + offs_n * S_POS
            nm = offs_n < 64
            lo, hi, sc, mn = _planes(base, offs_j, nm, KBITS, W)
            m0 = tl.sum(_code(lo, hi, offs_j, 0, KBITS).to(tl.float32) * sc[:, None] + mn[:, None], 0) / 64.0
            m1 = tl.sum(_code(lo, hi, offs_j, 1, KBITS).to(tl.float32) * sc[:, None] + mn[:, None], 0) / 64.0
            m2 = tl.sum(_code(lo, hi, offs_j, 2, KBITS).to(tl.float32) * sc[:, None] + mn[:, None], 0) / 64.0
            m3 = tl.sum(_code(lo, hi, offs_j, 3, KBITS).to(tl.float32) * sc[:, None] + mn[:, None], 0) / 64.0
            tl.store(mp, m0.to(tl.float16))
            tl.store(mp + W, m1.to(tl.float16))
            tl.store(mp + 2 * W, m2.to(tl.float16))
            tl.store(mp + 3 * W, m3.to(tl.float16))
            tl.store(tptr, tag)


@triton.jit
def _fk_select_kernel(
    QR,
    BT,
    SEQ,
    ROWK,
    MEAN,
    SCORE,
    SEL,
    ROWX,
    HIST,
    s_bt,
    s_mp,
    s_mh,
    s_mt,
    s_sb,
    s_sh,
    s_selb,
    s_selh,
    s_x,
    s_hs,
    s_hh,
    NSLOT,
    HQ: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    PAGE: tl.constexpr,
    RECENT: tl.constexpr,
    D: tl.constexpr,
    MAXTP: tl.constexpr,
    KMAX: tl.constexpr,
    TB: tl.constexpr,
    HT: tl.constexpr,
    DECAY: tl.constexpr,
):
    """Carry (ROWX[0] = kc > 0 tiles): kc of the k tiles are not taken from the current
    scores but from the slot's history h (decayed max of past softmax(scores)), among
    the tiles the current top-(k - kc) left out; then h = max(DECAY * h, softmax(now)).
    Keeps the tiles the request attended a few tokens ago (e.g. the record whose name
    was just written, when the first digit's query no longer points at it).

    Grid (B, Hk). For a selecting row (ROWK = token budget > 0): score tiles
    [1, r0 // 64) by max_g q_g . mean, write the top-k (k = ROWK // 64, at most KMAX)
    tile indices to SEL[0:k] in ascending order, -1 after. All candidates fit:
    written directly. Other rows: nothing (SEL is not read for them)."""
    W: tl.constexpr = D // 4
    b = tl.program_id(0)
    hk = tl.program_id(1)
    k = tl.minimum(tl.load(ROWK + b) // 64, KMAX)
    if k > 0:
        L = tl.load(SEQ + b)
        nfull = tl.maximum(L - RECENT, 0) // 64
        ncand = tl.maximum(nfull - 1, 0)
        offs_k = tl.arange(0, KMAX)
        selp = SEL + b * s_selb + hk * s_selh + offs_k
        kc = tl.minimum(tl.load(ROWX + b), k)
        hslot = tl.load(ROWX + s_x + b)
        hflag = tl.load(ROWX + 2 * s_x + b)
        carry = (kc > 0) & (hslot >= 0) & (hslot < NSLOT)
        kc = tl.where(carry, kc, 0)
        offs_h = tl.arange(0, MAXTP)
        hp = HIST + hslot.to(tl.int64) * s_hs + hk * s_hh + offs_h
        if ncand <= k:
            tl.store(selp, tl.where(offs_k < ncand, offs_k + 1, -1))
            if carry & ((hflag & 3) == 3):
                tl.store(hp, tl.zeros([MAXTP], tl.float32), mask=offs_h < HT)
        else:
            offs_g = tl.arange(0, GP)
            offs_j = tl.arange(0, W)
            offs_t = tl.arange(0, TB)
            gmask = offs_g < G
            qp = QR + (b * HQ + hk * G + offs_g)[:, None] * D + offs_j[None, :]
            q0 = tl.load(qp, mask=gmask[:, None], other=0.0)
            q1 = tl.load(qp + W, mask=gmask[:, None], other=0.0)
            q2 = tl.load(qp + 2 * W, mask=gmask[:, None], other=0.0)
            q3 = tl.load(qp + 3 * W, mask=gmask[:, None], other=0.0)
            srow = SCORE + b * s_sb + hk * s_sh
            for t0 in range(0, nfull, TB):
                t = t0 + offs_t
                tm = (t >= 1) & (t < nfull)
                blk = tl.load(BT + b * s_bt + (t * 64) // PAGE, mask=tm, other=0).to(tl.int64)
                tp = ((t * 64) % PAGE) // 64
                mp = MEAN + blk * s_mp + hk * s_mh + tp * s_mt
                m0 = tl.load(mp[:, None] + offs_j[None, :], mask=tm[:, None], other=0.0)
                m1 = tl.load(mp[:, None] + W + offs_j[None, :], mask=tm[:, None], other=0.0)
                m2 = tl.load(mp[:, None] + 2 * W + offs_j[None, :], mask=tm[:, None], other=0.0)
                m3 = tl.load(mp[:, None] + 3 * W + offs_j[None, :], mask=tm[:, None], other=0.0)
                s = tl.dot(q0, tl.trans(m0))
                s = tl.dot(q1, tl.trans(m1), s)
                s = tl.dot(q2, tl.trans(m2), s)
                s = tl.dot(q3, tl.trans(m3), s)
                sm = tl.max(tl.where(gmask[:, None], s, float("-inf")), 0)
                tl.store(srow + t, sm, mask=t < MAXTP)
            tl.debug_barrier()
            offs_a = tl.arange(0, MAXTP)
            am = (offs_a >= 1) & (offs_a < nfull)
            v = tl.load(srow + offs_a, mask=am, other=0.0)
            bits = v.to(tl.int32, bitcast=True)
            key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)  # monotone in v
            u = tl.where(am, key.to(tl.int64) + 2147483649, 0)  # > 0 for candidates
            kf = k - kc
            prefix = tl.zeros([], tl.int64)
            for bit in tl.static_range(32, -1, -1):
                cand = prefix | (1 << bit)
                cnt = tl.sum((u >= cand).to(tl.int32), 0)
                prefix = tl.where(cnt >= kf, cand, prefix)
            gt = u > prefix
            eq = u == prefix
            need = kf - tl.sum(gt.to(tl.int32), 0)
            take = gt | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= need))
            if kc > 0:
                hm = am & (offs_h < HT)
                h = tl.load(hp, mask=hm, other=0.0)
                h = tl.where((hflag & 2) != 0, 0.0, h)
                # history keys of the candidates the fresh top-kf left out (h >= 0)
                u2 = tl.where(am & (take == 0), h.to(tl.int32, bitcast=True).to(tl.int64) + 1, 0)
                p2 = tl.zeros([], tl.int64)
                for bit in tl.static_range(32, -1, -1):
                    cand = p2 | (1 << bit)
                    cnt = tl.sum((u2 >= cand).to(tl.int32), 0)
                    p2 = tl.where(cnt >= kc, cand, p2)
                gt2 = u2 > p2
                eq2 = u2 == p2
                need2 = kc - tl.sum(gt2.to(tl.int32), 0)
                take = take | gt2 | (eq2 & (tl.cumsum(eq2.to(tl.int32), 0) <= need2))
                if (hflag & 1) != 0:
                    vm = tl.where(am, v, float("-inf"))
                    e = tl.where(am, tl.exp(vm - tl.max(vm, 0)), 0.0)
                    pr = e / tl.sum(e, 0)
                    tl.store(hp, tl.maximum(DECAY * h, pr), mask=hm)
            slot = tl.cumsum(take.to(tl.int32), 0) - 1
            tl.store(SEL + b * s_selb + hk * s_selh + slot, offs_a, mask=take)
            tl.store(selp, tl.full([KMAX], -1, tl.int32), mask=offs_k >= k)


@triton.jit
def _fk_sparse_stage1(
    QR,
    KV,
    BT,
    SEQ,
    ROWK,
    SEL,
    MID,
    s_kvb,
    s_kvh,
    s_bt,
    s_selb,
    s_selh,
    s_mb,
    s_mh,
    s_ms,
    sm_scale,
    HQ: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    PAGE: tl.constexpr,
    NSS: tl.constexpr,
    K: tl.constexpr,
    RECENT: tl.constexpr,
    SINK: tl.constexpr,
    KBITS: tl.constexpr,
    VBITS: tl.constexpr,
    KREC: tl.constexpr,
    S_POS: tl.constexpr,
    D: tl.constexpr,
):
    """Grid (B, Hk, NSS); only rows with ROWK > 0 (the others are left to the stock
    kernel). Items 0..n-1 = selected tiles (n = min(k, candidates)), n = the
    sink-side edge [s0, min(64, r0)), n+1 = the window-side edge
    [max(nfull, 1) * 64, r0). Program sp takes items sp, sp + NSS, ..."""
    W: tl.constexpr = D // 4
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    L = tl.load(SEQ + b)
    offs_g = tl.arange(0, GP)
    offs_j = tl.arange(0, W)
    gmask = offs_g < G
    qp = QR + (b * HQ + hk * G + offs_g)[:, None] * D + offs_j[None, :]
    q0 = tl.load(qp, mask=gmask[:, None], other=0.0)
    q1 = tl.load(qp + W, mask=gmask[:, None], other=0.0)
    q2 = tl.load(qp + 2 * W, mask=gmask[:, None], other=0.0)
    q3 = tl.load(qp + 3 * W, mask=gmask[:, None], other=0.0)
    qsum = tl.sum(
        q0.to(tl.float32) + q1.to(tl.float32) + q2.to(tl.float32) + q3.to(tl.float32), 1
    )
    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    a0 = tl.zeros([GP, W], tl.float32)
    a1 = tl.zeros([GP, W], tl.float32)
    a2 = tl.zeros([GP, W], tl.float32)
    a3 = tl.zeros([GP, W], tl.float32)
    am = tl.zeros([GP], tl.float32)
    kv_head = KV + hk * s_kvh
    r0 = tl.maximum(L - RECENT, 0)
    s0 = tl.minimum(SINK, r0)
    nfull = r0 // 64
    kr = tl.minimum(tl.load(ROWK + b) // 64, K)
    on = kr > 0
    # SEL holds n = min(k, candidates) tiles first (see _fk_select_kernel)
    n = tl.minimum(kr, tl.maximum(nfull - 1, 0))
    for j in range(sp, tl.where(on, n + 2, 0), NSS):
        is_sel = j < n
        is_e0 = j == n
        t = tl.load(SEL + b * s_selb + hk * s_selh + j, mask=is_sel, other=-1)
        start = tl.where(is_sel, t * 64, tl.where(is_e0, 0, tl.maximum(nfull, 1) * 64))
        lo_b = tl.where(is_e0, s0, start)
        hi_b = tl.where(
            is_sel,
            tl.where(t >= 0, start + 64, start),
            tl.where(is_e0, tl.minimum(64, r0), r0),
        )
        offs_n = start + tl.arange(0, 64)
        nmask = (offs_n >= lo_b) & (offs_n < hi_b)
        blk = tl.load(BT + b * s_bt + tl.maximum(offs_n, 0) // PAGE, mask=nmask, other=0).to(
            tl.int64
        )
        base = kv_head + blk * s_kvb + (tl.maximum(offs_n, 0) % PAGE) * S_POS
        lo, hi, sc, mn = _planes(base, offs_j, nmask, KBITS, W)
        dq = tl.dot(q0, tl.trans(_code(lo, hi, offs_j, 0, KBITS)))
        dq = tl.dot(q1, tl.trans(_code(lo, hi, offs_j, 1, KBITS)), dq)
        dq = tl.dot(q2, tl.trans(_code(lo, hi, offs_j, 2, KBITS)), dq)
        dq = tl.dot(q3, tl.trans(_code(lo, hi, offs_j, 3, KBITS)), dq)
        s = (dq * sc[None, :] + qsum[:, None] * mn[None, :]) * sm_scale
        p, alpha, m_i, l_i = _softmax_step(s, nmask, m_i, l_i)
        lo, hi, sc, mn = _planes(base + KREC, offs_j, nmask, VBITS, W)
        ps = (p * sc[None, :]).to(tl.float16)
        a0 = tl.dot(ps, _code(lo, hi, offs_j, 0, VBITS), a0 * alpha[:, None])
        a1 = tl.dot(ps, _code(lo, hi, offs_j, 1, VBITS), a1 * alpha[:, None])
        a2 = tl.dot(ps, _code(lo, hi, offs_j, 2, VBITS), a2 * alpha[:, None])
        a3 = tl.dot(ps, _code(lo, hi, offs_j, 3, VBITS), a3 * alpha[:, None])
        am = am * alpha + tl.sum(p * mn[None, :], 1)
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    lse = tl.where(l_i > 0, m_i + tl.log(l_safe), float("-inf"))
    am = am[:, None]
    l_safe = l_safe[:, None]
    op = (
        MID + b * s_mb + (hk * G + offs_g)[:, None] * s_mh + sp * s_ms + offs_j[None, :]
    )
    om = gmask[:, None] & (l_i > 0)[:, None] & on
    tl.store(op, (a0 + am) / l_safe, mask=om)
    tl.store(op + W, (a1 + am) / l_safe, mask=om)
    tl.store(op + 2 * W, (a2 + am) / l_safe, mask=om)
    tl.store(op + 3 * W, (a3 + am) / l_safe, mask=om)
    tl.store(MID + b * s_mb + (hk * G + offs_g) * s_mh + sp * s_ms + D, lse, mask=gmask & on)




def freekv_decode(
    query,
    kv_cache,
    block_table,
    seq_lens,
    win,
    stage,
    scale,
    mid,
    qr,
    out,
    summ: TileSummaries,
    row_k: torch.Tensor,
    kmax_tiles: int,
    score_buf: torch.Tensor | None = None,
    sel_buf: torch.Tensor | None = None,
    return_sel: bool = False,
    row_x: torch.Tensor | None = None,
):
    """oscar_kv.oscar_decode with per-row tile selection. row_k (int32, >= B rows):
    token budget per row, 0 = the stock decode for that row (bit-identical).
    mid/qr/out as for oscar_decode."""
    B, Hq = query.shape[0], query.shape[1]
    Hk = stage[0].shape[1]
    f = win.fmt
    D = f.head_dim
    s_blk, s_head, s_pos = cache_strides(kv_cache, f.slot)
    maxt = block_table.shape[1] * win.page // TILE
    maxtp = triton.next_power_of_2(maxt)
    kmax = triton.next_power_of_2(max(kmax_tiles, 16))
    G = Hq // Hk
    GP = max(16, triton.next_power_of_2(G))
    if score_buf is None or score_buf.shape[0] < B or score_buf.shape[2] < maxtp:
        score_buf = torch.empty((B, Hk, maxtp), dtype=torch.float32, device=query.device)
    if sel_buf is None or sel_buf.shape[0] < B or sel_buf.shape[2] != kmax:
        sel_buf = torch.empty((B, Hk, kmax), dtype=torch.int32, device=query.device)
    score = score_buf[:B]
    sel = sel_buf[:B]
    rk = row_k[:B]
    if row_x is None:
        row_x = row_extra(query.device)
    hist = summ.hist

    def sparse(qr_, nss):
        _fk_update_kernel[(B, Hk, 16)](
            kv_cache, block_table, seq_lens, rk, summ.mean, summ.tag,
            s_blk, s_head, block_table.stride(0),
            summ.mean.stride(0), summ.mean.stride(1), summ.mean.stride(2),
            summ.tag.stride(0), summ.tag.stride(1),
            PAGE=win.page, RECENT=f.recent, KBITS=f.kbits, S_POS=s_pos, D=D, NCH=16,
            num_warps=4, num_stages=1,
        )
        _fk_select_kernel[(B, Hk)](
            qr_, block_table, seq_lens, rk, summ.mean, score, sel, row_x, hist,
            block_table.stride(0),
            summ.mean.stride(0), summ.mean.stride(1), summ.mean.stride(2),
            score.stride(0), score.stride(1), sel.stride(0), sel.stride(1),
            row_x.stride(0), hist.stride(0), hist.stride(1), hist.shape[0],
            HQ=Hq, G=G, GP=GP, PAGE=win.page, RECENT=f.recent, D=D,
            MAXTP=maxtp, KMAX=kmax, TB=64, HT=hist.shape[2], DECAY=CARRY_DECAY,
            num_warps=8,
        )
        _fk_sparse_stage1[(B, Hk, nss)](
            qr_, kv_cache, block_table, seq_lens, rk, sel, mid,
            s_blk, s_head, block_table.stride(0), sel.stride(0), sel.stride(1),
            mid.stride(0), mid.stride(1), mid.stride(2), scale,
            HQ=Hq, G=G, GP=GP, PAGE=win.page, NSS=nss, K=kmax,
            RECENT=f.recent, SINK=f.sink, KBITS=f.kbits, VBITS=f.vbits,
            KREC=f.krec, S_POS=s_pos, D=D,
            num_warps=4, num_stages=1,
        )
        return rk

    o = _ok.oscar_decode(
        query, kv_cache, block_table, seq_lens, win, stage, scale, mid, qr, out,
        sparse=sparse,
    )
    if return_sel:
        return o, sel
    return o
