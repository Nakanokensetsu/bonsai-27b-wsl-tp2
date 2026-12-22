"""DFlash 系の先読みを、SSD に置いた入力の表(SSDEmbedding)と一緒に使えるようにする(BONSAI_DFLASH_SSD=1)。

先読み側の計算は語の表引きごと CUDA グラフに録画される。SSDEmbedding は録画中には SSD を読めず、
GPU に無い語を0にするので、そのままでは印の語(mask)と珍しい語の行が0になる。
  - 印の語の行は GPU に常に置く
  - 起点の語(各要求の先頭1語)だけは、グラフを流す直前に SSD から読んで横の表に入れる
"""

import logging
import os

import numpy as np
import torch
from torch import nn

logger = logging.getLogger("vllm.bonsai_ext.dflash_ssd_embed")


class DraftSSDEmbedding(nn.Module):
    def __init__(self, base: nn.Module, mask_id: int, max_tokens: int):
        super().__init__()
        self.base = base
        dev, dt, h = base.weight.device, base.weight.dtype, base.embedding_dim
        self.mask_id = mask_id
        self.register_buffer("mask_row", self._rows(np.array([mask_id]), dev)[0], persistent=False)
        self.register_buffer("side", torch.zeros(max_tokens, h, dtype=dt, device=dev), persistent=False)

    def _rows(self, ids: np.ndarray, device) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(self.base.table[ids]))
        return t.view(torch.bfloat16).to(device)

    def fill(self, input_ids: torch.Tensor, num_reqs: int, stride: int) -> None:
        """グラフの直前に呼ぶ。GPU に無い起点の語の行を横の表へ入れる。"""
        ids = input_ids[: num_reqs * stride : stride].cpu().numpy()
        miss = np.nonzero(self.base.slot_cpu[ids] < 0)[0]
        if len(miss):
            pos = torch.from_numpy(miss * stride).to(self.side.device)
            self.side[pos] = self._rows(ids[miss], self.side.device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        slot = self.base.slot[input_ids]
        rows = self.base.weight[slot.clamp_min(0)]
        rows = torch.where((slot >= 0).unsqueeze(-1), rows, self.side[: input_ids.shape[0]])
        return torch.where((input_ids == self.mask_id).unsqueeze(-1), self.mask_row, rows)


class BlockHadamard(nn.Module):
    """head_dim ごとに独立した入力の回転。重みを持たない(hadacore が計算で作る)。"""

    def __init__(self, dims: dict[int, int]):
        super().__init__()
        self.dims = dims

    def process_weights_after_loading(self) -> None:
        pass

    def forward(self, value: torch.Tensor, part_id: int = 0) -> torch.Tensor:
        d = self.dims.get(part_id)
        if d is None:
            return value
        import vllm._custom_ops as ops

        return ops.hadacore_transform(value.unflatten(-1, (-1, d)), inplace=False).flatten(-2, -1)


def _allow_block_hadamard_with_tp() -> None:
    """vLLM は GPU 複数枚での回転を一律に断る。head_dim ごとに独立した入力側の回転で、分けた後の入力幅が
    head_dim で割り切れるなら、枚ごとに回転しても全体の回転と同じ結果なので通す。それ以外は今までどおり断る。"""
    # 循環 import を避けるため、親を先に読む
    import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors  # noqa: F401
    from vllm.model_executor.layers.quantization.compressed_tensors.transform import linear as L
    from vllm.model_executor.layers.quantization.compressed_tensors.transform import module as M

    orig = M.HadamardTransform

    class Hadamard(orig):
        def __new__(cls, transforms, layer, weight_loader, input_size_per_partition, output_partition_sizes):
            if M.get_tensor_model_parallel_world_size() > 1 and all(
                t.scheme.type == "hadamard"
                and t.scheme.head_dim
                and t.args.location == M.TransformLocation.INPUT
                and input_size_per_partition % t.scheme.head_dim == 0
                for t in transforms.values()
            ):
                return BlockHadamard({k: t.scheme.head_dim for k, t in transforms.items()})
            return super().__new__(cls)

    L.HadamardTransform = Hadamard


def _pass_fused_names_to_draft_quant_config() -> None:
    """0.35 は先読み側の量子化設定に、結合した層(qkv_proj / gate_up_proj)の組の表を渡さない。
    compressed-tensors の部品だと結合した層が量子化なしで作られ、重みの読み込みで止まるので渡す。"""
    from vllm.model_executor.models import qwen3_dflash as Q

    orig = Q.get_draft_quant_config

    def get(vllm_config):
        qc = orig(vllm_config)
        if qc is not None and hasattr(qc, "packed_modules_mapping"):
            qc.packed_modules_mapping = {**Q.Qwen3ForCausalLM.packed_modules_mapping, **qc.packed_modules_mapping}
        return qc

    Q.get_draft_quant_config = get


def install() -> None:
    if os.environ.get("BONSAI_DFLASH_SSD") != "1":
        return
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as S

    if getattr(S.load_dflash_model, "_bonsai", False):
        return
    _allow_block_hadamard_with_tp()
    _pass_fused_names_to_draft_quant_config()
    if os.environ.get("BONSAI_DFLASH_TORCH_TOPK") == "1":
        # FlashInfer の topk は初回の組み立てが長い(1並列で数分)。PyTorch の topk で代える
        from vllm.model_executor.layers import logits_processor as LP

        LP._flashinfer_topk = lambda: None
    orig_load = S.load_dflash_model

    def load(target_model, vllm_config):
        from bonsai_ext.ssd_embedding import SSDEmbedding

        model = orig_load(target_model, vllm_config)
        inner = model.model
        if isinstance(inner.embed_tokens, SSDEmbedding):
            base = inner.embed_tokens
            n = vllm_config.scheduler_config.max_num_seqs * (inner.config.dflash_config["block_size"] + 1)
            del inner.embed_tokens
            inner.embed_tokens = DraftSSDEmbedding(base, inner.config.dflash_config["mask_token_id"], n)
            logger.info("bonsai_ext: draft uses the SSD embedding table (side rows %d)", n)
        return model

    load._bonsai = True
    S.load_dflash_model = load

    def wrap(name, before):
        orig = getattr(S.DFlashSpeculator, name)

        def f(self, *a, **k):
            before(self, *a, **k)
            return orig(self, *a, **k)

        setattr(S.DFlashSpeculator, name, f)

    def fill(self, num_reqs):
        e = getattr(self.model.model, "embed_tokens", None)
        if isinstance(e, DraftSSDEmbedding):
            e.fill(self.input_buffers.input_ids, num_reqs, self.num_query_per_req)

    wrap("_prepare_graph_replay", lambda self, input_batch, *a, **k: fill(self, input_batch.num_reqs))
    # グラフを使わない時(形が合わない人数・起動時の試し計算)も同じ表を見る
    def eager(self, num_tokens, *a, **k):
        if not torch.cuda.is_current_stream_capturing() and not torch.compiler.is_compiling():
            fill(self, num_tokens // self.num_query_per_req)

    wrap("_run_model", eager)
