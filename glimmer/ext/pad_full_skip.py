"""Glimmer(窓付きの層と全体を見る層が混ざるモデル)で TurboQuant/OSCAR KV を使うための置き場の調整。

TurboQuant は密なモデルで最初と最後の2層を縮めずに残す(境目の保護)。Glimmer では
51層目(昔まで見る層)がそれに当たり、bf16 のまま普通の大きさの置き場を取る。窓付きの層は
共通の置き場の大きさ(skip_page_size_padded)に詰め物をして揃えるのに、この層だけは揃えないので、
unify_kv_cache_spec_page_size の assert で止まる。ここでは窓付きの層と同じやり方で、
縮めない全体注意の層も共通の大きさに揃える。
"""
import logging

logger = logging.getLogger("bonsai_ext")


def install() -> None:
    from dataclasses import replace

    from vllm.model_executor.layers.attention import attention as A
    from vllm.v1.kv_cache_interface import AttentionSpec

    orig = A.Attention.get_kv_cache_config
    if getattr(orig, "_pad_full_skip", False):
        return

    def get_kv_cache_config(self, vllm_config):
        cfg = orig(self, vllm_config)
        shared = vllm_config.cache_config.skip_page_size_padded
        if cfg is None or not shared or self.sliding_window is not None:
            return cfg
        spec = cfg.spec
        if type(spec) is not AttentionSpec or spec.page_size_padded is not None:
            return cfg
        if spec.kv_quant_mode.is_turboquant:
            return cfg
        per_tok = replace(spec, block_size=1).page_size_bytes
        if per_tok * spec.block_size <= shared and shared % (per_tok * spec.block_size) == 0:
            return cfg
        bs = A._largest_kernel_block_within(
            self.attn_backend, per_tok, shared, spec.block_size, None,
            divisor_of=None, layer_name=self.layer_name)
        new = replace(spec, block_size=bs, page_size_padded=shared)
        logger.info("pad_full_skip: %s block %d->%d page %d->%d",
                    self.layer_name, spec.block_size, bs, spec.page_size_bytes, shared)
        return replace(cfg, spec=new)

    get_kv_cache_config._pad_full_skip = True
    A.Attention.get_kv_cache_config = get_kv_cache_config


def install_align() -> None:
    """2026-12-21: 容量の計算(_align_heterogeneous_kv_block_size)は backend_classes[0] を基準にする。
    Glimmer では0層目の FLASH_ATTN が先頭に来て、k3v2 を詰めずに 1トークン256Bと見積もる(本当は88B)。
    共通の置き場が3倍近くに膨らむので、縮める KV のときは TurboQuant を基準にする。"""
    from vllm.platforms import interface as I

    orig = I.Platform.__dict__["_align_heterogeneous_kv_block_size"].__func__
    if getattr(orig, "_tq_base", False):
        return

    def _align(cls, vllm_config, backend_cls):
        cd = vllm_config.cache_config.cache_dtype
        if isinstance(cd, str) and cd.startswith("turboquant_"):
            from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend
            if backend_cls is not TurboQuantAttentionBackend:
                logger.info("pad_full_skip: align with TURBOQUANT instead of %s", backend_cls.get_name())
                backend_cls = TurboQuantAttentionBackend
        return orig(cls, vllm_config, backend_cls)

    _align._tq_base = True
    I.Platform._align_heterogeneous_kv_block_size = classmethod(_align)
