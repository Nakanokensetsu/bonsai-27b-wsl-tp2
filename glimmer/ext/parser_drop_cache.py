"""Cache the per-request special-token drop table of vLLM's streaming parser engine.

vLLM 0.35 recompiles one regex per special token (2,044 for Muse Glimmer) every time a reasoning/tool parser is
constructed, i.e. several times per chat request (~0.13 s each, serial in the API server). Upstream main caches it with
functools.lru_cache; this is the same idea for 0.35. The result is read-only for all callers. BONSAI_PARSER_CACHE=0
turns it off.
"""
import os

_cache: dict = {}


def install() -> None:
    if os.environ.get("BONSAI_PARSER_CACHE", "1") == "0":
        return
    from vllm.parser.engine import streaming_parser_engine as m

    orig = m._build_drop_info
    if getattr(orig, "_bonsai_cached", False):
        return

    def cached(config, tokenizer):
        try:
            key = (
                tuple(tokenizer.all_special_tokens),
                tuple(tokenizer.all_special_ids),
                frozenset(config.token_id_terminals.values()),
                frozenset(config.terminal_literals),
                frozenset(config.preserve_tokens),
                tuple((t.name, t.pattern.pattern, t.is_literal, t.literal) for t in config.terminal_defs),
            )
        except Exception:
            return orig(config, tokenizer)
        if key not in _cache:
            if len(_cache) >= 32:
                _cache.clear()
            _cache[key] = orig(config, tokenizer)
        return _cache[key]

    cached._bonsai_cached = True
    m._build_drop_info = cached
