"""The learned QSA block indexer of the ``Qwen3.8-27B-QSA-GGUF`` releases.

The 27B QSA adaptation keeps the dense Qwen3.5/3.8-27B text tower (64 layers, 16
full-attention + 48 Gated DeltaNet) and adds a 4-head, 128-dim block indexer to each of
the 16 full-attention layers. Published QSA-27B GGUFs therefore carry 80 extra F32
tensors on top of the 866 tensors of the stock model (``blk.N.indexer.*``), which the
stock ``qwen3_8_27b_gguf`` recipe rejects as unknown names.

Indexer mathematics (the QSA-27B Op contract in ``include/ninfer/ops/qsa_indexer27b.h``)::

    K_b = rope(groupnorm(mean_{i<4} k[4b+i], key_norm), 4b)
    score_b = sum_{h<4} relu(q_h . K_b)

The source GGUFs store every zero-centred indexer norm as ``1 + w`` and every indexer
tensor as F32; ``sources`` removes that offset on read. ``register_parameters`` adds
the five logical parameters per QSA layer that the engine binds (four when a donor has
no per-token key norm), and ``assign_sources`` registers and assigns them on a recipe.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .model import Model, Parameter
from .sources.gguf import GGUFFile
from .sources.logical import LogicalSource, array_source
from .ternary import HIDDEN, LAYERS, full_attention

INDEXER_HEADS = 4
INDEXER_DIM = 128
#: Four positions per indexer block; also ``indexer_compress_ratio`` in the engine.
COMPRESS_RATIO = 4
#: Token budget. The engine selects ``INDEXER_BUDGET / COMPRESS_RATIO`` = 512 blocks.
INDEXER_BUDGET = 2048

# The direct format of the indexer's three norm weights unless the target config asks for
# FP32 (``fp32_direct``). The two projections are BF16 either way: the kernels read them
# as BF16 and the engine binds them so.
DIRECT_FORMAT = "bf16"


def indexer_direct_format(config) -> str:
    """The direct format for the indexer's three norms on this target.

    ``fp32`` when the target config sets ``fp32_direct`` — the donor already stores these
    as F32 and the ``1 + w`` un-fold happens in F32 either way, so nothing is rounded —
    and ``bf16`` otherwise. Both converter routes (the official GGUF recipe and the graft)
    resolve it here, so a grafted artifact matches one converted straight from a QSA GGUF.
    """

    return "fp32" if bool(config.get("fp32_direct", False)) else DIRECT_FORMAT

QSA_HEADER = {
    "qwen35.attention.indexer.head_count": INDEXER_HEADS,
    "qwen35.attention.indexer.key_length": INDEXER_DIM,
    "qwen35.attention.indexer.top_k": INDEXER_BUDGET,
}

COMPRESS_RATIOS_KEY = "qwen35.attention.compress_ratios"

#: The five tensors llama.cpp's QSA-27B converter writes for each full-attention layer.
ROLES = ("query", "key", "query_norm", "key_norm", "key_pre_norm")

#: The same four without the per-token key norm. Prefrontal-AI's long-16k-1M-heavy run pools
#: the raw keys and norms the block mean, so its maps carry no ``k_norm.pre_weight``; the
#: engine then takes the indexer Op's pool-then-norm path (``key_pre_norm`` absent).
ROLES_NO_PRE_NORM = ("query", "key", "query_norm", "key_norm")

_GGUF_SUFFIX = {
    "query": "q_proj.weight",
    "key": "k_proj.weight",
    "query_norm": "q_norm.weight",
    "key_norm": "k_norm.weight",           # pooled-key groupnorm (HF k_block_norm)
    "key_pre_norm": "k_norm.pre_weight",   # RMSNorm on the raw key before pooling
}

_SHAPES = {
    "query": (INDEXER_HEADS * INDEXER_DIM, HIDDEN),   # (512, 5120)
    "key": (INDEXER_DIM, HIDDEN),                     # (128, 5120)
    "query_norm": (INDEXER_DIM,),
    "key_norm": (INDEXER_DIM,),
    "key_pre_norm": (INDEXER_DIM,),
}

# All three norms are stored as ``1 + w`` by the QSA-27B GGUF exporter.
_NORM_ROLES = frozenset({"query_norm", "key_norm", "key_pre_norm"})


def qsa_layers() -> tuple[int, ...]:
    """The 16 full-attention layer indices of the Qwen3.8-27B text tower."""

    return tuple(layer for layer in range(LAYERS) if full_attention(layer))


def gguf_tensor(layer: int, role: str) -> str:
    return f"blk.{layer}.indexer.{_GGUF_SUFFIX[role]}"


def parameter_name(layer: int, role: str) -> str:
    return f"text/layers/{layer}/attention/indexer/{role}"


def expected_tensors() -> dict[str, tuple[tuple[int, ...], str]]:
    """The 16 x 5 F32 indexer tensors the QSA recipe adds to ``expected_tensors``."""

    return {
        gguf_tensor(layer, role): (_SHAPES[role], "F32")
        for layer in qsa_layers()
        for role in ROLES
    }


def check_header(gguf: GGUFFile) -> None:
    for key, expected in QSA_HEADER.items():
        if gguf.kv.get(key) != expected:
            raise ValueError(
                f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {expected!r}; "
                "is this a QSA-27B GGUF?"
            )
    ratios = gguf.kv.get(COMPRESS_RATIOS_KEY)
    if not isinstance(ratios, (list, tuple, np.ndarray)) or len(ratios) < LAYERS:
        raise ValueError(
            f"{gguf.path}: {COMPRESS_RATIOS_KEY} must be an array of at least {LAYERS} entries"
        )
    for layer in range(LAYERS):
        expected = COMPRESS_RATIO if full_attention(layer) else 0
        if int(ratios[layer]) != expected:
            raise ValueError(
                f"{gguf.path}: {COMPRESS_RATIOS_KEY}[{layer}] = {ratios[layer]!r}, "
                f"expected {expected}"
            )


def sources(gguf: GGUFFile, dtype: str = DIRECT_FORMAT) -> dict[str, LogicalSource]:
    """Read the 80 indexer tensors into logical sources, dropping the stored ``1 + w``.

    ``GGUFFile.read_direct`` returns F32/F16/BF16 words as float32 in row-major shape;
    the QSA release stores every indexer tensor as F32. Norm weights are cast to
    ``dtype`` (bf16 or fp32); the two projection matrices stay BF16, matching the
    engine's direct-format bindings.
    """

    out: dict[str, LogicalSource] = {}
    for layer in qsa_layers():
        for role in ROLES:
            name = gguf_tensor(layer, role)
            words = gguf.read_direct(name).astype(np.float32)
            if role in _NORM_ROLES:
                words = words - 1.0
            target = dtype if role in _NORM_ROLES else "bf16"
            torch_dtype = torch.float32 if target == "fp32" else torch.bfloat16
            out[parameter_name(layer, role)] = array_source(
                torch.from_numpy(np.ascontiguousarray(words)).to(torch_dtype), name
            )
    return out


# --- optional offline asset of the indexer tensors --------------------------------------
# Route-B graft can read the indexer tensors from a compact asset safetensors instead of a
# donor GGUF.  Two assets exist and they are NOT interchangeable:
#   indexer_tensors-long-16k-1M-heavy.safetensors  Prefrontal-AI's pooled-key indexer
#                                                  (four roles, zero-centred norms) -- default
#   indexer_tensors.safetensors                    kuraneko1's v2 five-role indexer, kept to
#                                                  reproduce older artifacts; never implicit
# The env var selects:
#   unset                -> the long-16k asset; when it is missing the caller is told the raw
#                           .pt donor is needed, and the legacy asset is NOT substituted
#   <path>               -> that asset file
#   legacy|legacy-v2     -> the legacy asset, only because the caller named it
#   off|none|0           -> disable the asset, require a donor GGUF exactly as before
# The legacy asset stores the GGUF's 1 + w norms; the long-16k one stores zero-centred w and
# says so in its metadata.  sources_from_asset applies the matching un-fold either way.
_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
INDEXER_ASSET_NAME = "indexer_tensors-long-16k-1M-heavy.safetensors"
LEGACY_INDEXER_ASSET_NAME = "indexer_tensors.safetensors"
INDEXER_ASSET_ENV = "NINFER_QSA_INDEXER_ASSET"
_LEGACY_ASSET_TOKENS = ("legacy", "legacy-v2")
_indexer_warned: list = [False]


def indexer_asset_path() -> Path | None:
    raw = os.environ.get(INDEXER_ASSET_ENV)
    if raw is not None and raw.strip().lower() in ("off", "none", "0"):
        return None
    if (raw or "").strip().lower() in _LEGACY_ASSET_TOKENS:
        legacy = _ASSETS_DIR / LEGACY_INDEXER_ASSET_NAME
        if not legacy.is_file():
            raise ValueError(
                f"{INDEXER_ASSET_ENV}={raw}: the legacy indexer asset is missing ({legacy}); "
                "build it with tools/convert/extract_indexer_tensors.py <DONOR.gguf>")
        return legacy
    if raw:
        path = Path(raw)
        if not path.is_file():
            raise ValueError(f"{INDEXER_ASSET_ENV}: {path} is not an indexer asset file")
        return path
    default = _ASSETS_DIR / INDEXER_ASSET_NAME
    if default.is_file():
        return default
    if not _indexer_warned[0]:
        # *.safetensors is gitignored, so a fresh checkout has the manifest but no payload.
        # This asset is distilled from the .pt donor and cannot be rebuilt from a GGUF; say
        # so instead of quietly downgrading to the legacy five-role asset.
        print(
            f"warning: the QSA indexer asset is missing ({default});\n"
            "         this route needs the raw .pt donor - build the asset with\n"
            "         tools/convert/extract_long_16k_indexer.py <DONOR.pt>,\n"
            f"         or set {INDEXER_ASSET_ENV}=legacy to use the old kuraneko1 v2 asset "
            "on purpose.",
            file=sys.stderr,
        )
        _indexer_warned[0] = True
    return None


def has_indexer_asset() -> bool:
    return indexer_asset_path() is not None


def _asset_roles(handle) -> tuple[str, ...]:
    """Which roles an asset carries, from its keys alone.

    Five for a kuraneko1 donor, four for one without the per-token key norm. A mixture is
    refused: the engine's PreNorm choice is per artifact, not per layer.
    """

    keys = set(handle.keys())
    carries = [gguf_tensor(layer, "key_pre_norm") in keys for layer in qsa_layers()]
    if all(carries):
        return ROLES
    if not any(carries):
        return ROLES_NO_PRE_NORM
    partial = [layer for layer, has in zip(qsa_layers(), carries) if has]
    raise ValueError(
        f"indexer asset carries key_pre_norm on {len(partial)} of {len(carries)} layers "
        f"({partial[:3]}...); it must either have it on every layer or on none"
    )


def _asset_norm_form(handle) -> str:
    """How the asset stores norm weights: the fork's ``1 + w``, or the donor's own ``w``.

    ``one-plus`` is the default for assets without the field (subtract one on read). ``zero-centred`` skips it, which is what a donor
    whose norms are already the additive gamma needs: no round trip through ``w + 1``.
    """

    metadata = handle.metadata() or {}
    return str(metadata.get("norm_form", "one-plus"))


def sources_from_asset(path: Path | None = None,
                       dtype: str = DIRECT_FORMAT) -> dict[str, LogicalSource]:
    """Read the indexer tensors from the asset, converting exactly as sources() does."""
    path = path or indexer_asset_path()
    if path is None:
        raise ValueError(
            "no indexer asset: the default long-16k asset is missing (build it from the "
            "raw .pt donor with tools/convert/extract_long_16k_indexer.py), set "
            f"{INDEXER_ASSET_ENV}=legacy to use the old v2 asset on purpose, or pass a donor "
            "GGUF")

    from safetensors import safe_open

    out: dict[str, LogicalSource] = {}
    with safe_open(str(path), framework="pt") as handle:
        keys      = set(handle.keys())
        roles     = _asset_roles(handle)
        norm_form = _asset_norm_form(handle)
        expected  = {gguf_tensor(layer, role) for layer in qsa_layers() for role in roles}
        missing = sorted(expected - keys)
        if missing:
            raise ValueError(
                f"indexer asset {path} is missing {len(missing)} tensors ({missing[:3]}...)")
        for layer in qsa_layers():
            for role in roles:
                name = gguf_tensor(layer, role)
                # Stored as F32 for the three norms and BF16 for the two projections (the
                # converter casts those to BF16 anyway); go through F32 so either dtype works.
                words = (handle.get_tensor(name).detach().to("cpu").to(torch.float32)
                         .numpy().astype(np.float32))
                if tuple(words.shape) != tuple(_SHAPES[role]):
                    raise ValueError(
                        f"{name}: asset shape {tuple(words.shape)} != expected {_SHAPES[role]}")
                if role in _NORM_ROLES and norm_form != "zero-centred":
                    words = words - 1.0
                target = dtype if role in _NORM_ROLES else "bf16"
                torch_dtype = torch.float32 if target == "fp32" else torch.bfloat16
                out[parameter_name(layer, role)] = array_source(
                    torch.from_numpy(np.ascontiguousarray(words)).to(torch_dtype),
                    f"{name}[indexer-asset]",
                )
    return out


def register_parameters(model: Model, dtype: str = DIRECT_FORMAT,
                        pre_norm: bool = True) -> None:
    """Add the QSA logical parameters to a model built from the dense 27B geometry.

    The stock ``qwen3_5`` builder does not know about the indexer.  Registering the
    parameters here (with correctly shaped placeholder sources) lets the existing
    ``Recipe.assign`` / ``cast_direct`` pipeline write them into the artifact without
    changing the builder used by every other recipe. ``dtype`` is the direct format
    for the three norm weights (bf16 or fp32); the projections stay bf16. ``pre_norm``
    false registers the four tensors of a donor without the per-token key norm, which
    is also what tells the engine to pool the raw keys and norm the block mean.
    """

    for layer in qsa_layers():
        prefix = f"text/layers/{layer}/"
        for role in (ROLES if pre_norm else ROLES_NO_PRE_NORM):
            name = parameter_name(layer, role)
            if name in model.parameters:
                continue
            shape = _SHAPES[role]
            placeholder = array_source(
                torch.zeros(shape, dtype=torch.bfloat16), name + ":placeholder"
            )
            fmt = dtype if role in _NORM_ROLES else "bf16"
            model.add(
                Parameter(
                    name,
                    shape,
                    placeholder,
                    inputs=(prefix + "mixer_input",) if role in ("query", "key") else (),
                    direct_format=fmt,
                    residency="text",
                )
            )


def artifact_config() -> dict:
    """Fields the engine's qwen3_5 config needs to enable the QSA path."""

    return {
        "indexer_n_heads": INDEXER_HEADS,
        "indexer_head_dim": INDEXER_DIM,
        "indexer_compress_ratio": COMPRESS_RATIO,
        "indexer_budget": INDEXER_BUDGET,
    }


def assign_sources(model: Model, recipe, indexer_sources: dict[str, LogicalSource]) -> None:
    """Register and assign the QSA indexer parameters on `recipe` from `indexer_sources`.

    The role set follows the keys in `indexer_sources` (five roles with `key_pre_norm`, or
    four without it); a missing `key_pre_norm` binding selects the Op's pool-then-norm path.
    """
    from .methods import cast_direct

    indexer_dtype = indexer_direct_format(model.config)
    pre_norm = any(name.endswith("/key_pre_norm") for name in indexer_sources)
    register_parameters(model, dtype=indexer_dtype, pre_norm=pre_norm)
    model.config.update(artifact_config())
    roles = ROLES if pre_norm else ROLES_NO_PRE_NORM
    for layer in qsa_layers():
        for role in roles:
            recipe.add_parameter(parameter_name(layer, role))

    formats: dict[str, str] = {}
    for name, source in indexer_sources.items():
        parameter = model.parameters[name]
        recipe.assign(
            name, format=parameter.direct_format, method=cast_direct, source=source
        )
        formats[name] = parameter.direct_format
    for layer in qsa_layers():
        prefix = f"text/layers/{layer}/attention/indexer/"
        names = [prefix + "query", prefix + "key"]
        if len({formats[n] for n in names}) == 1:
            recipe.group(names)


__all__ = [
    "COMPRESS_RATIO",
    "COMPRESS_RATIOS_KEY",
    "DIRECT_FORMAT",
    "INDEXER_BUDGET",
    "INDEXER_DIM",
    "INDEXER_HEADS",
    "QSA_HEADER",
    "ROLES",
    "ROLES_NO_PRE_NORM",
    "artifact_config",
    "assign_sources",
    "check_header",
    "expected_tensors",
    "gguf_tensor",
    "parameter_name",
    "qsa_layers",
    "register_parameters",
    "sources",
    "sources_from_asset",
    "indexer_asset_path",
    "has_indexer_asset",
    "INDEXER_ASSET_ENV",
    "INDEXER_ASSET_NAME",
    "LEGACY_INDEXER_ASSET_NAME",
]
