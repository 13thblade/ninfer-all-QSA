"""Converter recipe: graft the QSA-27B block indexer while converting a GGUF.

Route B of QSA conversion: the 866 dense base tensors are read from the target GGUF and
the QSA indexer tensors come from a QSA donor GGUF (`--source indexer=FILE.gguf`) or an
indexer asset safetensors, in the same conversion pass, so no intermediate grafted GGUF
is written::

    python -m tools.convert \
      --model Qwen3.8-27B-base \
      --recipe tools/convert/qsa_graft_recipe.py:graft_qsa_indexer \
      --components text,vision,mtp \
      --source gguf=Qwen3.8-27B-base.gguf \
      --source indexer=Qwen3.8-27B-QSA.gguf \
      --out Qwen3.8-27B-QSA.ninfer

When the target GGUF already carries its indexer tensors the graft step is skipped and
it goes through the `qwen3_8_27b_qsa_gguf` recipe directly (no donor needed).
"""
from __future__ import annotations

import os
from pathlib import Path

from tools.convert import qsa_gguf
from tools.convert.gguf_blocks import (
    _group_same_format,
    has_mtp,
    qwen3_8_27b_gguf,
    qwen3_8_27b_qsa_gguf,
    validate,
)
from tools.convert.methods import cast_direct
from tools.convert.sources.gguf import GGUFFile
from tools.convert.ternary import HIDDEN, LAYERS

#: Environment fallback so the recipe can run without ``--source indexer``.
DONOR_ENV = "QSA_INDEXER_GGUF"

#: The only GGUF metadata key a donor may not share with an incompatible base.
INDEXER_TENSOR = ".indexer."


def has_indexer(gguf: GGUFFile) -> bool:
    """True when this GGUF already carries the 80 QSA indexer tensors."""

    return any(INDEXER_TENSOR in name for name in gguf.tensors)


def donor_path(sources) -> Path | None:
    """The donor GGUF named by ``--source indexer=`` or ``QSA_INDEXER_GGUF``."""

    source = None
    try:
        source = sources["indexer"]
    except (KeyError, ValueError):
        source = None
    path = getattr(source, "path", None) or os.environ.get(DONOR_ENV)
    return Path(path) if path else None


def open_donor(sources) -> GGUFFile:
    """Return the donor as a ``GGUFFile`` (re-opening it if it came in another wrapper)."""

    path = donor_path(sources)
    if path is None:
        raise ValueError(
            "this target GGUF has no QSA indexer tensors, so the graft needs a donor: "
            "--source indexer=<Qwen3.8-27B-QSA>.gguf (or set QSA_INDEXER_GGUF)"
        )
    source = sources["indexer"] if "indexer" in sources else None
    if isinstance(source, GGUFFile):
        return source
    return GGUFFile(path)


def check_donor(donor: GGUFFile, block_count: int | None = None) -> None:
    """Refuse any donor that is not a Qwen3.8-27B-QSA indexer carrier."""

    if donor.kv.get("general.architecture") != "qwen35":
        raise ValueError(
            f"{donor.path}: general.architecture is "
            f"{donor.kv.get('general.architecture')!r}, expected 'qwen35'"
        )
    # The indexer header keys and the 4-on-full-attention-layer ratio pattern.
    qsa_gguf.check_header(donor)
    if int(donor.kv.get("qwen35.embedding_length") or 0) != HIDDEN:
        raise ValueError(
            f"{donor.path}: embedding_length is "
            f"{donor.kv.get('qwen35.embedding_length')!r}, expected {HIDDEN}"
        )
    if block_count is not None and int(donor.kv.get("qwen35.block_count") or 0) != block_count:
        raise ValueError(
            f"{donor.path}: block_count is {donor.kv.get('qwen35.block_count')!r}, "
            f"the target has {block_count}"
        )

    expected = qsa_gguf.expected_tensors()
    missing = sorted(name for name in expected if name not in donor.tensors)
    if missing:
        raise ValueError(
            f"{donor.path}: not a QSA-27B donor, missing {len(missing)} indexer tensors "
            f"({missing[:3]}...)"
        )
    for name, (shape, kind) in expected.items():
        info = donor.tensors[name]
        if info.shape != shape or info.type_name != kind:
            raise ValueError(
                f"{donor.path}: {name} is {info.type_name} {info.shape}, "
                f"expected {kind} {shape}"
            )
    extra = sorted(
        name for name in donor.tensors if INDEXER_TENSOR in name and name not in expected
    )
    if extra:
        raise ValueError(f"{donor.path}: unexpected extra indexer tensors {extra[:3]}")


def graft_qsa_indexer(model, recipe, sources) -> None:
    """Target GGUF + QSA donor -> a QSA ``.ninfer``; already-QSA targets convert directly."""

    target = sources["gguf"]
    if not isinstance(target, GGUFFile):
        raise ValueError("--source gguf must name the model's .gguf file")

    if has_indexer(target):
        # Preflight said the file is already grafted: no donor, no rewrite.
        qwen3_8_27b_qsa_gguf(model, recipe, sources)
        return

    config = model.config
    if (
        "num_experts" in config
        or config["hidden_size"] != HIDDEN
        or config["num_hidden_layers"] != LAYERS
    ):
        raise ValueError("the QSA graft recipe requires the Qwen3.8-27B Dense geometry")
    validate(target)
    mtp = "mtp" in model.components
    if mtp and not has_mtp(target):
        raise ValueError(f"{target.path}: the MTP component needs an -mtp GGUF (blk.64.nextn.*)")

    # Same rule as the official recipe, resolved in one place: fp32_direct keeps the three
    # indexer norms in FP32 (the donor's own values, un-folded in F32) and the two
    # projections stay BF16.
    indexer_dtype = qsa_gguf.indexer_direct_format(config)

    # Indexer source: the long-16k asset is the default.  The legacy kuraneko1 v2 asset is
    # reached only by naming it (NINFER_QSA_INDEXER_ASSET=legacy, or --indexer-asset legacy),
    # and a donor GGUF only when no asset is selected -- a missing default never downgrades.
    if qsa_gguf.has_indexer_asset():
        indexer_sources = qsa_gguf.sources_from_asset(dtype=indexer_dtype)
    else:
        donor = open_donor(sources)
        if donor.path.resolve() == target.path.resolve():
            raise ValueError(f"{donor.path}: the donor must not be the target file")
        check_donor(donor, block_count=target.kv.get("qwen35.block_count"))
        indexer_sources = qsa_gguf.sources(donor, dtype=indexer_dtype)

    # Pack the base before registering the extra logical parameters.
    qwen3_8_27b_gguf(model, recipe, sources)
    attach_indexer(model, recipe, indexer_sources)


def attach_indexer(model, recipe, indexer_sources) -> None:
    """Attach the indexer sources to an already configured dense 27B recipe."""
    qsa_gguf.assign_sources(model, recipe, indexer_sources)


configure = graft_qsa_indexer

__all__ = ["attach_indexer", "check_donor", "configure", "donor_path", "graft_qsa_indexer", "has_indexer"]
