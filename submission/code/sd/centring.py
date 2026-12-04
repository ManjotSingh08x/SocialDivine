"""Centred DINOv3 descriptors for coarse retrieval.

Thermal and satellite CLS tokens each share a large common component, which makes all cosine scores similar.
Before the cosine, each side has a fixed mean subtracted and is L2-normalised again:

    tile:  unit(t - mu_L)   mu_L = mean tile token of level L, computed from the map at preprocessing
                            (preprocess/sat_means.npz; recomputed from tokens.npy at load if the file is missing)
    query: unit(q - mu_T)   mu_T = mean query token of the tuning frames, per encoder (DINOv3: code/sd/thermal_mean.json,
                            60 frames; CAEVL: code/sd/caevl_query_mean.json), a frozen constant; never computed from
                            the evaluated images, SPEC section 6

Same maths as the 440-frame experiment (submission/scripts/gpu_ablations/4-4_table_8_descriptor_centring.py): float32 throughout, means over the
stored float16 tokens converted to float32.
"""
import hashlib
import json
import os

import numpy as np

SAT_MEANS_FILE = "sat_means.npz"


def file_sha256(path):
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def level_means(tiles, tokens):
    """(levels, means): mean float32 token per tile level, levels sorted as in Localiser."""
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    means = np.stack([np.asarray(tokens[np.flatnonzero(np.isclose(tiles[:, 0], g))], dtype=np.float32).mean(0)
                      for g in levels])
    return np.array(levels, np.float64), means.astype(np.float32)


def write_sat_means(pre_dir, tiles, tokens):
    levels, means = level_means(tiles, tokens)
    np.savez(os.path.join(pre_dir, SAT_MEANS_FILE), levels=levels, means=means)
    return levels, means


def load_sat_means(pre_dir, tiles, tokens, log=None):
    """{level: mean} from preprocess/sat_means.npz, or computed from the tokens if missing or stale."""
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    path = os.path.join(pre_dir, SAT_MEANS_FILE)
    if os.path.isfile(path):
        d = np.load(path)
        if len(d["levels"]) == len(levels) and np.allclose(d["levels"], levels) and d["means"].shape[1] == tokens.shape[1]:
            return {g: d["means"][i].astype(np.float32) for i, g in enumerate(levels)}
        reason = "does not match tiles.npy"
    else:
        reason = "missing"
    if log:
        log(f"centring: {SAT_MEANS_FILE} {reason}, satellite means computed from tokens.npy")
    lv, means = level_means(tiles, tokens)
    return {float(g): means[i] for i, g in enumerate(lv)}


def query_mean_path(encoder=None, preprocess_dir=None):
    """The query-mean file for the retrieval encoder. Prefers <preprocess_dir>/query_mean.json when present
    (required when self-supervised map-adapted encoder weights are bundled in preprocess_dir/models/)."""
    from . import settings
    if preprocess_dir:
        cand = os.path.join(preprocess_dir, "query_mean.json")
        if os.path.isfile(cand):
            return cand
    encoder = encoder or settings.RETRIEVAL_ENCODER
    return {"caevl": settings.CAEVL_QUERY_MEAN, "mixvpr": settings.MIXVPR_QUERY_MEAN}.get(encoder, settings.THERMAL_MEAN)


def load_thermal_mean(path, dim, encoder=None, weights_path=None, require_sha_match=False):
    """Query mean (dim,) from a JSON file. Verifies encoder match and (when present or required) weights_sha256
    so finetuned map-adapted encoders can never silently subtract a stale Pokhran query mean."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: no query mean for encoder {encoder}; compute it from the tuning frames "
                                f"with submission/tools/query_mean.py, or set CENTRE_DESCRIPTORS false")
    with open(path) as f:
        d = json.load(f)
    if encoder is not None and d.get("encoder", "dinov3") != encoder:
        raise ValueError(f"{path} is a {d.get('encoder', 'dinov3')} query mean, the retrieval encoder is {encoder}")
    expected_sha = d.get("weights_sha256")
    if weights_path and os.path.isfile(weights_path):
        actual_sha = file_sha256(weights_path)
        if expected_sha is not None:
            if expected_sha != actual_sha:
                raise ValueError(
                    f"{path} weights_sha256 ({expected_sha[:12]}...) does not match active encoder "
                    f"{weights_path} ({actual_sha[:12]}...)"
                )
        elif require_sha_match:
            raise ValueError(
                f"Artefacts-bundled encoder {weights_path} requires <preprocess_dir>/query_mean.json with matching "
                f"weights_sha256 ({actual_sha[:12]}...), but {path} has no weights_sha256"
            )
    elif require_sha_match:
        raise ValueError(f"Artefacts-bundled encoder requires a valid weights_path and matching query_mean.json")
    mu = np.array(d["mean"], dtype=np.float32)
    if mu.shape != (dim,) or not np.isfinite(mu).all():
        raise ValueError(f"{path}: thermal mean of shape {mu.shape}, expected ({dim},) finite values")
    return mu
