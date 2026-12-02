"""E23, step 1 (GPU): per-block maps of the v5 components for a learned fusion head.

Per category, both v5 components are fitted on seven eighths of `train/good` (every training
image whose index is not a multiple of 8); the held-out eighth never enters a memory bank. Each
model then scores:

* `head/`       — the held-out training images, clean (normal pixels for the head);
* `synthetic/`  — `--variants` synthetic defects painted on each of them (positives, with masks),
                  `inspector.data.synthetic_defects`;
* `validation/` — `validation/good` (thresholds, as everywhere);
* `test_public/`— for development scoring only.

Stored per image (outside the repository; AD 2 is CC BY-NC-SA and derived maps stay local):
the ViT-H+ per-block distance grids, WRN50's raw map and input size, the native size, and the
synthetic mask at quarter resolution. Nothing here sees a test label.

    python scripts/ad2_e23_head_features.py --data-root data/raw/mvtec_ad2 --out C:/Users/<you>/mvi_head_features
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CATEGORIES = ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts")
DATA_CONFIG = "configs/data/mvtec_ad2.yaml"
DINO = "configs/recipes/candidate-v5-component-dinov3hplus.yaml"
WRN = "configs/recipes/candidate-v3-patchcore-1280.yaml"


def feature_rng(seed: int, category: str, image_id: str, held_out_index: int, variant: int,
                version: str = "stable-v2") -> np.random.Generator:
    from inspector.data.synthetic_defects import synthetic_rng

    if version == "legacy-v1":
        # Reproduce the original all-category E23 invocation, while allowing safe sharding.
        return np.random.default_rng((seed, CATEGORIES.index(category), held_out_index, variant))
    if version != "stable-v2":
        raise ValueError("unknown synthetic generator identity version")
    return synthetic_rng(seed, category, image_id, variant)


def verified_feature_cache(done: Path, cache_key: str) -> bool:
    """Never accept a legacy marker, another configuration, or missing/corrupt files."""
    from inspector.utils.hashing import hash_file

    if not done.is_file():
        return False
    previous = json.loads(done.read_text(encoding="utf-8"))
    if previous.get("cache_key") != cache_key:
        raise ValueError("incompatible feature cache; choose a new --out directory")
    files = previous.get("files", {})
    if not files or not all((done.parent / path).is_file() and hash_file(done.parent / path) == digest
                            for path, digest in files.items()):
        raise ValueError("feature cache incomplete or corrupt; choose a new --out directory")
    return True


def quarter_mask(mask: np.ndarray) -> np.ndarray:
    import cv2

    h, w = mask.shape
    return cv2.resize(mask.astype(np.float32), (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA) > 0.25


def fit_component(name: str, cat: str, data_root: str, *, seed: int = 0, recipe: str, device: str | None = None,
                  limit: int | None = None):
    """One v5 component fitted on seven eighths of `train/good` (indices not a multiple of 8).
    The components are fitted and run one after the other: ViT-H+ with its four 100k banks and
    WRN50 together exceed the 4 GB card, and the spill to shared memory made E23's first pass
    four to five times slower. Returns (model, the category's indices, the training list)."""
    from inspector.config import deep_merge, load_config
    from inspector.data.core import DatasetIndex
    from inspector.runner import prepare

    cfg = deep_merge(load_config(DATA_CONFIG), load_config(recipe))
    if device:
        cfg = deep_merge(cfg, {"model": {"device": device}})
    _, model, idx = prepare(cfg, method=cfg["model"]["name"], category=cat, seed=seed,
                            data_root=data_root, role="development")
    train = list(idx["train"])[: (8 * limit if limit else None)]
    bank = DatasetIndex([s for i, s in enumerate(train) if i % 8], root=idx["train"].root, category=cat,
                        split_name="train", layout=idx["train"].layout)
    model.fit(bank)
    return model, idx, train


def dino_maps(model, image: np.ndarray) -> dict:
    layers = model.layer_maps(model.transform.normalize_image(model.transform.resize_image(image)))
    return {"layers": layers.astype(np.float16)}


def wrn_maps(model, image: np.ndarray) -> dict:
    raw = model.predict_raw(image)
    return {"wrn": raw.raw_map.astype(np.float16), "wrn_input": np.array(raw.input_size),
            "native": np.array(image.shape[1::-1])}


def release() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--generator-version", choices=("legacy-v1", "stable-v2"), default="stable-v2",
                    help="legacy-v1 reproduces the original full-category E23 synthetic seeds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dino-recipe", default=DINO)
    ap.add_argument("--wrn-recipe", default=WRN)
    ap.add_argument("--device", default=None, help="override both models' device (smoke tests on cpu)")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests: first N images of every set")
    args = ap.parse_args()

    from inspector.config import load_config
    from inspector.data import load_category
    from inspector.data.synthetic_defects import synthetic_defect
    from inspector.data.transforms import load_image
    from inspector.runner import implementation_id
    from inspector.utils.hashing import hash_file, hash_object

    out = Path(args.out)
    for cat in args.categories:
        done = out / cat / "done.json"
        source_idx = load_category(args.data_root, cat, layout="mvtec_ad2")
        cache_spec = {
            "version": 2, "generator_version": args.generator_version, "category": cat, "seed": args.seed,
            "variants": args.variants, "limit": args.limit, "device": args.device,
            "recipes": [load_config(p) for p in (DATA_CONFIG, args.dino_recipe, args.wrn_recipe)],
            "implementation_id": implementation_id(), "script_sha256": hash_file(__file__),
            "data": {name: source_idx[name].manifest()["manifest_sha256"]
                     for name in ("train", "validation", "test_public")},
        }
        cache_key = hash_object(cache_spec)
        if verified_feature_cache(done, cache_key):
            print(f"{cat}: verified cache {cache_key[:12]}", flush=True)
            continue
        t0 = time.perf_counter()

        def items(idx, train, cat=cat):
            """(group, stem, image, extra) for every image to score; synthetic defects are redrawn
            from their seeds, so both passes see the same pixels."""
            held_out = [s for i, s in enumerate(train) if i % 8 == 0]
            for i, sample in enumerate(held_out):
                image = load_image(sample.image_path)
                yield "head", sample.image_path.stem, image, {}
                for k in range(args.variants):
                    defective, mask = synthetic_defect(
                        image, feature_rng(args.seed, cat, sample.rel_id(idx["train"].root),
                                           i, k, args.generator_version))
                    yield "synthetic", f"{sample.image_path.stem}_{k}", defective, {"mask": quarter_mask(mask)}
            for split in ("validation", "test_public"):
                samples = list(idx[split])[: args.limit] if args.limit else list(idx[split])
                for sample in samples:
                    yield (split, f"{sample.image_path.stem}_{sample.label}_{sample.image_path.parent.name}",
                           load_image(sample.image_path),
                           {"label": np.array(sample.label), "id": np.array(sample.rel_id(idx["train"].root)),
                            "mask_path": np.array(Path(sample.mask_path).resolve().relative_to(
                                Path(args.data_root).resolve()).as_posix() if sample.mask_path else ""),
                            "mask_path_base": np.array("data_root")})

        model, idx, train = fit_component("dino", cat, args.data_root, seed=args.seed, recipe=args.dino_recipe,
                                          device=args.device, limit=args.limit)
        layers = {(g, stem): dino_maps(model, image) for g, stem, image, _ in items(idx, train)}
        del model
        release()
        model, idx, train = fit_component("wrn", cat, args.data_root, seed=args.seed, recipe=args.wrn_recipe,
                                          device=args.device, limit=args.limit)
        n_held = 0
        for g, stem, image, extra in items(idx, train):
            (out / cat / g).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / cat / g / f"{stem}.npz", **layers[(g, stem)], **wrn_maps(model, image), **extra)
            n_held += g == "head"
        del model
        release()
        files = {p.relative_to(done.parent).as_posix(): hash_file(p)
                 for p in sorted(done.parent.glob("*/*.npz"))}
        temporary = done.with_suffix(".tmp")
        temporary.write_text(json.dumps({"category": cat, "held_out": n_held, "variants": args.variants,
                                         "cache_key": cache_key, "cache_spec": cache_spec, "files": files,
                                         "seconds": time.perf_counter() - t0}), encoding="utf-8")
        temporary.replace(done)
        print(f"{cat}: {n_held} held-out images, {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
