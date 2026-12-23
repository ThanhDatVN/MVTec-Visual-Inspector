# 10 — Datasets and acquisition

[Documentation](README.md) · [Protocol](01-evaluation-protocol.md) ·
[Attribution](../ATTRIBUTION.md)

Datasets remain local under `data/`; Git tracks only manifests. Run acquisition commands from
the repository root. The scripts verify downloads and retain manifests for rechecking data.

## VisA

```bash
inspector fetch visa --out data/raw
inspector audit -c configs/data/visa_pcb1.yaml --data-root data/raw/VisA_20220922
```

The loader reads `split_csv/1cls.csv` and the official per-category image/mask paths. It does
not invent a replacement split from directory order. Validation normals are carved from the
training split with recorded settings. License: CC BY 4.0.

## MPDD

```bash
python -I scripts/data_fetch_mpdd.py
```

The acquisition script writes `data/raw/MPDD`. The loader uses the category's training, test,
and ground-truth layout. The recorded transfer experiment covers six categories with the
frozen VisA recipe. License: CC BY-NC-SA 4.0.

## MVTec AD 2

```bash
python -I scripts/data_fetch_mvtec_ad2.py
```

The acquisition script writes `data/raw/mvtec_ad2` and supports selecting categories with
`--categories`. The data layer distinguishes training, validation, public test, and private
server splits. Private ground truth is evaluated by MVTec's server. License: CC BY-NC-SA 4.0.

## Auditing and manifests

`inspector audit` checks split overlap and mask pairing; optional near-duplicate analysis is
available through the audit and study scripts. Dataset manifests record file identities.
See [`data/`](../src/inspector/data/) for the supported layouts and
[configuration examples](../configs/README.md) for category selection.

Use the recorded dataset version and split settings when reproducing a published run.
Do not substitute another dataset's split or annotation convention without labelling the change.
