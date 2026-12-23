# 05 — Robustness evaluation

[Documentation](README.md) · [Results](../reports/05-robustness.md)

## Evaluation procedure

The detector is fitted on clean training normals. Calibration uses clean validation normals.
The same detector and thresholds are then evaluated on corrupted test images, so the study
measures the effect of an input change without adaptation.

The implementation in [`corruptions.py`](../src/inspector/robustness/corruptions.py) covers
Gaussian/motion blur, exposure changes, spatial illumination, resize round-trips, and
sensor-noise/JPEG perturbations. Translation is a separate geometric control. The main suite
uses five severity levels, scaled using each category's measured defect diameter where relevant.

Photometric changes leave ground-truth geometry unchanged. Geometric changes apply the same
transform to the image and mask. Identical seed, severity, and inputs reproduce the corruption.

## Reported quantities

- Image AUROC and localization metrics under each corruption.
- Recall, realized false-positive rate, and counts at the clean-data threshold.
- Input-guard refusal rates on normal and anomalous images.
- The severity definition and the clean reference result.

The study separates score ranking from thresholded decisions. A high AUROC can coexist with
many false alarms when the score distribution shifts.

## Native lighting changes

AD 2 capture-condition analyses and private mixed-lighting server results provide separate
evidence about real acquisition changes. Synthetic corruption results do not establish
performance under every real lighting change. See
[AD 2 diagnosis](../reports/12-ad2-lighting-and-resolution.md) and
[server evaluation](../reports/13-ad2-localization-and-server.md).

## Input guards

Exposure and focus guards are fitted from normal training images and can return `refused`
through the exported detector API. Their measured behavior is reported in E08/E08b and the
[model card](../MODEL_CARD.md). A refused image and a detected defect are different outcomes.
