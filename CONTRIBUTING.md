# Contributing

Start with the [architecture](docs/ARCHITECTURE.md), [methodology](docs/METHODOLOGY.md), and [reproducibility levels](docs/REPRODUCIBILITY.md). This repository contains both a deployable inspection package and historical research workers. They have different execution requirements.

For a local CPU development environment, use Python3.11 or3.12, create a virtual environment, and install `pip install -e ".[dev]"`. Run `pytest -q` and `ruff check src tests`. Model tests require the optional Torch dependencies; no dataset download is needed for procedural fixtures. Do not disable Windows security protections to work around a broken binary environment.

Add focused behavioral tests for changes to metrics, calibration, geometry, identity or model behavior. A documentation-only edit does not require model retraining. Keep data/configuration/model/recipe choices separate and use the shared runner rather than inventing an untracked notebook training loop.

Historical numerical workers, contracts and payload source hashes are evidence. Do not reformat or rename them casually. Create a new execution revision or a small adapter when an execution fix is necessary, preserve the failed receipt, and replay the exact incumbent before reading candidate quality. In particular, a successful SDK call or a `passed` numerical result is not a successful quality hypothesis.

Never commit dataset images, prediction arrays, masks, vendor weights, credentials or signed download URLs. Clear notebook outputs before publication. Keep authored metric-only plots under `reports/figures/` and cite the recorded inputs. Run the license guard against the whole history, not just the current tree.

For research changes, state the question, matched controls, normal roles, public-development reuse, finite candidate family, acceptance gates and selection rule before execution. Report failures, category regressions and conditional branches that were never opened. Do not describe feedback already seen on the benchmark server as a fresh holdout.

Use descriptive commits. Avoid force pushes and history rewriting. Follow the active owner-approved publication and cleanup plan; do not start paid cloud jobs as a side effect of documentation, testing or restoration.
