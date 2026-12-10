# DINOv3 7B native inference feasibility

Completed **3 December 2026**, Asia/Saigon. **The two registered native normal frames passed on A100 80GB.** This unlocks a bounded accuracy pilot; no accuracy or leaderboard improvement was measured by this profile.

## Measured geometry and resources

| Category | Native width × height | Last two feature grids | Forward seconds | Peak allocated VRAM GiB |
|---|---|---|---:|---:|
| sheet_metal | 4224 × 1056 | each 4096 × 66 × 264 | 2.303 | 14.311 |
| wallplugs | 2448 × 2048 | each 4096 × 128 × 153 | 2.679 | 14.533 |

The source frame in each category was the largest normal by area within R3's selected train64 plus validation, not an exhaustive all-category maximum. Both frames were already divisible by 16. The registered edge-padding policy adds at most15 pixels if another frame needs it; no resizing or square reshaping is used.

The model ran on **NVIDIA A100-SXM4-80GB**, Torch 2.14.0+cu126, timm 1.0.30, BF16 weights/activations, normalized outputs from zero-based blocks 38 and 39. Both output maps were finite and nonconstant. A 256×256 crop from the first normal warmed kernels. Measurements are one full forward per category, exclude **30.870 seconds** of weight loading, and count PyTorch allocated memory rather than total device/driver memory. They do not prove A10 feasibility, eight-category limits or training memory.

## Public checkpoint and implementation

The configured credential returned HTTP403 for Meta's official gated repository. The [timm publication](https://huggingface.co/timm/vit_7b_patch16_dinov3.lvd1689m) is public and returned HTTP200 without credentials. Revision **b40f6c827cb02b13c7a23a76cf598489bb0f94e5** contains **6,716,030,976** parameters, with 4096 feature channels.

CPU preparation verified the complete **26,864,183,416-byte** safetensors file against SHA256 **467c8d1d13fff6a2486dbd5fad1a47a1343fa68d4aa528dec373c441724fab56**. GPU loading checked the prepared location/size and strictly loaded every model state key. The model card documents conversion differences in zero QKV biases and RoPE periods; the registered compatibility policy rounds periods to BF16 and then keeps FP32. Numerical agreement with RIIPS's original encoder has not been established.

An initial GPU attempt rejected an unsupported constructor argument before image access. Revision **eva-bf16-constructor-v1** switched to EVA's supported CUDA/BF16 initialization and strict checkpoint copy, retained the contract/normal IDs, and used canonical `/cache` paths. Old/new source hashes, failed calls and reservations were preserved. This changed model loading, not checkpoint values or feature policy.

## Cost and next experiment

Cap **2.50 USD**; total held reservations including the failed execution **1.271230 USD**. Completed worker active estimate **0.056158 USD**, failed worker estimate **0.008999 USD**. Estimates exclude controller, startup/build, storage and egress and are not invoices. Both explicitly identified profile apps are stopped with zero active tasks.

The registered follow-up fits normal PCA by float64 streaming centered moments on the fixed 64 training normals per category, then evaluates native7B residual maps and two fixed compositions against frozen CNN+DINO. It uses a separate **2 USD** cap; no public accuracy is inferred from this feasibility result. Normal/query fits remain separate from v6 production, and historical rice reproduction remains failed.

Receipts: [profile](studies/modal/dinov3-7b-normal-profile/query-profile.json), [audit](studies/modal/dinov3-7b-normal-profile/artifact-audit.json), [budget](studies/modal/dinov3-7b-normal-profile/query-budget-ledger.json), [shutdown](studies/modal/dinov3-7b-normal-profile/query-final-billing-and-apps.json), [execution revision](../configs/experiments/modal/dinov3-7b-profile-execution-fix-v1.json).
