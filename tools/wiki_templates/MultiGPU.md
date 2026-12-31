Use more than one GPU to fit a model, place its components on separate cards or split the work of each step. reForge runs these modes in one WebUI process. You can use cards with different amounts of VRAM.

## Quick start

1. Launch with all target GPUs visible. Use `--default-device 0` to choose a primary card or `--cuda-device 0,1` to expose a pair. `--cuda-device 0` hides the other cards.
2. Open **Settings → Offloading / MultiGPU / Devices**. You can enable **Show Offloading / MultiGPU / Devices bar at top of UI** to keep these controls near the model pickers.
3. Start with **Auto (Overflow Only)** if a model is too large for one card. Keep the seed and resolution fixed when comparing configurations.

| Goal | Setting to try |
| --- | --- |
| Keep the single GPU path while the model fits | **MultiGPU VRAM sharding mode** (`multigpu_shard_mode`) → `Auto (Overflow Only)`. Use `Off` to disable sharding. |
| Use multiple GPUs even when the model fits | `Auto (Overflow + Speed)`. Compare timings for your model and interconnect. |
| Place different components on different devices | Select `sd_primary_gpu` and set `sd_unet_device`, `sd_text_encoder_device` and `sd_vae_device` independently. |
| Split a large language encoder | **MultiGPU Text Encoder sharding** (`multigpu_te_shard_mode`) → `Auto`, pipeline or tensor parallelism. |
| Evaluate CFG branches, batches or `AND` prompts concurrently | Use **MultiGPU CFG Split** (`multigpu_cfg_split`) when every participating card can hold a copy. |

**Virtual VRAM Pool** uses another GPU for overflow. **Pipeline Parallelism** divides layers across devices. **Tensor Parallelism** splits attention heads and feed-forward work within a layer. A proportional split such as `2:1` can help when the GPUs differ.

[Settings](#settings-reference) · [Modes](#modes-explained) · [Automatic selection](#auto-mode-decision-rules) · [Model support](#model-family-support-matrix) · [Compatibility](#compatibility-notes) · [Benchmark results](@wiki/MultiGPU-benchmarks)

<!-- content -->

[See the benchmarks for overflow, mixed GPUs and single GPU comparisons](@wiki/MultiGPU-benchmarks).
