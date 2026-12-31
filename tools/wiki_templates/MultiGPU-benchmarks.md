[MultiGPU setup and troubleshooting](@wiki/MultiGPU) · [Hardware and test details in the repository](@repo/blob/main/docs/multigpu.md#verified-benchmarks)

## Selected results

The following measurements use the hardware and workloads documented below. Results depend on the model, card pair, settings and interconnect.

| Hardware | Test | Observed result |
| --- | --- | --- |
| RTX 5080 16 GB + RTX 5090 32 GB | Krea 2 BF16, 24.5 GiB | `Auto (Overflow Only)` chose tensor parallelism. 8.76 + 16.37 GiB resident. 1.90 it/s in 4.40 s compared with 0.93 it/s in 9.54 s on the 5080 using Dynamic VRAM. |
| Same pair | Ideogram 4.6 BF16, 17.3 GiB | 2.64 it/s in 5.16 s compared with 1.25 it/s in 10.20 s. Sharding the Qwen3-VL 8B INT8 encoder kept 27.3 GiB resident. |
| Same pair | MiniMax H3 Image W4A8 and Qwen3-VL 32B INT8 | 37.0 to 38.9 GiB resident across the cards. |
| Same pair | Tensor parallel balance | 22.73 ms per step with automatic `2:1` balance and 29.45 ms with a uniform split. |
| Two RTX PRO 6000 Blackwell Max-Q cards, 96 GB each | Iterations per second relative to one card | Krea 2 +39.9% (+37.7% compiled in lite mode), Ideogram 4.6 +26.3%, Anima +21.9%, MOSS-Image +19.4% and MiniMax H3 +12.4%. |
| Single GPU with sharding off | Seven image and audio checks | Identical outputs in the tested cases. Speed varied from −0.7% to +3.6%. |

## Measurements

<!-- content -->
