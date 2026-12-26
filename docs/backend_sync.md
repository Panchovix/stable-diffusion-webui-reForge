# Backend sync

For maintainers. `comfy/` and `node_helpers.py` are vendored from ComfyUI at the commit named in `comfy_upstream.txt` (with `LICENSE-ComfyUI` as the license text), plus a small tracked series of performance patches in `patches/comfy/`. `comfy_upstream.txt` also records the describe and date of that commit, the pins of `comfy-kitchen`, `comfy-aimdo`, `transformers` and `huggingface_hub`, and the SHA-256 of `node_helpers.py`. Any change inside `comfy/` must be tracked in `patches/comfy/` so `tools/comfy_sync.py` verifies and reapplies it on sync; everything else reForge needs lives in `modules_forge/`.

## Runtime patches on the `comfy` namespace

The complete list:

- `comfy.k_diffusion.sampling.torch` is replaced by `TorchHijack` while sampling, so the noise follows the WebUI seeds (`modules/sd_samplers_common.py`, through `scoped_torch_hijack` in `modules_forge/sampling_host.py`, which restores it afterwards).
- `SDXL_flux2` is inserted in `comfy.supported_models.models` (`modules_forge/families.py`).
- The `sage_reforge` attention is registered through `comfy.ldm.modules.attention.register_attention_function` when `--use-sage-attention` is given and `sageattention` is installed (`modules_forge/attention_sage.py`).
- With `--xformers` or `--force-enable-xformers`, when the backend did not detect xformers but it imports through mslk, `comfy.model_management.XFORMERS_IS_AVAILABLE`, `XFORMERS_VERSION` and `XFORMERS_ENABLED_VAE` are set (`modules_forge/bootstrap.py`).

The first three are listed as hot patches in `tools/comfy_contract.json`, so `check` fails if their targets disappear upstream.

## Syncing with upstream

`tools/comfy_sync.py` runs with the WebUI venv and imports the backend on the CPU only (a subprocess with `CUDA_VISIBLE_DEVICES=""` and `--always-cpu`). It needs a ComfyUI clone, which it only reads, and fetches with `git fetch --tags` in `sync` unless `--no-fetch` is given.

    python tools/comfy_sync.py check [--clone PATH_TO_COMFYUI] [--write] [--no-runtime] [--python PYTHON]
    python tools/comfy_sync.py sync REF --clone PATH_TO_COMFYUI [--no-fetch] [--no-runtime] [--python PYTHON]

`--python` is the interpreter of the WebUI venv used for the CPU import (by default the one running the script). `--no-runtime` skips that import.

`check` verifies:

- that `comfy/`, `node_helpers.py`, `LICENSE-ComfyUI`, and `patches/comfy/` have no unstaged local changes and that `node_helpers.py` matches the SHA-256 in `comfy_upstream.txt`. With `--clone`, also that every patch in `patches/comfy/` applies cleanly to the commit in `comfy_upstream.txt`, that `comfy/` and `node_helpers.py` match `upstream + patches/comfy/` entry by entry (mode, blob and path), and that `LICENSE-ComfyUI` matches `LICENSE` upstream.
- the tree against the contracts in `tools/comfy_contract.json`: signatures of the backend symbols used by reForge and by third-party extensions, hashes of the function bodies reForge depends on, the `ldm_patched` alias table, the runtime patches above and the flags passed by the bootstrap, which must exist in `comfy/cli_args.py`. It also checks that every `comfy.*` name used in `modules/`, `modules_forge/`, `extensions-builtin/`, `ldm/` and `sgm/` exists.
- with `--clone`, that the functions copied into `modules_forge/comfy_recipes/` still match their origin upstream (`tools/recipes_check.py`).
- the registry: model classes, CLIP types and latent formats new in the pin or gone from it, which need a look at `modules_forge/family_hints.py`.
- the CPU import of the backend, the alias and the tests in `test/test_backend_alias.py`.

It exits with 1 when something is red. Yellow is something to read, not a failure: new parameters with a default, new upstream flags, a contract function whose body changed, a missing `--clone`, or a registry change. `check --write` first regenerates `tools/comfy_contract.json` from the current tree.

`sync REF` runs on a clean, separate worktree, and the ComfyUI clone must be clean too. It stops if upstream needs a newer torch than the launcher installs. Then it replaces `comfy/`, `node_helpers.py` and `LICENSE-ComfyUI` with `git archive REF`, keeping the upstream file modes, reapplies all tracked patches in `patches/comfy/` (failing loudly in red if any patch conflicts so optimizations are never silently lost), raises `comfy-kitchen`, `comfy-aimdo`, `transformers` and `huggingface_hub` in `requirements_versions.txt` only when upstream raised the floor, rewrites `comfy_upstream.txt`, stages those files, and runs the checks above except the registry against the new commit, printing the upstream flags that changed and the `git log -L` of every contract function and recipe whose body changed.

The sync commit, `Backend: sync comfy/ to <describe>`, contains only `comfy/`, `node_helpers.py`, `LICENSE-ComfyUI`, `comfy_upstream.txt` and `requirements_versions.txt`. Whatever the checks force to change in reForge goes in a separate commit after it, together with `check --write`. Before pushing, generate on the GPU and compare against the previous reference.
