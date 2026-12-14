import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NODE_PROGRESSBAR_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const code = fs.readFileSync(process.argv[1], "utf8");

let nowMs = 1000;
class FakeDate {
    constructor() { this._t = nowMs; }
    valueOf() { return this._t; }
}

const timers = [];
let nextTimerId = 1;
function fakeSetTimeout(fn, delay) {
    const id = nextTimerId++;
    timers.push({ id, fn, delay, due: nowMs + (delay || 0) });
    return id;
}

const requests = [];
const elements = [];

function makeEl(tag) {
    const el = {
        tagName: tag.toUpperCase(),
        className: "",
        style: {},
        textContent: "",
        children: [],
        parentNode: null,
        firstElementChild: null,
        childElementCount: 0,
        appendChild(child) {
            child.parentNode = this;
            this.children.push(child);
            this.firstElementChild = this.children[0] || null;
            this.childElementCount = this.children.length;
        },
        insertBefore(child, ref) {
            child.parentNode = this;
            const idx = this.children.indexOf(ref);
            if (idx >= 0) this.children.splice(idx, 0, child);
            else this.children.push(child);
            this.firstElementChild = this.children[0] || null;
            this.childElementCount = this.children.length;
        },
        removeChild(child) {
            const idx = this.children.indexOf(child);
            if (idx >= 0) {
                this.children.splice(idx, 1);
                child.parentNode = null;
            }
            this.firstElementChild = this.children[0] || null;
            this.childElementCount = this.children.length;
        },
    };
    elements.push(el);
    return el;
}

class FakeXHR {
    open(method, url, asyncFlag) {
        this.method = method;
        this.url = url;
        this.asyncFlag = asyncFlag;
        this.headers = {};
    }
    setRequestHeader(k, v) {
        this.headers[k] = v;
    }
    send(body) {
        requests.push({ xhr: this, url: this.url, data: JSON.parse(body), at: nowMs });
    }
    respond(status, payload) {
        this.readyState = 4;
        this.status = status;
        this.responseText = JSON.stringify(payload);
        this.onreadystatechange();
    }
}

const ctx = {
    Date: FakeDate,
    XMLHttpRequest: FakeXHR,
    Image: class { constructor() {} },
    document: {
        title: "reForge",
        createElement: makeEl,
    },
    navigator: {},
    opts: {
        show_progressbar: true,
        show_progress_in_title: true,
        live_preview_refresh_period: 500,
    },
    onUiLoaded: (fn) => fn(),
    setTimeout: fakeSetTimeout,
    clearTimeout: () => {},
    console,
};

vm.runInNewContext(code, ctx);

const parent = makeEl("div");
const container = makeEl("div");
parent.appendChild(container);
const gallery = makeEl("div");
let ended = 0;

ctx.requestProgress("task(abc)", container, gallery, () => { ended++; });

// 1. Synchronous t=0 visual state & zero immediate XHR calls
assert.strictEqual(requests.length, 0, "no XHR should fire synchronously at t=0");
const divProgress = parent.children[0];
assert.strictEqual(divProgress.className, "progressDiv");
const divInner = divProgress.children[0];
assert.strictEqual(divInner.className, "progress");
assert.strictEqual(divInner.style.width, "100%");
assert.strictEqual(divInner.style.background, "transparent");
assert.strictEqual(divInner.textContent, "Starting...");

// 2. Initial timers scheduled at 80ms (progress) and 250ms (live preview)
assert.strictEqual(timers.length, 2);
assert.strictEqual(timers[0].delay, 80);
assert.strictEqual(timers[1].delay, 250);

// 3. Fire t=80ms progress poll before Python registered task -> fast 120ms retry, keeps Starting...
nowMs = 1080;
const t0 = timers.shift();
t0.fn();
assert.strictEqual(requests.length, 1);
assert.strictEqual(requests[0].data.live_preview, false);
requests[0].xhr.respond(200, { active: false, queued: false, completed: false, progress: 0, eta: null, textinfo: null });
assert.strictEqual(divInner.style.width, "100%");
assert.strictEqual(divInner.style.background, "transparent");
assert.strictEqual(divInner.textContent, "Starting...");
const retryTimer = timers[timers.length - 1];
assert.strictEqual(retryTimer.delay, 120, "early pre-active poll should retry at 120ms");

// 4. Queued state shows Queued...
nowMs = 1200;
timers.pop().fn();
requests[1].xhr.respond(200, { active: false, queued: true, completed: false, progress: 0, eta: null, textinfo: null });
assert.strictEqual(divInner.textContent, "Queued...");
assert.strictEqual(divInner.style.width, "100%");
assert.strictEqual(divInner.style.background, "transparent");

// 5. Active progress > 0 restores progress bar width, background, %, ETA, and normal 500ms cadence
nowMs = 1320;
timers.pop().fn();
requests[2].xhr.respond(200, { active: true, queued: false, completed: false, progress: 0.4, eta: 12, textinfo: "Sampling" });
assert.strictEqual(divInner.style.width, "40%");
assert.strictEqual(divInner.style.background, "");
assert.strictEqual(divInner.textContent, "Sampling 40% ETA: 12s");
assert.strictEqual(timers[timers.length - 1].delay, 500, "active poll should use live_preview_refresh_period");

// 6. Completion cleans up
nowMs = 1820;
timers.pop().fn();
requests[3].xhr.respond(200, { active: false, queued: false, completed: true, progress: 1.0 });
assert.strictEqual(ended, 1);
"""


def _build_synthetic_qwen2d_sd(base_dim=8, z_dim=16, image_channels=3):
    import torch
    from modules_forge import qwen2d_vae

    torch.manual_seed(0)
    model = qwen2d_vae.Qwen2DVAE(base_dim=base_dim, z_dim=z_dim, image_channels=image_channels).eval()
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith(".gamma"):
            sd[k] = torch.ones_like(v, dtype=torch.float32)
        elif k.endswith(".bias"):
            sd[k] = torch.zeros_like(v, dtype=torch.float32)
        else:
            sd[k] = (torch.randn(v.shape, dtype=torch.float32) * 0.02)
    return sd


def run_checks():
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import comfy.model_management
    import comfy.supported_models
    from modules import processing, sd_models, sd_vae, shared
    from modules_forge import families, family_ui, model_index, qwen2d_vae, role_loader

    checks = {}

    # --- Task 1: Qwen2D VAE architecture, detection, indexing, family_ui, build_vae ---
    full_arch = qwen2d_vae.Qwen2DVAE(base_dim=96, z_dim=16, image_channels=3)
    full_keys = set(full_arch.state_dict().keys())
    conv_layers = [m for m in full_arch.modules() if isinstance(m, nn.Conv2d)]
    checks["Qwen2DVAE(base_dim=96, z_dim=16) defines all 186 state_dict keys with nn.Conv2d layers"] = (
        len(full_keys) == 186 and len(conv_layers) > 0
    )

    synth_sd = _build_synthetic_qwen2d_sd(base_dim=8, z_dim=16, image_channels=3)
    synth_header = {"__metadata__": {"format": "pt"}, **{k: {"shape": list(v.shape), "dtype": "F32"} for k, v in synth_sd.items()}}
    flux_like_header = {
        "decoder.conv_in.weight": {"shape": [512, 16, 3, 3], "dtype": "F32"},
        "post_quant_conv.weight": {"shape": [16, 16, 1, 1], "dtype": "F32"},
    }
    wan3d_like_header = {
        "decoder.conv_in.weight": {"shape": [384, 16, 3, 3, 3], "dtype": "F32"},
        "decoder.mid_block.attentions.0.to_qkv.weight": {"shape": [1152, 384, 1, 1, 1], "dtype": "F32"},
        "decoder.norm_out.gamma": {"shape": [96, 1, 1, 1], "dtype": "F32"},
        "post_quant_conv.weight": {"shape": [16, 16, 1, 1, 1], "dtype": "F32"},
    }
    checks["is_qwen2d_vae detects both state_dict and safetensors header and rejects Flux/3D VAEs"] = (
        qwen2d_vae.is_qwen2d_vae(synth_sd)
        and qwen2d_vae.is_qwen2d_vae(synth_header)
        and not qwen2d_vae.is_qwen2d_vae(flux_like_header)
        and not qwen2d_vae.is_qwen2d_vae(wan3d_like_header)
    )

    # Attention OOM fallback equivalence
    torch.manual_seed(1)
    q = torch.randn(2, 16, 4, 4)
    k = torch.randn(2, 16, 4, 4)
    v = torch.randn(2, 16, 4, 4)
    out_sdpa = qwen2d_vae._attention_vae_2d(q, k, v)
    with mock.patch.object(F, "scaled_dot_product_attention", side_effect=comfy.model_management.OOM_EXCEPTION("oom")):
        out_sliced = qwen2d_vae._attention_vae_2d(q, k, v)
    checks["Qwen2D attention OOM fallback to sliced attention matches SDPA output"] = (
        out_sdpa.shape == (2, 16, 4, 4)
        and torch.allclose(out_sdpa, out_sliced, atol=1e-5, rtol=1e-4)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        qwen_file = os.path.join(tmpdir, "Qwen2D-Anime-synth.safetensors")
        safetensors.torch.save_file(synth_sd, qwen_file)

        scan = model_index.scan(qwen_file)
        checks["model_index.scan classifies Qwen2D VAE with vae_branch == 'qwen2d'"] = (
            scan.get("role") == "vae" and scan.get("vae_branch") == "qwen2d"
        )

        sdxl_stub = types.SimpleNamespace(
            latent_channels=4,
            sd_checkpoint_info=types.SimpleNamespace(title="sdxl_dummy"),
        )
        flux_2d_stub = types.SimpleNamespace(
            latent_channels=16,
            sd_checkpoint_info=types.SimpleNamespace(title="flux_2d_dummy"),
        )
        checks["family_ui.vae_input returns (16, 5) for Qwen2D VAE and vae_fits rejects classic 2D models"] = (
            family_ui.vae_input(qwen_file) == (16, 5)
            and not family_ui.vae_fits(qwen_file, sdxl_stub)
            and not family_ui.vae_fits(qwen_file, flux_2d_stub)
        )

        by_cls = {c.__name__: families.describe(c) for c in comfy.supported_models.models}
        vae_anima = role_loader.load_vae(qwen_file, by_cls["Anima"])
        vae_qwen = role_loader.load_vae(qwen_file, by_cls["QwenImage"])
        flux_rejected = False
        try:
            role_loader.load_vae(qwen_file, by_cls["Flux"])
        except RuntimeError:
            flux_rejected = True
        checks["role_loader.load_vae accepts Qwen2D VAE for Anima and QwenImage and rejects Flux"] = (
            (vae_anima.latent_channels, vae_anima.latent_dim) == (16, 3)
            and (vae_qwen.latent_channels, vae_qwen.latent_dim) == (16, 3)
            and flux_rejected
        )

        dec_b2 = vae_anima.decode(torch.zeros(2, 16, 1, 4, 4))
        dec_t2 = vae_anima.decode(torch.zeros(1, 16, 2, 4, 4))
        enc_1 = vae_anima.encode(torch.full((1, 32, 32, 3), 0.5))
        enc_2 = vae_anima.encode(torch.full((2, 32, 32, 3), 0.25))
        cloned = vae_anima.clone()
        dec_clone = cloned.decode(torch.zeros(2, 16, 1, 4, 4))
        checks["Qwen2D build_vae decode/encode on 5D latents [2,16,1,4,4] and [1,16,2,4,4] + clone()"] = (
            tuple(dec_b2.shape) == (2, 1, 32, 32, 3)
            and tuple(dec_t2.shape) == (1, 2, 32, 32, 3)
            and not dec_b2.requires_grad
            and bool(torch.isfinite(dec_b2).all() and torch.isfinite(dec_t2).all())
            and float(dec_b2.min()) >= 0.0 and float(dec_b2.max()) <= 1.0
            and tuple(enc_1.shape) == (1, 16, 1, 4, 4)
            and tuple(enc_2.shape) == (1, 16, 2, 4, 4)
            and bool(torch.isfinite(enc_1).all() and torch.isfinite(enc_2).all())
            and torch.allclose(dec_b2, dec_clone)
            and getattr(cloned, "conv_out_channels", None) == 3
        )

        raw_4d_dec = vae_anima.first_stage_model.decode(torch.zeros(2, 16, 4, 4))
        raw_4d_enc = vae_anima.first_stage_model.encode(torch.zeros(2, 3, 32, 32))
        checks["Qwen2DVAE direct 4D encode and decode preserve 4D shape and [-1, 1] clamp"] = (
            tuple(raw_4d_dec.shape) == (2, 3, 32, 32)
            and tuple(raw_4d_enc.shape) == (2, 16, 4, 4)
            and float(raw_4d_dec.min()) >= -1.0 and float(raw_4d_dec.max()) <= 1.0
        )

    # --- Task 2: Reflective VAE padding option, detection, source tagging, swap/revert, infotext ---
    opt_info = shared.opts.data_labels["reflective_padding_vae_sd"]
    checks["reflective_padding_vae_sd defaults to Automatic with Automatic/Disabled/Enabled choices and onchange"] = (
        opt_info.default == "Automatic"
        and opt_info.component_args == {"choices": ["Automatic", "Disabled", "Enabled"]}
        and callable(opt_info.onchange)
        and opt_info.infotext == "reflective vae padding"
    )

    workflow_pad_json = json.dumps({
        "4": {
            "inputs": {"vae_name": "custom_vae.safetensors"},
            "class_type": "VAELoaderPad",
            "_meta": {"title": "Load VAE Conv Pad"},
        }
    })
    workflow_name_dict = {
        "1": {
            "inputs": {"vae_name": "Anzhc\\MS-LC-EQ-D-VR VAE Scaled B4.safetensors"},
            "class_type": "VAELoader",
        }
    }
    checks["is_reflective_padding_vae detects Anzhc filenames and metadata and rejects standard VAEs"] = (
        sd_vae.is_reflective_padding_vae(source_file="models/VAE/MS-LC-EQ-D-VR VAE B3.safetensors")
        and sd_vae.is_reflective_padding_vae(source_file="models/VAE/MS-LC-EQ-D-VR VAE B5.safetensors")
        and sd_vae.is_reflective_padding_vae(source_file="models/VAE/Pad EQB7 DecB2.safetensors")
        and sd_vae.is_reflective_padding_vae(source_file="models/VAE/Pad EQB7 Decoder-only-pass.safetensors")
        and sd_vae.is_reflective_padding_vae(source_file="models/VAE/neutral.safetensors", metadata={"prompt": workflow_pad_json})
        and sd_vae.is_reflective_padding_vae(source_file="models/VAE/neutral.safetensors", metadata={"prompt": workflow_name_dict})
        and sd_vae.is_reflective_padding_vae(source_file="models/VAE/neutral.safetensors", metadata={"note": "reflective_padding"})
        and not sd_vae.is_reflective_padding_vae(source_file="models/VAE/qwen_image_vae.safetensors", metadata={})
        and not sd_vae.is_reflective_padding_vae(source_file="models/reflective_folder/sdxl_vae.safetensors", metadata={})
    )

    class TinyFirstStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_pad = nn.Conv2d(4, 4, 3, padding=1)
            self.conv_1x1 = nn.Conv2d(4, 4, 1, padding=0)
            self.decoder = types.SimpleNamespace(conv_in=self.conv_pad)

    with tempfile.TemporaryDirectory() as tmpdir:
        base_ckpt = os.path.join(tmpdir, "base_sdxl.safetensors")
        refl_vae_path = os.path.join(tmpdir, "MS-LC-EQ-D-VR VAE B5.safetensors")
        std_vae_path = os.path.join(tmpdir, "sdxl_vae.safetensors")

        fs_init = TinyFirstStage()
        base_sd = {k: v.clone() for k, v in fs_init.state_dict().items()}
        refl_sd = {k: v.clone() + 0.1 for k, v in base_sd.items()}
        std_sd = {k: v.clone() + 0.2 for k, v in base_sd.items()}
        safetensors.torch.save_file(base_sd, base_ckpt)
        safetensors.torch.save_file(refl_sd, refl_vae_path, metadata={"prompt": workflow_pad_json})
        safetensors.torch.save_file(std_sd, std_vae_path)

        fs = TinyFirstStage()
        forge_vae = types.SimpleNamespace(first_stage_model=fs, patcher=None, device=torch.device("cpu"))
        sd_vae.tag_vae_source(forge_vae, source_file=base_ckpt, metadata={})

        ckpt_info = types.SimpleNamespace(
            filename=base_ckpt,
            name_for_extra="base_sdxl",
            title="base_sdxl",
            model_name="base_sdxl",
            shorthash="1234567890",
        )
        dummy_model = types.SimpleNamespace(
            sd_checkpoint_info=ckpt_info,
            sd_model_hash="1234567890",
            first_stage_model=fs,
            forge_objects=types.SimpleNamespace(vae=forge_vae),
            forge_objects_original=types.SimpleNamespace(vae=forge_vae),
            forge_objects_after_applying_lora=types.SimpleNamespace(vae=forge_vae),
            is_sdxl=True,
            is_sd3=False,
            is_sd2=False,
            is_sd1=False,
        )

        prev_data = dict(shared.opts.data)
        try:
            shared.opts.data["reflective_padding_vae_sd"] = "Automatic"
            sd_vae.apply_vae_reflective_padding(forge_vae)
            base_auto_ok = (fs.conv_pad.padding_mode == "zeros" and fs.conv_1x1.padding_mode == "zeros")

            # Load reflective VAE into existing first_stage in Automatic mode -> Conv2d becomes reflect
            sd_vae._load_vae_dict(dummy_model, refl_sd, source_file=refl_vae_path)
            refl_auto_ok = (
                fs.conv_pad.padding_mode == "reflect"
                and fs.conv_1x1.padding_mode == "zeros"
                and sd_vae.is_vae_reflective_padding_active(dummy_model)
            )

            # Switch from reflective VAE back to standard VAE in Automatic mode -> reverts to zeros!
            sd_vae._load_vae_dict(dummy_model, std_sd, source_file=std_vae_path)
            revert_auto_ok = (
                fs.conv_pad.padding_mode == "zeros"
                and not sd_vae.is_vae_reflective_padding_active(dummy_model)
            )

            # Settings onchange callback toggles live model immediately
            with mock.patch.object(sd_models.model_data, "sd_model", dummy_model):
                shared.opts.set("reflective_padding_vae_sd", "Enabled")
                forced_on_ok = (fs.conv_pad.padding_mode == "reflect" and sd_vae.is_vae_reflective_padding_active(dummy_model))

                # Re-load reflective VAE, then toggle Disabled -> forces zeros
                sd_vae._load_vae_dict(dummy_model, refl_sd, source_file=refl_vae_path)
                shared.opts.set("reflective_padding_vae_sd", "Disabled")
                forced_off_ok = (fs.conv_pad.padding_mode == "zeros" and not sd_vae.is_vae_reflective_padding_active(dummy_model))

                # Back to Automatic on reflective VAE -> re-enables reflect
                shared.opts.set("reflective_padding_vae_sd", "Automatic")
                back_to_auto_ok = (fs.conv_pad.padding_mode == "reflect" and sd_vae.is_vae_reflective_padding_active(dummy_model))

                # Infotext check when active vs inactive vs explicit extra_generation_params
                p = processing.StableDiffusionProcessingTxt2Img(
                    sd_model=dummy_model,
                    prompt="1girl",
                    negative_prompt="bad",
                    steps=20,
                    width=512,
                    height=512,
                )
                p.all_prompts = ["1girl"]
                p.all_negative_prompts = ["bad"]
                p.all_seeds = [42]
                p.all_subseeds = [43]
                info_active = processing.create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)

                sd_vae._load_vae_dict(dummy_model, std_sd, source_file=std_vae_path)
                info_inactive = processing.create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)
        finally:
            shared.opts.data.clear()
            shared.opts.data.update(prev_data)

        checks["apply_vae_reflective_padding handles Automatic/Enabled/Disabled and reverts to zeros on standard VAE swap"] = (
            base_auto_ok and refl_auto_ok and revert_auto_ok and forced_on_ok and forced_off_ok and back_to_auto_ok
        )
        checks["create_infotext records 'reflective vae padding: Enabled' iff reflective padding is active"] = (
            "reflective vae padding: Enabled" in info_active
            and "reflective vae padding" not in info_inactive
        )

    # --- Task 3: javascript/progressbar.js contract & VM behavioral check ---
    pbar_path = os.path.join(ROOT, "javascript", "progressbar.js")
    pbar_src = open(pbar_path, encoding="utf-8").read()
    contract_ok = (
        'divInner.textContent = "Starting..."' in pbar_src
        and "setTimeout(() => funProgress(id_task, 0), 80)" in pbar_src
        and "setTimeout(() => funLivePreview(id_task, 0), 250)" in pbar_src
        and '"Queued..."' in pbar_src
        and "Math.min(120," in pbar_src
    )
    node_bin = shutil.which("node")
    node_ok = True
    if node_bin:
        proc = subprocess.run([node_bin, "-e", NODE_PROGRESSBAR_HARNESS, pbar_path], capture_output=True, text=True)
        node_ok = proc.returncode == 0
        if not node_ok:
            print("Node progressbar harness failed:", proc.stdout, proc.stderr)
    checks["javascript/progressbar.js shows instant Starting..., delays initial poll, and fast-polls until active"] = (
        contract_ok and node_ok
    )

    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data, "--no-download-sd-model"]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_qwen2d_and_reflective_vae():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
