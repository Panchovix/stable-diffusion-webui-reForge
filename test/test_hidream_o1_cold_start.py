import os
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    import torch
    import comfy.ops
    from comfy.ldm.hidream_o1.conditioning import build_extra_conds
    from comfy.ldm.hidream_o1.model import HiDreamO1Transformer
    from comfy.text_encoders import hidream_o1 as te
    from modules_forge import native_pipeline

    class FP8Inputs(comfy.ops.disable_weight_init):
        # per tensor fp8 input scale without input_scale, as TensorCoreFP8Layout.quantize does on the GPU
        class Linear(comfy.ops.disable_weight_init.Linear):
            def forward(self, x):
                s = x.abs().amax().clamp_min(1e-12) / 448.0
                x = (x / s).to(torch.float8_e4m3fn).to(x.dtype) * s
                return torch.nn.functional.linear(x, self.weight, self.bias)

    def build():
        torch.manual_seed(0)
        m = HiDreamO1Transformer(dtype=torch.float32, device="cpu", operations=FP8Inputs,
                                 text_config_overrides=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                                            num_key_value_heads=2, head_dim=16, rope_dims=[4, 2, 2]),
                                 vision_config_overrides=dict(hidden_size=32, num_heads=2, intermediate_size=64, depth=1,
                                                              num_position_embeddings=16, deepstack_visual_indexes=()))
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        return m.eval()

    ids = [te.IM_START_ID, te.USER_ID, te.NEWLINE_ID, 32, 2518, 38835, 11259, 304, 7722, te.IM_END_ID, te.NEWLINE_ID,
           te.IM_START_ID, te.ASSISTANT_ID, te.NEWLINE_ID, te.BOI_TOKEN_ID, te.TMS_TOKEN_ID]
    noise = torch.randn((1, 3, 64, 64), generator=torch.Generator().manual_seed(12345))
    conds = build_extra_conds(torch.tensor([ids]), noise)

    def generation(m):
        x = noise.clone()
        with torch.no_grad():
            for s0, s1 in ((1.0, 0.5), (0.5, 0.0)):
                v = m(x, torch.tensor([s0 * 1000.0]), input_ids=conds["input_ids"], position_ids=conds["position_ids"],
                      vinput_mask=conds["vinput_mask"], ar_len=conds["ar_len"], transformer_options={})
                x = x + (s1 - s0) * v
        return x

    checks = {}
    m = build()
    unet = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=m))
    first = generation(m)
    warm = generation(m)
    checks["HiDream-O1: a second generation without cold_start reuses the K/V cache and changes the image (the bug of e5-f6-humo-hidream)"] = (
        not torch.equal(first, warm))
    native_pipeline.cold_start(unet)
    checks["HiDream-O1: cold_start empties the K/V cache"] = m._kv_cache_entries == [] and m._visual_cache is None
    checks["HiDream-O1: after cold_start the same prompt and seed give the same image bit for bit"] = torch.equal(first, generation(m))
    native_pipeline.cold_start(unet)
    checks["HiDream-O1: after cold_start the image equals the one of a freshly loaded model"] = torch.equal(generation(build()), generation(m))
    with torch.no_grad():
        m.language_model.layers[0].self_attn.k_proj.weight.add_(0.05)
    stale = generation(m)
    native_pipeline.cold_start(unet)
    checks["HiDream-O1: new weights with the same prompt (a LoRA) need cold_start, the cached K/V of the old weights change the image"] = (
        not torch.equal(stale, generation(m)))
    native_pipeline.cold_start(types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=torch.nn.Linear(1, 1))))
    native_pipeline.cold_start(types.SimpleNamespace(model=types.SimpleNamespace()))
    checks["cold_start does nothing on a model without a K/V cache"] = True
    return checks


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        checks = run_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_hidream_o1_cold_start():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
