import importlib
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cheald_calculate_weight(m, step, max_steps, step_offset=2):
    # calculate_weight of cheald/sd-webui-loractl, loractl/lib/utils.py
    if isinstance(m, list):
        if m[1][-1] <= 1.0:
            if max_steps > 0:
                step = (step) / (max_steps - step_offset)
            else:
                step = 1.0
        else:
            step = step
        v = np.interp(step, m[1], m[0])
        return v
    else:
        return m


def neo_parse_schedule(syntax):
    # LoRAControl._parse_schedule of Forge Neo, extensions-builtin/sd_forge_lora_schedule/scripts/control.py:33
    return [tuple(map(float, chunk.split("@"))) for chunk in syntax.split(",")]


def neo_weight(schedule, t):
    # the loop of LoRAControl.adjust_lora of Forge Neo, extensions-builtin/sd_forge_lora_schedule/scripts/control.py:78-88
    if schedule[-1][1] <= t:
        w = schedule[-1][0]
    else:
        for i in range(len(schedule) - 1):
            w1, t1 = schedule[i]
            w2, t2 = schedule[i + 1]

            if t1 <= t < t2:
                ratio = (t - t1) / (t2 - t1)
                w = w1 + (w2 - w1) * ratio
                break
    return w


def parser_checks():
    from modules.extra_networks import ExtraNetworkParams, parse_prompt
    from modules_forge import lora_hooks

    def cheald(value):
        value = lora_hooks.parse_weight(value) if isinstance(value, str) else value
        return [list(value.ws), list(value.ts)] if isinstance(value, lora_hooks.StepCurve) else value

    def at(value, step, total):
        value = lora_hooks.parse_weight(value)
        return value.weight(step, total) if isinstance(value, lora_hooks.StepCurve) else value

    def weights(tag):
        return {k: cheald(v) for k, v in lora_hooks.resolve_weights(ExtraNetworkParams(tag.split(":"))).items()}

    def tag(text):
        return parse_prompt(text)[1]["lora"][0]

    def pass_weights(text, hr=False):
        te, unet = lora_hooks.pass_weights(tag(text), hr)
        return te, cheald(unet)

    checks = {}
    # test/tests.py of cheald/sd-webui-loractl
    checks["loractl vectors: sorted_positions, with ',' and ';'"] = (
        cheald("1") == 1.0
        and cheald("1@0,0.5@3,1@6") == [[1.0, 0.5, 1.0], [0.0, 3.0, 6.0]]
        and cheald("0.5@3,1@6,1@0") == [[1.0, 0.5, 1.0], [0.0, 3.0, 6.0]]
        and cheald("0.5@0,0.5@0.5,0@1") == [[0.5, 0.5, 0.0], [0.0, 0.5, 1.0]]
        and cheald("1@0;0.5@3;1@6") == [[1.0, 0.5, 1.0], [0.0, 3.0, 6.0]])
    checks["loractl vectors: calculate_weight of a bare weight, absolute steps and an implicit step 0"] = (
        [at("1.0", s, 30) for s in (0, 15, 30)] == [1.0, 1.0, 1.0]
        and [at("0.75@0;0.5@3;1@6", s, 30) for s in (0, 3, 6, 9)] == [0.75, 0.5, 1.0, 1.0]
        and [at("0.5@5,1.0@10", s, 30) for s in (0, 5, 8, 15)] == [0.5, 0.5, 0.8, 1.0])
    curve = [[0.5, 1.0], [0.0, 1.0]]
    checks["loractl vectors: params_to_weights, te cascades to unet and hires, unet=, hr=, hrte="] = (
        weights("loraname:1.0") == {"te": 1.0, "unet": 1.0, "hrte": 1.0, "hrunet": 1.0}
        and weights("loraname:0.5@0,1@1:hr=0.6") == {"te": curve, "unet": curve, "hrte": 0.6, "hrunet": 0.6}
        and weights("loraname:te=0.5@0,1@1") == {"te": curve, "unet": curve, "hrte": curve, "hrunet": curve}
        and weights("loraname:unet=0.5@0,1@1") == {"te": 1.0, "unet": curve, "hrte": 1.0, "hrunet": curve}
        and weights("loraname:unet=0.5@0,1@1:hrte=0.5") == {"te": 1.0, "unet": curve, "hrte": 0.5, "hrunet": curve}
        and weights("loraname:hr=0.6:hrte=0.5") == {"te": 1.0, "unet": 1.0, "hrte": 0.5, "hrunet": 0.6}
        and weights("loraname:0.8@0.15,0@0.3:hr=0") == {"te": [[0.8, 0.0], [0.15, 0.3]], "unet": [[0.8, 0.0], [0.15, 0.3]], "hrte": 0.0, "hrunet": 0.0})

    fractions = ("0@0,1@1", "1@0,0@1", "0@0,1@0.5", "0.2@0.3,1@0.6,0.4@0.9", "1~0;0~0.75")
    checks["fraction curves follow calculate_weight of loractl, x = step / (steps - 2), at every step of 4, 8, 20 and 30 steps"] = all(
        at(text, s, n) == cheald_calculate_weight(cheald(text), s, n) for text in fractions for n in (4, 8, 20, 30) for s in range(n))
    checks["0@0,1@1 at 8 steps: 0, 1/6, ..., 5/6, 1, 1"] = [at("0@0,1@1", s, 8) for s in range(8)] == [float(np.interp(s / 6, [0, 1], [0, 1])) for s in range(6)] + [1.0, 1.0]
    checks["'~' marks the step as '@', a last t above 1 makes every t an absolute step"] = (
        cheald("0~0,1~4") == cheald("0@0,1@4") == [[0.0, 1.0], [0.0, 4.0]]
        and [at("0~0,1~4", s, 8) for s in range(8)] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0]
        and [at("0@0.5,1@10", s, 30) for s in (0, 5, 10, 20)] == [0.0, float(np.interp(5, [0.5, 10], [0, 1])), 1.0, 1.0])

    neo_curves = ("[0@0,1@1]", "[1@0,0@1]", "[1@0,0@0.25]", "[0@0,0.5@0.5,1@1]", "[1@0, 0.2@0.6, 0.9@0.9]")
    checks["Forge Neo [w@t,...]: the loop of control.py with t = step / steps, at every step of 1, 8, 20 and 30 steps"] = all(
        math.isclose(at(text, s, n), neo_weight(neo_parse_schedule(text[1:-1].replace(" ", "")), s / n), rel_tol=0, abs_tol=1e-12)
        for text in neo_curves for n in (1, 8, 20, 30) for s in range(n))
    try:
        neo_weight(neo_parse_schedule("0.5@0.3,1@1"), 0.1)
        neo_raises = False
    except UnboundLocalError:
        neo_raises = True
    checks["a first point after t = 0 holds its weight before it, where Forge Neo raises and #199 used 0"] = (
        neo_raises and at("[0.5@0.3,1@1]", 0, 10) == 0.5 and at("0.5@0.3,1@1", 0, 10) == 0.5)
    checks["a point without @t takes t = 1 as in loractl, the points sort by t"] = cheald("1,0@0.5") == [[0.0, 1.0], [0.5, 1.0]] and cheald("[1@1,0@0]") == [[0.0, 1.0], [0.0, 1.0]]
    malformed = []
    for text in ("", "[]", "0@0@1", "0@0,a@1", "[0@0,1@1"):
        try:
            lora_hooks.parse_weight(text)
        except ValueError:
            malformed.append(text)
    checks["empty and malformed weights raise ValueError"] = len(malformed) == 5
    checks["the curves print in their syntax"] = (
        str(lora_hooks.parse_weight("0@0;1@1")) == "0@0,1@1" and str(lora_hooks.parse_weight("[0@0, 1@1]")) == "[0@0,1@1]"
        and str(lora_hooks.parse_weight("0.5~0.3,1")) == "0.5@0.3,1@1")

    steps = {text: lora_hooks.has_step_weights(tag(text)) for text in (
        "<lora:x:0.8>", "<lora:x:0.8:0.5>", "<lora:x:1:start=0.5>", "<lora:x:0.8:te=0.5:dyn=4>",
        "<lora:x:0@0,1@1>", "<lora:x:[0@0,1@1]>", "<lora:x:0.8:0@0,1@1>", "<lora:x:0.8:unet=0~0,1~4>", "<lora:x:0.8:hr=0.5>", "<lora:x:hrunet=0.5>")}
    checks["a tag takes the step schedules with @, ~ or [ in a weight or with hr=, hrte= or hrunet=, the A1111 tags do not"] = (
        [v for v in steps.values()] == [False] * 4 + [True] * 6)
    ramp, neo = [[0.0, 1.0], [0.0, 1.0]], lora_hooks.parse_weight("[0@0,1@1]")
    checks["te and unet of each pass: the text encoder takes w(0) of a curve, a constant curve is its number"] = (
        pass_weights("<lora:x:0.8:0.5>") == (0.8, 0.5)
        and pass_weights("<lora:x:0@0,1@1>") == (0.0, ramp)
        and lora_hooks.pass_weights(tag("<lora:x:[0@0,1@1]>")) == (0.0, neo)
        and pass_weights("<lora:x:0.8:[0@0,1@1]>") == (0.8, ramp)
        and pass_weights("<lora:x:1:unet=0@0,1@1>") == (1.0, ramp)
        and pass_weights("<lora:x:te=0.5@0,1@1>") == (0.5, [[0.5, 1.0], [0.0, 1.0]])
        and [pass_weights(x) for x in ("<lora:x:1@0,1@1>", "<lora:x:0.8@0,0.8@1>", "<lora:x:[1@0,1@1]>", "<lora:x:[0.8]>")] == [(1.0, 1.0), (0.8, 0.8), (1.0, 1.0), (0.8, 0.8)]
        and [pass_weights("<lora:x:1:hr=0@0,1@1>", hr) for hr in (False, True)] == [(1.0, 1.0), (0.0, ramp)]
        and [pass_weights("<lora:x:0.8:hr=0.5>", hr) for hr in (False, True)] == [(0.8, 0.8), (0.5, 0.5)]
        and pass_weights("<lora:x:unet=0@0,1@1:hrte=0.5>", True) == (0.5, ramp))
    return checks


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [sys.argv[0], "--always-cpu", "--skip-torch-cuda-test", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = parser_checks()
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_lora_schedule():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
