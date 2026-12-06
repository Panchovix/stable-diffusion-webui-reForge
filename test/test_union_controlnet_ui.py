import importlib
import os
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_checks():
    cn_ext = os.path.join(ROOT, "extensions-builtin", "sd_forge_controlnet")
    pre_ext = os.path.join(ROOT, "extensions-builtin", "forge_legacy_preprocessors")
    for path in (pre_ext, cn_ext):
        if path not in sys.path:
            sys.path.insert(0, path)

    from lib_controlnet import external_code
    from lib_controlnet.controlnet_ui.controlnet_ui_group import ControlNetUiGroup

    calls = []
    change_handlers = []

    class FakeComponent:
        def __init__(self):
            self.handlers = []

        def change(self, fn=None, inputs=None, outputs=None, **kwargs):
            change_handlers.append((self, fn, inputs, outputs, kwargs))

    type_filter = FakeComponent()
    union_control_type = FakeComponent()

    group = ControlNetUiGroup.__new__(ControlNetUiGroup)
    group.is_img2img = False
    for key in external_code.ControlNetUnit.infotext_fields():
        setattr(group, key, FakeComponent())
    group.type_filter = type_filter
    group.union_control_type = union_control_type
    group.generated_image = types.SimpleNamespace(background=FakeComponent())
    group.use_preview_as_input = FakeComponent()
    group.model = FakeComponent()
    group.openpose_editor = types.SimpleNamespace(register_callbacks=lambda *a, **kw: calls.append("openpose"))
    group.preset_panel = types.SimpleNamespace(register_callbacks=lambda *a, **kw: calls.append("preset"))

    for method_name in (
        "register_refresh_all_models",
        "register_build_sliders",
        "register_shift_preview",
        "register_create_canvas",
        "register_clear_preview",
        "register_multi_images_upload",
    ):
        setattr(group, method_name, lambda m=method_name: calls.append(m))

    with mock.patch.object(group, "register_union_control_type", wraps=group.register_union_control_type) as spy:
        group.register_core_callbacks()

    checks = {}
    checks["register_core_callbacks invokes register_union_control_type"] = spy.call_count == 1
    checks["register_union_control_type wires type_filter.change to union_control_type"] = (
        len(change_handlers) == 1
        and change_handlers[0][0] is type_filter
        and change_handlers[0][2] == [type_filter]
        and change_handlers[0][3] == [union_control_type]
    )

    filter_fn = change_handlers[0][1]
    checks["type_filter updates union_control_type for Canny, Inpaint, and All"] = (
        filter_fn("Canny").get("value") == "Hard Edge"
        and filter_fn("Inpaint").get("value") == "Inpaint"
        and filter_fn("All").get("value") == "Unknown"
    )

    from lib_controlnet import global_state

    union_name = "controlnet++_union_sdxl_promax [abcd]"
    depth_name = "diffusers_xl_depth_full [1234]"
    fake_cn_names = ["None", union_name, depth_name]
    fake_pre = {"none": types.SimpleNamespace(model_filename_filters=[]), "depth_midas": types.SimpleNamespace(model_filename_filters=["depth"])}

    change_handlers.clear()
    group.advanced = FakeComponent()
    group.refresh_models = FakeComponent()
    group.prevent_next_n_module_update = 0
    ControlNetUiGroup.register_build_sliders(group)
    build_type_handler = [h for h in change_handlers if h[0] is type_filter][0]
    slider_filter_fn = build_type_handler[1]

    with mock.patch.object(global_state, "controlnet_names", fake_cn_names), \
            mock.patch.object(global_state, "fits_loaded_family", return_value=True), \
            mock.patch.object(global_state, "get_filtered_preprocessors", return_value=fake_pre), \
            mock.patch.object(global_state, "get_default_preprocessor", return_value="depth_midas"):
        filtered_depth = global_state.get_filtered_controlnet_names("Depth")
        _, _, _, sel_default = global_state.select_control_type("Depth")
        res_keep_union = slider_filter_fn("Depth", union_name)
        res_from_none = slider_filter_fn("Depth", "None")

    checks["get_filtered_controlnet_names('Depth') keeps union models while defaulting to non-union"] = (
        depth_name in filtered_depth
        and union_name in filtered_depth
        and sel_default == depth_name
    )
    checks["filter_selected preserves active union model and sets union_control_type on Depth"] = (
        build_type_handler[2] == [type_filter, group.model]
        and res_keep_union[1].get("value") == union_name
        and union_name in res_keep_union[1].get("choices", [])
        and res_from_none[1].get("value") == depth_name
        and filter_fn("Depth").get("value") == "Depth"
    )

    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"{'ok' if ok else 'FAIL'}  {name}")
    return len(failed)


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
        failed = run_checks()
    if failed:
        print("FAILED:", failed)
        return 1
    print("OK")
    return 0


def test_union_controlnet_ui():
    proc = subprocess.run([sys.executable, "-I", "-B", __file__], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


if __name__ == "__main__":
    sys.exit(main())
