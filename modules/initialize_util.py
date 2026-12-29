import json
import os
import signal
import sys
import re

#import starlette
from modules.timer import startup_timer


def gradio_server_name():
    from modules.shared_cmd_options import cmd_opts

    if cmd_opts.server_name:
        return cmd_opts.server_name
    else:
        return "0.0.0.0" if cmd_opts.listen else None


def fix_torch_version():
    import torch

    # Truncate version number of nightly/local build of PyTorch to not cause exceptions with CodeFormer or Safetensors
    if ".dev" in torch.__version__ or "+git" in torch.__version__:
        torch.__long_version__ = torch.__version__
        torch.__version__ = re.search(r'[\d.]+[\d]', torch.__version__).group(0)

def fix_pytorch_lightning():
    # Checks if pytorch_lightning.utilities.distributed already exists in the sys.modules cache
    if 'pytorch_lightning.utilities.distributed' not in sys.modules:
        import pytorch_lightning
        # Lets the user know that the library was not found and then will set it to pytorch_lightning.utilities.rank_zero
        print("Pytorch_lightning.distributed not found, attempting pytorch_lightning.rank_zero")
        sys.modules["pytorch_lightning.utilities.distributed"] = pytorch_lightning.utilities.rank_zero

def fix_asyncio_event_loop_policy():
    """
        The default `asyncio` event loop policy only automatically creates
        event loops in the main threads. Other threads must create event
        loops explicitly or `asyncio.get_event_loop` (and therefore
        `.IOLoop.current`) will fail. Installing this policy allows event
        loops to be created automatically on any thread, matching the
        behavior of Tornado versions prior to 5.0 (or 5.0 on Python 2).
    """

    import asyncio

    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        # "Any thread" and "selector" should be orthogonal, but there's not a clean
        # interface for composing policies so pick the right base.
        _BasePolicy = asyncio.WindowsSelectorEventLoopPolicy  # type: ignore
    else:
        _BasePolicy = asyncio.DefaultEventLoopPolicy

    class AnyThreadEventLoopPolicy(_BasePolicy):  # type: ignore
        """Event loop policy that allows loop creation on any thread.
        Usage::

            asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())
        """

        def get_event_loop(self) -> asyncio.AbstractEventLoop:
            try:
                return super().get_event_loop()
            except (RuntimeError, AssertionError):
                # This was an AssertionError in python 3.4.2 (which ships with debian jessie)
                # and changed to a RuntimeError in 3.4.3.
                # "There is no current event loop in thread %r"
                loop = self.new_event_loop()
                self.set_event_loop(loop)
                return loop

    asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())


def restore_config_state_file():
    from modules import shared, config_states

    config_state_file = shared.opts.restore_config_state_file
    if config_state_file == "":
        return

    shared.opts.restore_config_state_file = ""
    shared.opts.save(shared.config_filename)

    if os.path.isfile(config_state_file):
        print(f"*** About to restore extension state from file: {config_state_file}")
        with open(config_state_file, "r", encoding="utf-8") as f:
            config_state = json.load(f)
            config_states.restore_extension_config(config_state)
        startup_timer.record("restore extension config")
    elif config_state_file:
        print(f"!!! Config state backup not found: {config_state_file}")


def validate_tls_options():
    from modules.shared_cmd_options import cmd_opts

    if not (cmd_opts.tls_keyfile and cmd_opts.tls_certfile):
        return

    try:
        if not os.path.exists(cmd_opts.tls_keyfile):
            print("Invalid path to TLS keyfile given")
        if not os.path.exists(cmd_opts.tls_certfile):
            print(f"Invalid path to TLS certfile: '{cmd_opts.tls_certfile}'")
    except TypeError:
        cmd_opts.tls_keyfile = cmd_opts.tls_certfile = None
        print("TLS setup invalid, running webui without TLS")
    else:
        print("Running with TLS")
    startup_timer.record("TLS")


def get_gradio_auth_creds():
    """
    Convert the gradio_auth and gradio_auth_path commandline arguments into
    an iterable of (username, password) tuples.
    """
    from modules.shared_cmd_options import cmd_opts

    def process_credential_line(s):
        s = s.strip()
        if not s:
            return None
        return tuple(s.split(':', 1))

    if cmd_opts.gradio_auth:
        for cred in cmd_opts.gradio_auth.split(','):
            cred = process_credential_line(cred)
            if cred:
                yield cred

    if cmd_opts.gradio_auth_path:
        with open(cmd_opts.gradio_auth_path, 'r', encoding="utf8") as file:
            for line in file.readlines():
                for cred in line.strip().split(','):
                    cred = process_credential_line(cred)
                    if cred:
                        yield cred


def dumpstacks():
    import threading
    import traceback

    id2name = {th.ident: th.name for th in threading.enumerate()}
    code = []
    for threadId, stack in sys._current_frames().items():
        code.append(f"\n# Thread: {id2name.get(threadId, '')}({threadId})")
        for filename, lineno, name, line in traceback.extract_stack(stack):
            code.append(f"""File: "{filename}", line {lineno}, in {name}""")
            if line:
                code.append("  " + line.strip())

    print("\n".join(code))


def configure_sigint_handler():
    # make the program just exit at ctrl+c without waiting for anything

    from modules import shared

    def sigint_handler(sig, frame):
        print(f'Interrupted with signal {sig} in {frame}')

        if shared.opts.dump_stacks_on_signal:
            dumpstacks()

        os._exit(0)

    if not os.environ.get("COVERAGE_RUN"):
        # Don't install the immediate-quit handler when running under coverage,
        # as then the coverage report won't be generated.
        signal.signal(signal.SIGINT, sigint_handler)


def print_event_handler(event_name):
    print(f"Event handler triggered: {event_name}")
    
def reload_model_for_text_encoder_change():
    """Special function to handle text encoder changes that forces model reload"""
    from modules import sd_models
    from modules_forge import role_loader
    model = sd_models.model_data.sd_model
    if model is None or role_loader.text_encoder_loaded(model):
        return
    if role_loader.is_incomplete_multi_te_selection(model):
        print("Notice: Waiting for the remaining Text Encoder file(s) before reloading the model")
        return
    print("Text encoder setting changed - forcing model reload to apply new text encoder")
    # Force model reload by clearing any cached state and reloading
    return sd_models.reload_model_weights(forced_reload=True)

def reload_loaded_model_weights():
    """Reload the active model when a load-time setting changes; no-op when no model is loaded."""
    from modules import sd_models
    if sd_models.model_data.sd_model is None:
        return None
    return sd_models.reload_model_weights(forced_reload=True)

def reload_loaded_vae_weights():
    """Reload the active model's VAE when the VAE setting changes; no-op when no model is loaded."""
    from modules import sd_models, sd_vae
    if sd_models.model_data.sd_model is None:
        return None
    return sd_vae.reload_vae_weights()

def reload_model_for_compile_change():
    """Reloads the active model once when torch.compile turns on and it was loaded without compile support, the next generation applies the rest"""
    from modules import sd_models
    from modules_forge import forge_loader, torch_compile
    model = sd_models.model_data.sd_model
    if model is None or not torch_compile.wanted(getattr(model, 'family', None), forge_loader.args) or torch_compile.capable(torch_compile.model_unet(model)):
        return
    print(f"Reloading {model.sd_checkpoint_info.title}: it was loaded without compile support, torch.compile is now on")
    return sd_models.reload_model_weights(forced_reload=True)

def reload_model_for_sdnq_change():
    """Reload the active model when an SDNQ weight quantization setting changes while SDNQ is active."""
    from modules import shared
    from modules_forge import sdnq_quant
    if (
        getattr(shared.opts, 'sd_unet_dtype', 'Automatic') != sdnq_quant.OPTION_NAME
        and getattr(shared.opts, 'sd_text_encoder_dtype', 'Automatic') != sdnq_quant.OPTION_NAME
    ):
        return None
    return reload_loaded_model_weights()

def reload_model_for_sdnq_attn_change():
    """Reload the active model when an SDNQ attention setting changes while SDNQ attention is active."""
    from modules import shared
    if getattr(shared.opts, 'attention_kernel', 'Automatic') != 'sdnq':
        return None
    return reload_loaded_model_weights()

def reload_model_for_te_shard_change():
    """Reload the active model when MultiGPU Text Encoder sharding settings change while >=2 GPUs are visible."""
    from modules import sd_models, shared
    from modules_forge import multigpu
    model = sd_models.model_data.sd_model
    if model is None or not multigpu.is_available():
        return None
    recorded = getattr(model, 'load_settings', None) or {}
    rec_te_shard = multigpu.normalize_te_shard_mode(recorded.get('multigpu_te_shard_mode', 'Off'))
    cur_te_shard = multigpu.normalize_te_shard_mode(getattr(shared.opts, 'multigpu_te_shard_mode', 'Off'))
    if rec_te_shard != cur_te_shard:
        return reload_loaded_model_weights()
    if cur_te_shard != "off":
        rec_devs = multigpu.normalize_shard_devices_option(recorded.get('multigpu_shard_devices', 'Auto (All GPUs)'))
        cur_devs = multigpu.normalize_shard_devices_option(getattr(shared.opts, 'multigpu_shard_devices', 'Auto (All GPUs)'))
        if rec_devs != cur_devs:
            return reload_loaded_model_weights()
        if cur_te_shard in ("tp", "auto"):
            rec_bal = multigpu.normalize_tp_balance_setting(recorded.get('multigpu_tp_balance', 'Auto (Proportional / Asymmetric)'))
            cur_bal = multigpu.normalize_tp_balance_setting(getattr(shared.opts, 'multigpu_tp_balance', 'Auto (Proportional / Asymmetric)'))
            if rec_bal != cur_bal:
                return reload_loaded_model_weights()
        if cur_te_shard in ("pp", "auto"):
            rec_res = multigpu.normalize_vram_pool_reserve_mb(recorded.get('multigpu_vram_pool_reserve_mb', 512))
            cur_res = multigpu.normalize_vram_pool_reserve_mb(getattr(shared.opts, 'multigpu_vram_pool_reserve_mb', 512))
            if rec_res != cur_res:
                return reload_loaded_model_weights()
        rec_offload = multigpu.normalize_cpu_offload_mode(recorded.get('multigpu_cpu_offload_mode', 'Auto (Overflow to CPU)'))
        cur_offload = multigpu.normalize_cpu_offload_mode(getattr(shared.opts, 'multigpu_cpu_offload_mode', 'Auto (Overflow to CPU)'))
        if rec_offload != cur_offload:
            return reload_loaded_model_weights()
        rec_cap = multigpu.normalize_max_vram_per_gpu_option(recorded.get('multigpu_max_vram_per_gpu_gb', ''))
        cur_cap = multigpu.normalize_max_vram_per_gpu_option(getattr(shared.opts, 'multigpu_max_vram_per_gpu_gb', ''))
        if rec_cap != cur_cap:
            return reload_loaded_model_weights()
    return None

def configure_opts_onchange():
    from modules import shared, sd_models, sd_vae, ui_tempdir, sd_hijack, script_callbacks
    from modules.call_queue import wrap_queued_call
    from modules_forge import main_thread, multigpu, sdnq_quant, unlocked_fp32_linear, vae_nan

    vae_nan.sync_disable_mmap()
    vae_nan.sync_upcast_attn()
    try:
        unlocked_fp32_linear.sync_from_opts()
    except Exception as exc:
        errors.display(exc, "initializing unlocked_fp32_linear")
    script_callbacks.on_app_started(lambda _demo, _app: unlocked_fp32_linear.on_app_started())

    def _unless_deferred(fn):
        def guarded():
            if sd_models.is_deferred_load_mode():
                return None
            return fn()
        return guarded

    def _on_checkpoint_load_mode_change():
        if sd_models.is_deferred_load_mode():
            return None
        skip_start = shared.cmd_opts.skip_load_model_at_start or getattr(shared.opts, 'skip_load_model_at_start', False)
        if sd_models.model_data.sd_model is not None or not skip_start:
            return sd_models.reload_model_weights_if_changed(reconcile=True)
        return None

    shared.opts.onchange("sd_model_checkpoint", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(sd_models.reload_model_weights))), call=False)
    shared.opts.onchange("sd_vae", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_loaded_vae_weights))), call=False)
    shared.opts.onchange("sd_vae_overrides_per_model_preferences", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_loaded_vae_weights))), call=False)
    shared.opts.onchange("sd_text_encoder", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_model_for_text_encoder_change))), call=False)
    shared.opts.onchange("sd_text_encoder_dtype", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_loaded_model_weights))), call=False)
    shared.opts.onchange("sd_vae_dtype", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(sd_vae.reload_vae_dtype))), call=False)
    shared.opts.onchange("disable_mmap_load_safetensors", lambda: vae_nan.sync_disable_mmap(), call=False)
    shared.opts.onchange("upcast_attn", lambda: vae_nan.sync_upcast_attn(), call=False)
    shared.opts.onchange("temp_dir", ui_tempdir.on_tmpdir_changed, call=False)
    try:
        ui_tempdir.on_tmpdir_changed()
    except OSError as exc:
        errors.display(exc, "initializing configured temp_dir")
    for _outdir_key in ui_tempdir.OUTPUT_AND_TEMP_DIR_OPTIONS:
        if _outdir_key != "temp_dir":
            shared.opts.onchange(_outdir_key, ui_tempdir.on_allowed_dirs_changed, call=False)
    shared.opts.onchange("gradio_theme", shared.reload_gradio_theme)
    # shared.opts.onchange("cross_attention_optimization", wrap_queued_call(lambda: sd_hijack.model_hijack.redo_hijack(shared.sd_model)), call=False)
    shared.opts.onchange("sd_unet_dtype", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_loaded_model_weights))), call=False)
    shared.opts.onchange("attention_kernel", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_loaded_model_weights))), call=False)
    for _sdnq_key in sdnq_quant.SETTINGS_KEYS:
        shared.opts.onchange(_sdnq_key, wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_model_for_sdnq_change))), call=False)
    for _sdnq_attn_key in ("sdnq_attn_dtype", "sdnq_attn_smooth_k", "sdnq_attn_hadamard"):
        shared.opts.onchange(_sdnq_attn_key, wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_model_for_sdnq_attn_change))), call=False)
    shared.opts.onchange("torch_compile", wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_model_for_compile_change))), call=False)
    def _on_primary_gpu_change():
        res = _unless_deferred(multigpu.on_primary_device_change)()
        unlocked_fp32_linear.sync_from_opts()
        return res

    shared.opts.onchange("sd_primary_gpu", wrap_queued_call(lambda: main_thread.run_and_wait_result(_on_primary_gpu_change)), call=False)
    for _u_key in ("unlocked_fp32_linear_mode", "unlocked_fp32_linear_dtypes", "unlocked_fp32_linear_min_speedup"):
        shared.opts.onchange(_u_key, wrap_queued_call(lambda: main_thread.run_and_wait_result(unlocked_fp32_linear.sync_from_opts)), call=False)
    shared.opts.onchange("sd_checkpoint_load_mode", wrap_queued_call(lambda: main_thread.run_and_wait_result(_on_checkpoint_load_mode_change)), call=False)
    for _k in ("sd_unet_device", "sd_text_encoder_device", "sd_vae_device"):
        shared.opts.onchange(_k, wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(multigpu.on_component_device_change))), call=False)
    for _te_shard_key in (
        "multigpu_te_shard_mode",
        "multigpu_shard_devices",
        "multigpu_tp_balance",
        "multigpu_vram_pool_reserve_mb",
        "multigpu_cpu_offload_mode",
        "multigpu_max_vram_per_gpu_gb",
    ):
        shared.opts.onchange(_te_shard_key, wrap_queued_call(lambda: main_thread.run_and_wait_result(_unless_deferred(reload_model_for_te_shard_change))), call=False)
    startup_timer.record("opts onchange")


_NO_GZIP_EXTS = (
    ".ply",
    ".splat",
    ".glb",
    ".gltf",
    ".stl",
    ".obj",
    ".mp4",
    ".mkv",
    ".flac",
    ".wav",
    ".mp3",
)


def _should_skip_gzip(scope):
    if scope.get("type") != "http":
        return False
    from urllib.parse import unquote

    path = unquote(scope.get("path") or "").lower()
    return path.endswith(_NO_GZIP_EXTS)


_INDEX_HTML_CACHE = {}
_GRADIO_ASSET_PERF_CACHE = {}
_CACHEABLE_INDEX_THEME_VALUES = frozenset({"dark", "light"})
_STRIP_INNER_ASSET_HEADERS = frozenset({
    b"if-none-match",
    b"if-modified-since",
    b"accept-encoding",
    b"range",
    b"if-range",
})
_NOT_MODIFIED_PASSTHROUGH_HEADERS = frozenset({
    b"cache-control",
    b"last-modified",
    b"expires",
    b"date",
})


def _normalize_cacheable_index_query(raw_qs):
    if not raw_qs:
        return b""
    from urllib.parse import parse_qsl

    try:
        qs_text = raw_qs.decode("ascii")
    except UnicodeDecodeError:
        return None
    pairs = parse_qsl(qs_text, keep_blank_values=True, strict_parsing=False)
    if len(pairs) != 1:
        return None
    key, val = pairs[0]
    if key == "__theme" and val in _CACHEABLE_INDEX_THEME_VALUES:
        return f"__theme={val}".encode("ascii")
    return None

_COVERED_VARY_HEADERS = frozenset({
    "accept-encoding",
    "host",
    "x-forwarded-proto",
    "x-forwarded-host",
    "x-gradio-server",
})
_UNCACHEABLE_CC_DIRECTIVES = frozenset({
    "no-store",
    "no-cache",
    "private",
    "must-revalidate",
})


def _inspect_index_response_headers(status, raw_hdrs):
    if status != 200:
        return False, (), ()
    ctypes = [hv for hk, hv in raw_hdrs if hk.lower() == b"content-type"]
    if not ctypes or not all(b"text/html" in ct.lower() for ct in ctypes):
        return False, (), ()
    vary_tokens = []
    vary_seen = set()
    for hk, hv in raw_hdrs:
        lhk = hk.lower()
        if lhk in (b"set-cookie", b"content-encoding"):
            return False, (), ()
        elif lhk == b"cache-control":
            for part in hv.decode("latin-1", errors="ignore").split(","):
                tok = part.strip().lower()
                if not tok:
                    continue
                name, sep, val = tok.partition("=")
                name = name.strip()
                if name in _UNCACHEABLE_CC_DIRECTIVES:
                    return False, (), ()
                if name in ("max-age", "s-maxage"):
                    v = val.strip().strip('"')
                    if not sep or not v.lstrip("-").isdigit() or int(v) <= 0:
                        return False, (), ()
        elif lhk == b"pragma":
            if "no-cache" in hv.decode("latin-1", errors="ignore").lower():
                return False, (), ()
        elif lhk == b"vary":
            for part in hv.decode("latin-1", errors="ignore").split(","):
                tok = part.strip()
                if not tok:
                    continue
                ltok = tok.lower()
                if tok == "*" or ltok not in _COVERED_VARY_HEADERS:
                    return False, (), ()
                if ltok not in vary_seen:
                    vary_seen.add(ltok)
                    vary_tokens.append(tok)
    base_hdrs = tuple(
        (hk, hv)
        for hk, hv in raw_hdrs
        if hk.lower() not in (b"content-length", b"content-encoding", b"vary")
    )
    return True, base_hdrs, tuple(vary_tokens)


def _dedupe_vary_in_message(message):
    if message.get("type") != "http.response.start":
        return
    raw_hdrs = message.get("headers")
    if not raw_hdrs:
        return
    vary_indices = [i for i, (hk, _) in enumerate(raw_hdrs) if hk.lower() == b"vary"]
    if not vary_indices:
        return
    seen = set()
    tokens = []
    changed = False
    for idx in vary_indices:
        raw_val = raw_hdrs[idx][1].decode("latin-1", errors="ignore")
        for part in raw_val.split(","):
            tok = part.strip()
            if not tok:
                continue
            ltok = tok.lower()
            if ltok in seen:
                changed = True
            else:
                seen.add(ltok)
                tokens.append(tok)
    if changed or len(vary_indices) > 1:
        merged = ", ".join(tokens).encode("latin-1")
        new_hdrs = []
        inserted = False
        for hk, hv in raw_hdrs:
            if hk.lower() == b"vary":
                if not inserted and tokens:
                    new_hdrs.append((hk, merged))
                    inserted = True
            else:
                new_hdrs.append((hk, hv))
        message["headers"] = new_hdrs


def setup_middleware(app):
    import gzip
    from starlette.middleware.gzip import GZipMiddleware

    class _CachedIndexHTMLMiddleware:
        """Cache uncompressed and pre-compressed GET / HTML responses for unauthenticated page loads."""

        def __init__(self, inner_app, fastapi_app=None):
            self.app = inner_app
            self.fastapi_app = fastapi_app

        async def __call__(self, scope, receive, send):
            if scope.get("type") != "http" or scope.get("method") != "GET":
                await self.app(scope, receive, send)
                return

            fapp = self.fastapi_app
            if fapp is not None and (
                getattr(fapp, "auth", None) is not None
                or getattr(fapp, "auth_dependency", None) is not None
            ):
                await self.app(scope, receive, send)
                return

            from modules import shared, ui_gradio_extensions

            demo = getattr(shared, "demo", None)
            if demo is None or getattr(demo, "config", None) is None:
                await self.app(scope, receive, send)
                return

            root_path = (scope.get("root_path") or getattr(fapp, "root_path", "") or "").rstrip("/")
            req_path = scope.get("path", "")
            if req_path not in ("/", f"{root_path}/"):
                await self.app(scope, receive, send)
                return

            norm_qs = _normalize_cacheable_index_query(scope.get("query_string") or b"")
            if norm_qs is None:
                await self.app(scope, receive, send)
                return

            dict_headers = {}
            for hk, hv in scope.get("headers") or ():
                lk = hk.lower()
                dict_headers[lk] = dict_headers[lk] + b", " + hv if lk in dict_headers else hv

            if b"authorization" in dict_headers or b"access-token" in dict_headers.get(b"cookie", b""):
                await self.app(scope, receive, send)
                return

            cache_key = (
                id(getattr(demo, "config", None)),
                bool(getattr(demo, "share", False)),
                ui_gradio_extensions.reload_generation,
                scope.get("root_path", ""),
                scope.get("scheme", "http"),
                dict_headers.get(b"host", b""),
                dict_headers.get(b"x-forwarded-proto", b""),
                dict_headers.get(b"x-forwarded-host", b""),
                dict_headers.get(b"x-gradio-server", b""),
                req_path,
                norm_qs,
            )

            wants_gzip = b"gzip" in dict_headers.get(b"accept-encoding", b"").lower()
            cached = _INDEX_HTML_CACHE.get(cache_key)
            if cached is not None:
                raw_body, identity_headers, gzip_body, gzip_headers = cached
                if wants_gzip and len(raw_body) >= 1000:
                    resp_headers = list(gzip_headers)
                    body_out = gzip_body
                else:
                    resp_headers = list(identity_headers)
                    body_out = raw_body
                await send({"type": "http.response.start", "status": 200, "headers": resp_headers})
                await send({"type": "http.response.body", "body": body_out, "more_body": False})
                return

            start_base_hdrs = None
            start_vary_tokens = ()
            chunks = []
            passthrough = False

            async def _capture_send(message):
                nonlocal start_base_hdrs, start_vary_tokens, passthrough
                if passthrough:
                    await send(message)
                    return
                mtype = message.get("type")
                if mtype == "http.response.start":
                    status = message.get("status", 0)
                    raw_hdrs = list(message.get("headers") or [])
                    cacheable, base_hdrs, vary_tokens = _inspect_index_response_headers(status, raw_hdrs)
                    if not cacheable:
                        passthrough = True
                        await send(message)
                        return
                    start_base_hdrs = base_hdrs
                    start_vary_tokens = vary_tokens
                elif mtype == "http.response.body":
                    chunks.append(message.get("body", b""))
                    if not message.get("more_body", False) and start_base_hdrs is not None:
                        raw_body = b"".join(chunks)
                        can_gzip = len(raw_body) >= 1000
                        vary_list = list(start_vary_tokens)
                        if can_gzip and not any(t.lower() == "accept-encoding" for t in vary_list):
                            vary_list.append("Accept-Encoding")
                        vary_hdr = ((b"vary", ", ".join(vary_list).encode("latin-1")),) if vary_list else ()
                        identity_headers = (
                            *start_base_hdrs,
                            *vary_hdr,
                            (b"content-length", str(len(raw_body)).encode("ascii")),
                        )
                        if can_gzip:
                            gzip_body = gzip.compress(raw_body, compresslevel=5)
                            gzip_headers = (
                                *start_base_hdrs,
                                (b"content-encoding", b"gzip"),
                                *vary_hdr,
                                (b"content-length", str(len(gzip_body)).encode("ascii")),
                            )
                        else:
                            gzip_body = b""
                            gzip_headers = identity_headers
                        if len(_INDEX_HTML_CACHE) >= 8:
                            _INDEX_HTML_CACHE.clear()
                        _INDEX_HTML_CACHE[cache_key] = (raw_body, identity_headers, gzip_body, gzip_headers)
                        if wants_gzip and can_gzip:
                            resp_headers = list(gzip_headers)
                            body_out = gzip_body
                        else:
                            resp_headers = list(identity_headers)
                            body_out = raw_body
                        await send({"type": "http.response.start", "status": 200, "headers": resp_headers})
                        await send({"type": "http.response.body", "body": body_out, "more_body": False})
                else:
                    await send(message)

            await self.app(scope, receive, _capture_send)

    class _GradioFrontendPerfMiddleware:
        """Patch and cache Gradio frontend Blocks/core JS assets in memory."""

        def __init__(self, inner_app):
            self.app = inner_app

        async def __call__(self, scope, receive, send):
            if scope.get("type") != "http" or scope.get("method") != "GET":
                await self.app(scope, receive, send)
                return

            from modules.gradio_frontend_perf import (
                etag_matches_if_none_match,
                make_patched_etag,
                match_gradio_perf_asset,
                patch_gradio_asset,
            )

            req_path = scope.get("path") or ""
            asset_kind = match_gradio_perf_asset(req_path)
            if asset_kind is None:
                await self.app(scope, receive, send)
                return

            dict_headers = {}
            for hk, hv in scope.get("headers") or ():
                lk = hk.lower()
                dict_headers[lk] = dict_headers[lk] + b", " + hv if lk in dict_headers else hv

            if_none_match = dict_headers.get(b"if-none-match", b"").decode("latin-1", errors="ignore")
            wants_gzip = b"gzip" in dict_headers.get(b"accept-encoding", b"").lower()
            cache_key = (scope.get("root_path", ""), req_path)

            cached = _GRADIO_ASSET_PERF_CACHE.get(cache_key)
            if cached is not None:
                raw_bytes, gzip_bytes, identity_headers, gzip_headers, patched_etag, not_mod_headers = cached
                if etag_matches_if_none_match(if_none_match, patched_etag):
                    await send({"type": "http.response.start", "status": 304, "headers": list(not_mod_headers)})
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                    return
                if wants_gzip and gzip_bytes:
                    await send({"type": "http.response.start", "status": 200, "headers": list(gzip_headers)})
                    await send({"type": "http.response.body", "body": gzip_bytes, "more_body": False})
                else:
                    await send({"type": "http.response.start", "status": 200, "headers": list(identity_headers)})
                    await send({"type": "http.response.body", "body": raw_bytes, "more_body": False})
                return

            inner_scope = dict(scope)
            inner_scope["headers"] = [
                (hk, hv)
                for hk, hv in (scope.get("headers") or ())
                if hk.lower() not in _STRIP_INNER_ASSET_HEADERS
            ]
            exts = scope.get("extensions")
            if exts and "http.response.pathsend" in exts:
                inner_exts = dict(exts)
                inner_exts.pop("http.response.pathsend", None)
                inner_scope["extensions"] = inner_exts

            start_message = None
            chunks = []
            passthrough = False

            async def _capture_send(message):
                nonlocal start_message, passthrough
                if passthrough:
                    await send(message)
                    return
                mtype = message.get("type")
                if mtype == "http.response.start":
                    status = message.get("status", 0)
                    raw_hdrs = list(message.get("headers") or [])
                    has_encoding = any(hk.lower() == b"content-encoding" for hk, _ in raw_hdrs)
                    if status != 200 or has_encoding:
                        passthrough = True
                        await send(message)
                        return
                    start_message = message
                elif mtype == "http.response.body":
                    chunks.append(message.get("body", b""))
                    if not message.get("more_body", False) and start_message is not None:
                        orig_hdrs = list(start_message.get("headers") or [])
                        orig_body = b"".join(chunks)
                        patched_body, patched = patch_gradio_asset(asset_kind, orig_body)
                        if not patched:
                            orig_etag = None
                            for hk, hv in orig_hdrs:
                                if hk.lower() == b"etag":
                                    orig_etag = hv.decode("latin-1", errors="ignore")
                                    break
                            if orig_etag and etag_matches_if_none_match(if_none_match, orig_etag):
                                fb_304_hdrs = [
                                    (hk, hv)
                                    for hk, hv in orig_hdrs
                                    if hk.lower() in (_NOT_MODIFIED_PASSTHROUGH_HEADERS | {b"etag", b"vary"})
                                ]
                                await send({"type": "http.response.start", "status": 304, "headers": fb_304_hdrs})
                                await send({"type": "http.response.body", "body": b"", "more_body": False})
                                return
                            await send(start_message)
                            await send({"type": "http.response.body", "body": orig_body, "more_body": False})
                            return

                        orig_etag = None
                        vary_tokens = []
                        vary_seen = set()
                        base_hdrs = []
                        for hk, hv in orig_hdrs:
                            lhk = hk.lower()
                            if lhk == b"etag":
                                orig_etag = hv.decode("latin-1", errors="ignore")
                            elif lhk in (b"content-length", b"content-encoding", b"cache-control"):
                                continue
                            elif lhk == b"vary":
                                for part in hv.decode("latin-1", errors="ignore").split(","):
                                    tok = part.strip()
                                    if tok and tok.lower() not in vary_seen:
                                        vary_seen.add(tok.lower())
                                        vary_tokens.append(tok)
                            else:
                                base_hdrs.append((hk, hv))

                        base_hdrs.append((b"cache-control", b"no-cache"))

                        patched_etag = make_patched_etag(orig_etag, patched_body)
                        patched_etag_bytes = patched_etag.encode("latin-1")
                        can_gzip = len(patched_body) >= 1000
                        if can_gzip and "accept-encoding" not in vary_seen:
                            vary_tokens.append("Accept-Encoding")
                        vary_hdr = ((b"vary", ", ".join(vary_tokens).encode("latin-1")),) if vary_tokens else ()
                        base_tuple = tuple(base_hdrs)

                        identity_headers = (
                            *base_tuple,
                            (b"etag", patched_etag_bytes),
                            *vary_hdr,
                            (b"content-length", str(len(patched_body)).encode("ascii")),
                        )
                        if can_gzip:
                            gzip_bytes = gzip.compress(patched_body, compresslevel=5)
                            gzip_headers = (
                                *base_tuple,
                                (b"etag", patched_etag_bytes),
                                (b"content-encoding", b"gzip"),
                                *vary_hdr,
                                (b"content-length", str(len(gzip_bytes)).encode("ascii")),
                            )
                        else:
                            gzip_bytes = b""
                            gzip_headers = identity_headers

                        not_mod_headers = (
                            *((hk, hv) for hk, hv in base_tuple if hk.lower() in _NOT_MODIFIED_PASSTHROUGH_HEADERS),
                            (b"etag", patched_etag_bytes),
                            *vary_hdr,
                        )

                        if len(_GRADIO_ASSET_PERF_CACHE) >= 16:
                            _GRADIO_ASSET_PERF_CACHE.clear()
                        _GRADIO_ASSET_PERF_CACHE[cache_key] = (
                            patched_body,
                            gzip_bytes,
                            identity_headers,
                            gzip_headers,
                            patched_etag,
                            not_mod_headers,
                        )

                        if etag_matches_if_none_match(if_none_match, patched_etag):
                            await send({"type": "http.response.start", "status": 304, "headers": list(not_mod_headers)})
                            await send({"type": "http.response.body", "body": b"", "more_body": False})
                            return
                        if wants_gzip and gzip_bytes:
                            await send({"type": "http.response.start", "status": 200, "headers": list(gzip_headers)})
                            await send({"type": "http.response.body", "body": gzip_bytes, "more_body": False})
                        else:
                            await send({"type": "http.response.start", "status": 200, "headers": list(identity_headers)})
                            await send({"type": "http.response.body", "body": patched_body, "more_body": False})
                elif mtype == "http.response.pathsend":
                    passthrough = True
                    if start_message is not None:
                        await send(start_message)
                    await send(message)
                else:
                    await send(message)

            await self.app(inner_scope, receive, _capture_send)

    class _MediaSafeGZipMiddleware(GZipMiddleware):
        """Bypass gzip for binary 3D/media assets so Content-Length stays exact."""

        async def __call__(self, scope, receive, send):
            if _should_skip_gzip(scope):
                await self.app(scope, receive, send)
                return

            async def _dedup_vary_send(message):
                _dedupe_vary_in_message(message)
                await send(message)

            await super().__call__(scope, receive, _dedup_vary_send)

    app.middleware_stack = None  # reset current middleware to allow modifying user provided list
    app.add_middleware(_GradioFrontendPerfMiddleware)
    app.add_middleware(_CachedIndexHTMLMiddleware, fastapi_app=app)
    app.add_middleware(_MediaSafeGZipMiddleware, minimum_size=1000, compresslevel=5)
    configure_cors_middleware(app)
    app.build_middleware_stack()  # rebuild middleware stack on-the-fly


def strip_gradio_cors(app):
    app.user_middleware = [
        x for x in app.user_middleware
        if x.cls.__name__ not in ('CORSMiddleware', 'CustomCORSMiddleware')
    ]


def configure_cors_middleware(app):
    from starlette.middleware.cors import CORSMiddleware
    from modules.shared_cmd_options import cmd_opts

    cors_options = {
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "allow_credentials": True,
    }
    if cmd_opts.cors_allow_origins:
        cors_options["allow_origins"] = cmd_opts.cors_allow_origins.split(',')
    if cmd_opts.cors_allow_origins_regex:
        cors_options["allow_origin_regex"] = cmd_opts.cors_allow_origins_regex
    app.add_middleware(CORSMiddleware, **cors_options)

