# this scripts installs necessary requirements and launches main program in webui.py
import logging
import re
import subprocess
import os
import shutil
import sys
import sysconfig
import importlib.util
import importlib.metadata
import platform
import json
import shlex
import tempfile
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from typing import NamedTuple
from pathlib import Path
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from modules import cmd_args, errors
from modules.paths_internal import script_path, extensions_dir, extensions_builtin_dir, default_gradio_temp_dir
from modules.timer import startup_timer
from modules import logging_config
from modules_forge import forge_version
from modules_forge.config import always_disabled_extensions


args, _ = cmd_args.parser.parse_known_args()
logging_config.setup_logging(args.loglevel or getattr(args, "verbose", None))

python = sys.executable
git = os.environ.get('GIT', "git")
index_url = os.environ.get('INDEX_URL', "")
dir_repos = "repositories"

# Whether to default to printing command output
default_command_live = (os.environ.get('WEBUI_LAUNCH_LIVE_OUTPUT') == "1")
# Stream pip and extension installer progress by default so fresh installs do not look frozen (set WEBUI_LAUNCH_LIVE_OUTPUT=0 to silence)
default_pip_live = (os.environ.get('WEBUI_LAUNCH_LIVE_OUTPUT', "1") != "0")

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.setdefault('GRADIO_TEMP_DIR', default_gradio_temp_dir)


def check_python_version():
    major = sys.version_info.major
    minor = sys.version_info.minor
    micro = sys.version_info.micro

    if not (major == 3 and 11 <= minor <= 15):
        errors.print_error_explanation(f"""
INCOMPATIBLE PYTHON VERSION

This program is tested with 3.12 Python and supports 3.11 to 3.15, but you have {major}.{minor}.{micro}.
If you encounter an error with "RuntimeError: Couldn't install torch." message,
or any other error regarding unsuccessful package (library) installation,
please downgrade (or upgrade) to the latest version of 3.12 Python
and delete current Python and "venv" folder in WebUI's directory.

You can download 3.12 Python from here: https://www.python.org/downloads/

Use --skip-python-version-check to suppress this warning.
""")
    elif major == 3 and minor == 15:
        print(
            f"Note: Python {major}.{minor}.{micro} support is experimental. "
            "Until official cp315 wheels are published on PyPI, you currently need to compile "
            "3 libraries manually from source: kornia-rs, onnxruntime-gpu, and scikit-image "
            "(or install pre-release scikit-image==0.27.0rc1). "
            "See docs/advanced_install.md for details."
        )


@lru_cache()
def commit_hash():
    try:
        return subprocess.check_output([git, "-C", script_path, "rev-parse", "HEAD"], shell=False, encoding='utf8').strip()
    except Exception:
        return "<none>"


@lru_cache()
def git_tag_a1111():
    try:
        return subprocess.check_output([git, "-C", script_path, "describe", "--tags"], shell=False, encoding='utf8').strip()
    except Exception:
        try:

            changelog_md = os.path.join(script_path, "CHANGELOG.md")
            with open(changelog_md, "r", encoding="utf-8") as file:
                line = next((line.strip() for line in file if line.strip()), "<none>")
                line = line.replace("## ", "")
                return line
        except Exception:
            return "<none>"


def git_tag():
    tag_a1111 = git_tag_a1111()
    ver = forge_version.version
    if not tag_a1111 or tag_a1111 == "<none>" or " " in tag_a1111:
        return f"reforge-{ver}"
    if tag_a1111 == f"v{ver}" or tag_a1111.startswith(f"v{ver}-"):
        return f"reforge-{tag_a1111[1:]}"
    return f"reforge-{ver}-{tag_a1111}"


def run(command, desc=None, errdesc=None, custom_env=None, live: bool = default_command_live) -> str:
    if desc is not None:
        print(desc)

    run_kwargs = {
        "args": command,
        "shell": True,
        "env": os.environ if custom_env is None else custom_env,
        "encoding": 'utf8',
        "errors": 'ignore',
    }

    if not live:
        run_kwargs["stdout"] = run_kwargs["stderr"] = subprocess.PIPE

    result = subprocess.run(**run_kwargs)

    if result.returncode != 0:
        error_bits = [
            f"{errdesc or 'Error running command'}.",
            f"Command: {command}",
            f"Error code: {result.returncode}",
        ]
        if result.stdout:
            error_bits.append(f"stdout: {result.stdout}")
        if result.stderr:
            error_bits.append(f"stderr: {result.stderr}")
        raise RuntimeError("\n".join(error_bits))

    return (result.stdout or "")


def is_installed(package):
    try:
        dist = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            return False

        return spec is not None

    return dist is not None


def repo_dir(name):
    return os.path.join(script_path, dir_repos, name)


_UV_TRUE_VALUES = {"1", "true", "yes", "on"}
_UV_FALSE_VALUES = {"0", "false", "no", "off"}
_UV_SUPPORTED_SUBCOMMANDS = {"install", "uninstall", "list", "freeze"}
_SHELL_CONTROL_TOKENS = {"&&", "||", ";", "|"}


def _parse_bool_env(value):
    if value is None:
        return None
    norm = str(value).strip().lower()
    if not norm:
        return None
    if norm in _UV_TRUE_VALUES:
        return True
    if norm in _UV_FALSE_VALUES:
        return False
    return None


def _which_cmd(cmd, env=None):
    if env is None or "PATH" not in env or env.get("PATH") == os.environ.get("PATH"):
        return shutil.which(cmd)
    return shutil.which(cmd, path=env.get("PATH"))


def use_uv_enabled(env=None) -> bool:
    source_env = os.environ if env is None else env
    env_flag = _parse_bool_env(source_env.get("USE_UV"))
    if env_flag is not None:
        return env_flag
    return bool(getattr(args, "use_uv", False))


def find_uv(env=None) -> str | None:
    source_env = os.environ if env is None else env
    for key in ("UV_BIN", "UV"):
        override = (source_env.get(key) or "").strip()
        if override:
            if os.path.isfile(override) and (os.name == "nt" or os.access(override, os.X_OK)):
                return override
            return _which_cmd(override, env=env)
    return _which_cmd("uv", env=env)


def _split_pip_tokens(command: str, is_windows: bool | None = None) -> list[str] | None:
    if is_windows is None:
        is_windows = (os.name == "nt")
    try:
        raw_tokens = shlex.split(command, posix=not is_windows)
    except ValueError:
        return None
    if not is_windows:
        return raw_tokens
    tokens = []
    for tok in raw_tokens:
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
            tokens.append(tok[1:-1])
        else:
            tokens.append(tok)
    return tokens


def _quote_windows_token(tok: str) -> str:
    if tok and not any(ch in tok for ch in ' \t\n\r"&|<>^;%()!'):
        return tok
    escaped = subprocess.list2cmdline([tok])
    if not (len(escaped) >= 2 and escaped[0] == '"' and escaped[-1] == '"'):
        trailing_bs = len(escaped) - len(escaped.rstrip("\\"))
        escaped = f'"{escaped}{"\\" * trailing_bs}"'
    return escaped


def _join_shell_tokens(tokens: list[str], is_windows: bool | None = None) -> str:
    if is_windows is None:
        is_windows = (os.name == "nt")
    if not is_windows:
        return shlex.join(tokens)
    return " ".join(_quote_windows_token(tok) for tok in tokens)


def _merge_constraint_var(existing: str, extra: str) -> str:
    entries = []
    seen = set()
    for raw in (existing, extra):
        for item in (raw or "").split():
            if item and item not in seen:
                seen.add(item)
                entries.append(item)
    return " ".join(entries)


_TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")


@contextmanager
def _preserve_installed_torch(custom_env):
    """Constrain dependency installs to the user's current builds without importing torch."""
    pins = []
    for package in _TORCH_PACKAGES:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        if not version or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.!+_-]*", version):
            raise RuntimeError(f"Cannot protect {package}: invalid installed version {version!r}")
        # ==2.15.0 also matches 2.15.0+cu134. Keep even untagged builds exact.
        operator = "==" if "+" in version else "==="
        pins.append(f"{package}{operator}{version}")

    if not pins:
        yield custom_env
        return

    # Close before spawning pip/uv (Windows), and keep the file alive through pip fallback.
    with tempfile.TemporaryDirectory(prefix="reforge-torch-") as tmp:
        constraints = Path(tmp, "constraints.txt")
        constraints.write_text("\n".join(pins) + "\n", encoding="ascii")
        env = (os.environ if custom_env is None else custom_env).copy()
        uri = constraints.resolve().as_uri()
        for key in ("PIP_CONSTRAINT", "UV_CONSTRAINT"):
            env[key] = _merge_constraint_var(env.get(key, ""), uri)
        yield env


def _build_uv_env(custom_env=None) -> dict[str, str]:
    env = (os.environ if custom_env is None else custom_env).copy()
    pip_constraint = env.get("PIP_CONSTRAINT", "").strip()
    if pip_constraint:
        env["UV_CONSTRAINT"] = _merge_constraint_var(env.get("UV_CONSTRAINT", ""), pip_constraint)
    pip_extra_index = env.get("PIP_EXTRA_INDEX_URL", "").strip()
    if pip_extra_index and not env.get("UV_EXTRA_INDEX_URL", "").strip():
        env["UV_EXTRA_INDEX_URL"] = pip_extra_index
    return env


def translate_pip_to_uv(
    command: str,
    uv_bin: str,
    *,
    python_exe: str | None = None,
    index_url_override: str | None = None,
    env: dict[str, str] | None = None,
    append_index_url: bool = True,
    is_windows: bool | None = None,
) -> str | None:
    tokens = _split_pip_tokens(command, is_windows=is_windows)
    if not tokens:
        return None

    for tok in tokens:
        if tok in _SHELL_CONTROL_TOKENS or tok.startswith((">", "<", "1>", "2>")):
            return None

    subcommand = tokens[0]
    if subcommand not in _UV_SUPPORTED_SUBCOMMANDS:
        return None

    target_python = python if python_exe is None else python_exe
    effective_index_url = index_url if index_url_override is None else index_url_override
    effective_env = os.environ if env is None else env

    uv_args = []
    has_python = False
    has_index_url = False
    has_extra_index = False
    has_index_strategy = False
    has_constraints = False
    saw_double_dash = False

    for tok in tokens[1:]:
        if saw_double_dash:
            uv_args.append(tok)
            continue
        if tok == "--":
            saw_double_dash = True
            uv_args.append(tok)
            continue
        if tok in ("-p", "--python", "--system") or tok.startswith("--python="):
            has_python = True
        if subcommand == "install":
            if tok.startswith("-c") or tok.split("=", 1)[0] in ("--constraint", "--constraints"):
                has_constraints = True
            if tok == "--prefer-binary":
                continue
            if tok in ("-I", "--ignore-installed"):
                if "--reinstall" not in uv_args:
                    uv_args.append("--reinstall")
                continue
            if tok in ("-i", "--index-url", "--default-index") or tok.startswith(("--index-url=", "--default-index=")):
                has_index_url = True
            if tok == "--extra-index-url" or tok.startswith("--extra-index-url="):
                has_extra_index = True
            if tok == "--index-strategy" or tok.startswith("--index-strategy="):
                has_index_strategy = True
            uv_args.append(tok)
        elif subcommand == "uninstall":
            if tok in ("-y", "--yes"):
                continue
            uv_args.append(tok)
        else:
            uv_args.append(tok)

    cmd_tokens = [uv_bin, "pip", subcommand]
    if not has_python:
        cmd_tokens.extend(["--python", target_python])
    if subcommand == "install":
        # uv drops UV_CONSTRAINT when any -c is supplied on the command line.
        if has_constraints:
            for constraint in effective_env.get("UV_CONSTRAINT", "").split():
                cmd_tokens.extend(["-c", constraint])
        if append_index_url and effective_index_url and not has_index_url:
            cmd_tokens.extend(["--index-url", effective_index_url])
        env_extra_index = bool((effective_env.get("UV_EXTRA_INDEX_URL") or "").strip())
        env_index_strategy = bool((effective_env.get("UV_INDEX_STRATEGY") or "").strip())
        if (has_extra_index or env_extra_index) and not has_index_strategy and not env_index_strategy:
            cmd_tokens.extend(["--index-strategy", "unsafe-best-match"])
    cmd_tokens.extend(uv_args)

    return _join_shell_tokens(cmd_tokens, is_windows=is_windows)


def _run_pip_command(
    command,
    desc=None,
    errdesc=None,
    live=default_pip_live,
    custom_env=None,
    *,
    append_install_defaults=True,
    fallback_command=None,
):
    effective_env = os.environ if custom_env is None else custom_env
    if fallback_command is None:
        tokens = _split_pip_tokens(command)
        subcmd = tokens[0] if tokens else None
        if append_install_defaults and subcmd not in ("uninstall", "list", "freeze", "show", "check"):
            index_url_line = f' --index-url {index_url}' if index_url != '' else ''
            fallback_command = f'"{python}" -m pip {command} --prefer-binary{index_url_line}'
            # pip --isolated ignores PIP_CONSTRAINT, including after uv fallback.
            if tokens and "--isolated" in tokens and "install" in tokens:
                for constraint in effective_env.get("PIP_CONSTRAINT", "").split():
                    fallback_command += " " + _join_shell_tokens(["-c", constraint])
        else:
            fallback_command = f'"{python}" -m pip {command}'

    if use_uv_enabled(effective_env):
        uv_bin = find_uv(effective_env if custom_env is not None else None)
        if uv_bin is None:
            print(f"Warning: uv requested but not found on PATH; falling back to pip for {desc or command}")
        else:
            uv_env = _build_uv_env(custom_env)
            uv_command = translate_pip_to_uv(
                command,
                uv_bin,
                python_exe=python,
                index_url_override=index_url,
                env=uv_env,
                append_index_url=append_install_defaults,
            )
            if uv_command is not None:
                try:
                    return run(uv_command, desc=desc, errdesc=errdesc, custom_env=uv_env, live=live)
                except RuntimeError as exc:
                    print(f"Warning: uv pip failed ({exc}); falling back to pip for {desc or command}")
            else:
                print(f"Note: pip command not supported by uv pip; falling back to pip for {desc or command}")

    return run(fallback_command, desc=desc, errdesc=errdesc, custom_env=custom_env, live=live)


def _run_torch_command(torch_command, custom_env=None, live=default_pip_live):
    fallback_cmd = f'"{python}" -m {torch_command}'
    stripped = torch_command.strip()
    if stripped.startswith(("pip ", "pip\t")):
        pip_subcmd = stripped[3:].lstrip()
        return _run_pip_command(
            pip_subcmd,
            desc="Installing torch and torchvision",
            errdesc="Couldn't install torch",
            live=live,
            custom_env=custom_env,
            append_install_defaults=False,
            fallback_command=fallback_cmd,
        )
    return run(
        fallback_cmd,
        "Installing torch and torchvision",
        "Couldn't install torch",
        custom_env=custom_env,
        live=live,
    )


def run_pip(command, desc=None, live=default_pip_live, custom_env=None):
    if args.skip_install:
        return

    # Extension callbacks also call launch.run_pip outside install.py. The
    # launcher's explicit Torch selection uses _run_torch_command separately.
    tokens = _split_pip_tokens(command) or []
    subcommand = next((t for t in tokens if t in ("install", "uninstall")), None)
    if subcommand == "uninstall":
        # Uninstall commands do not consult constraints.
        for token in tokens[tokens.index("uninstall") + 1:]:
            name = re.match(r"[\w.-]+", token)
            if name and name[0].lower() in _TORCH_PACKAGES:
                raise RuntimeError(f"Cannot uninstall {name[0]} via launch.run_pip. Change the PyTorch build outside the extension installer.")
    guard = _preserve_installed_torch(custom_env) if subcommand == "install" else nullcontext(custom_env)
    with guard as env:
        return _run_pip_command(
            command,
            desc=f"Installing {desc}",
            errdesc=f"Couldn't install {desc}",
            live=live,
            custom_env=env,
            append_install_defaults=True,
        )


def run_python_check(code: str) -> tuple[bool, str]:
    result = subprocess.run([python, "-c", code], capture_output=True, text=True, errors="replace", shell=False)
    detail = ((result.stderr or "") or (result.stdout or "")).strip()
    return result.returncode == 0, detail


def check_run_python(code: str) -> bool:
    ok, _ = run_python_check(code)
    return ok


def _heal_python313_numpy():
    """Upgrade broken numpy<2 installations on Python >= 3.13 before importing torch."""
    if sys.version_info < (3, 13) or args.skip_install:
        return
    try:
        np_ver = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        return
    major_str = np_ver.split(".", 1)[0]
    if not (major_str.isdigit() and int(major_str) < 2):
        return
    is_py315 = sys.version_info >= (3, 15)
    target_numpy = "2.5.5" if is_py315 else "2.3.5"
    target_pillow = "13.0.0" if is_py315 else "11.3.0"
    min_pillow_major = 13 if is_py315 else 11
    packages = [f"numpy=={target_numpy}"]
    try:
        bm_ver = importlib.metadata.version("blendmodes")
        bm_major = bm_ver.split(".", 1)[0]
        if bm_major.isdigit() and int(bm_major) < 2025:
            packages.append("blendmodes==2025")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        pil_ver = importlib.metadata.version("Pillow")
        pil_major = pil_ver.split(".", 1)[0]
        if pil_major.isdigit() and int(pil_major) < min_pillow_major:
            packages.append(f"pillow=={target_pillow}")
    except importlib.metadata.PackageNotFoundError:
        pass
    run_pip(f"install {' '.join(packages)}", f"numpy {target_numpy} for Python >= 3.13")
    importlib.invalidate_caches()


def _installed_torch_version() -> str | None:
    try:
        return importlib.metadata.version("torch")
    except Exception:
        return None


def _parse_torch_version(torch_version: str | None) -> tuple[tuple[int, int] | None, str]:
    if not torch_version:
        return None, ""
    base, _, local = torch_version.partition("+")
    parts = base.split(".")
    if len(parts) < 2:
        return None, local.lower()
    major_m = re.match(r"(\d+)", parts[0])
    minor_m = re.match(r"(\d+)", parts[1])
    if not major_m or not minor_m:
        return None, local.lower()
    return (int(major_m.group(1)), int(minor_m.group(1))), local.lower()


def _is_free_threaded_python() -> bool:
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def _resolve_triton_windows_spec(
    torch_version: str | None,
    *,
    system: str | None = None,
    py_ver: tuple[int, ...] | None = None,
) -> str | None:
    eff_system = platform.system() if system is None else system
    if eff_system != "Windows":
        return None
    eff_py = tuple(sys.version_info[:2]) if py_ver is None else tuple(py_ver[:2])
    mm, local = _parse_torch_version(torch_version)
    if mm is None or local.startswith(("cpu", "xpu")):
        return None
    if mm == (2, 15) and (3, 11) <= eff_py <= (3, 15):
        return "triton-windows>=3.9.0,<3.10"
    if mm == (2, 14) and (3, 11) <= eff_py <= (3, 14):
        return "triton-windows>=3.8.0,<3.9"
    return None


def _ensure_triton_windows(torch_version: str | None = None):
    if platform.system() != "Windows" or args.skip_install or args.use_ipex or getattr(args, "always_cpu", False):
        return
    if "TRITON_WINDOWS_PACKAGE" in os.environ:
        override = os.environ["TRITON_WINDOWS_PACKAGE"].strip()
        if not override or _parse_bool_env(override) is False:
            return
        if not is_installed("triton") and not is_installed("triton-windows"):
            try:
                run_pip(f"install {override}", "triton-windows")
                importlib.invalidate_caches()
                startup_timer.record("install triton-windows")
            except Exception as exc:
                print(f"Warning: couldn't install triton-windows ({exc}); continuing without Triton.")
        return

    tv = _installed_torch_version() if torch_version is None else torch_version
    spec = _resolve_triton_windows_spec(tv)
    if spec is None:
        return

    upgrade_flag = ""
    try:
        installed_tw = importlib.metadata.version("triton-windows")
    except importlib.metadata.PackageNotFoundError:
        installed_tw = None

    if installed_tw is not None:
        try:
            import packaging.requirements
            import packaging.version

            req = packaging.requirements.Requirement(spec)
            if req.specifier.contains(packaging.version.parse(installed_tw), prereleases=True):
                return
            upgrade_flag = "-U "
        except Exception:
            return
    elif is_installed("triton"):
        return

    try:
        run_pip(f'install {upgrade_flag}"{spec}"', "triton-windows")
        importlib.invalidate_caches()
        startup_timer.record("install triton-windows")
    except Exception as exc:
        print(f"Warning: couldn't install triton-windows ({exc}); continuing without Triton.")


_SAGEATTENTION_WIN_POST6_BASE = (
    "https://github.com/woct0rdho/SageAttention/releases/download/v2.2.0-windows.post6"
)


def _resolve_sageattention_wheel(
    torch_version: str | None,
    *,
    system: str | None = None,
    machine: str | None = None,
    py_ver: tuple[int, ...] | None = None,
    free_threaded: bool | None = None,
) -> str | None:
    eff_system = platform.system() if system is None else system
    eff_machine = (platform.machine() if machine is None else machine).lower()
    eff_py = tuple(sys.version_info[:2]) if py_ver is None else tuple(py_ver[:2])
    eff_ft = _is_free_threaded_python() if free_threaded is None else free_threaded
    if eff_system != "Windows" or eff_machine not in ("amd64", "x86_64") or eff_ft or eff_py < (3, 10):
        return None
    mm, local = _parse_torch_version(torch_version)
    if mm is None or mm < (2, 10):
        return None
    if local.startswith("cu13"):
        return f"{_SAGEATTENTION_WIN_POST6_BASE}/sageattention-2.2.0%2Bcu130torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl"
    if local.startswith("cu12"):
        return f"{_SAGEATTENTION_WIN_POST6_BASE}/sageattention-2.2.0%2Bcu128torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl"
    return None


def _ensure_sageattention(torch_version: str | None = None):
    if not getattr(args, "use_sage_attention", False) or args.skip_install or is_installed("sageattention"):
        return
    if "SAGEATTENTION_PACKAGE" in os.environ:
        override = os.environ["SAGEATTENTION_PACKAGE"].strip()
        if not override or _parse_bool_env(override) is False:
            return
        try:
            run_pip(f"install --no-deps {override}", "sageattention")
            importlib.invalidate_caches()
            startup_timer.record("install sageattention")
        except Exception as exc:
            print(f"Warning: couldn't install sageattention ({exc}); falling back to default attention.")
        return

    tv = _installed_torch_version() if torch_version is None else torch_version
    wheel_url = _resolve_sageattention_wheel(tv)
    if wheel_url is None:
        print(
            f"Skipping sageattention auto-install: no default prebuilt wheel for {platform.system()}/{platform.machine()} "
            f"with torch {tv}. Set SAGEATTENTION_PACKAGE or install sageattention manually."
        )
        return
    try:
        run_pip(f'install --no-deps "{wheel_url}"', "sageattention")
        importlib.invalidate_caches()
        startup_timer.record("install sageattention")
    except Exception as exc:
        print(f"Warning: couldn't install sageattention ({exc}); falling back to default attention.")


_FLASH_ATTN_PREBUILD_BASE = (
    "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download"
)


def _resolve_flash_attn_wheel(
    torch_version: str | None,
    *,
    system: str | None = None,
    machine: str | None = None,
    py_ver: tuple[int, ...] | None = None,
    free_threaded: bool | None = None,
) -> str | None:
    eff_system = platform.system() if system is None else system
    eff_machine = (platform.machine() if machine is None else machine).lower()
    eff_py = tuple(sys.version_info[:2]) if py_ver is None else tuple(py_ver[:2])
    eff_ft = _is_free_threaded_python() if free_threaded is None else free_threaded
    if eff_ft or eff_machine not in ("amd64", "x86_64"):
        return None
    if not (eff_py[0] == 3 and 11 <= eff_py[1] <= 15):
        return None
    mm, local = _parse_torch_version(torch_version)
    if mm != (2, 15) or not local.startswith("cu134"):
        return None
    py_tag = f"cp{eff_py[0]}{eff_py[1]}"
    if eff_system == "Windows":
        return f"{_FLASH_ATTN_PREBUILD_BASE}/v1.6.1/flash_attn-2.8.3%2Bcu134torch2.15-{py_tag}-{py_tag}-win_amd64.whl"
    if eff_system == "Linux":
        return (
            f"{_FLASH_ATTN_PREBUILD_BASE}/v1.5.0/"
            f"flash_attn-2.8.3%2Bcu134torch2.15-{py_tag}-{py_tag}-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl"
        )
    return None


def _ensure_flash_attn(torch_version: str | None = None):
    if not getattr(args, "use_flash_attention", False) or args.skip_install or is_installed("flash_attn"):
        return
    if "FLASH_ATTN_PACKAGE" in os.environ:
        override = os.environ["FLASH_ATTN_PACKAGE"].strip()
        if not override or _parse_bool_env(override) is False:
            return
        run_pip(f"install --no-deps {override}", "flash_attn")
        importlib.invalidate_caches()
        startup_timer.record("install flash_attn")
        return

    tv = _installed_torch_version() if torch_version is None else torch_version
    wheel_url = _resolve_flash_attn_wheel(tv)
    if wheel_url is None:
        print(
            f"Skipping flash-attn auto-install: the default prebuilt wheels need torch 2.15+cu134 "
            f"on Windows/Linux x86_64 (Python 3.11-3.15), installed is {platform.system()}/{platform.machine()} "
            f"with torch {tv}. Set FLASH_ATTN_PACKAGE or install flash-attn manually."
        )
        return
    run_pip(f'install --no-deps "{wheel_url}"', "flash_attn")
    importlib.invalidate_caches()
    startup_timer.record("install flash_attn")


def git_fix_workspace(dir, name):
    run(f'"{git}" -C "{dir}" fetch --refetch --no-auto-gc', f"Fetching all contents for {name}", f"Couldn't fetch {name}", live=True)
    run(f'"{git}" -C "{dir}" gc --aggressive --prune=now', f"Pruning {name}", f"Couldn't prune {name}", live=True)
    return


def run_git(dir, name, command, desc=None, errdesc=None, custom_env=None, live: bool = default_command_live, autofix=True):
    try:
        return run(f'"{git}" -C "{dir}" {command}', desc=desc, errdesc=errdesc, custom_env=custom_env, live=live)
    except RuntimeError:
        if not autofix:
            raise

    print(f"{errdesc}, attempting autofix...")
    git_fix_workspace(dir, name)

    return run(f'"{git}" -C "{dir}" {command}', desc=desc, errdesc=errdesc, custom_env=custom_env, live=live)


def git_clone(url, dir, name, commithash=None):
    # TODO clone into temporary dir and move if successful

    if os.path.exists(dir):
        if commithash is None:
            return

        current_hash = run_git(dir, name, 'rev-parse HEAD', None, f"Couldn't determine {name}'s hash: {commithash}", live=False).strip()
        if current_hash == commithash:
            return

        if run_git(dir, name, 'config --get remote.origin.url', None, f"Couldn't determine {name}'s origin URL", live=False).strip() != url:
            run_git(dir, name, f'remote set-url origin "{url}"', None, f"Failed to set {name}'s origin URL", live=False)

        run_git(dir, name, 'fetch', f"Fetching updates for {name}...", f"Couldn't fetch {name}", autofix=False)

        run_git(dir, name, f'checkout {commithash}', f"Checking out commit for {name} with hash: {commithash}...", f"Couldn't checkout commit {commithash} for {name}", live=True)

        return

    try:
        run(f'"{git}" clone --config core.filemode=false "{url}" "{dir}"', f"Cloning {name} into {dir}...", f"Couldn't clone {name}", live=True)
    except RuntimeError:
        shutil.rmtree(dir, ignore_errors=True)
        raise

    if commithash is not None:
        run(f'"{git}" -C "{dir}" checkout {commithash}', None, "Couldn't checkout {name}'s hash: {commithash}")


def git_pull_recursive(dir):
    for subdir, _, _ in os.walk(dir):
        if os.path.exists(os.path.join(subdir, '.git')):
            try:
                output = subprocess.check_output([git, '-C', subdir, 'pull', '--autostash'])
                print(f"Pulled changes for repository in '{subdir}':\n{output.decode('utf-8').strip()}\n")
            except subprocess.CalledProcessError as e:
                print(f"Couldn't perform 'git pull' on repository in '{subdir}':\n{e.output.decode('utf-8').strip()}\n")


def version_check(commit):
    try:
        import requests
        commits = requests.get('https://api.github.com/repos/Panchovix/stable-diffusion-webui-reForge/branches/main').json()
        if commit != "<none>" and commits['commit']['sha'] != commit:
            print("--------------------------------------------------------")
            print("| You are not up to date with the most recent release. |")
            print("| Consider running `git pull` to update.               |")
            print("--------------------------------------------------------")
        elif commits['commit']['sha'] == commit:
            print("You are up to date with the most recent release.")
        else:
            print("Not a git clone, can't perform version check.")
    except Exception as e:
        print("version check failed", e)


def run_extension_installer(extension_dir):
    path_installer = os.path.join(extension_dir, "install.py")
    if not os.path.isfile(path_installer):
        return

    try:
        env = os.environ.copy()
        env['PYTHONPATH'] = f"{script_path}{os.pathsep}{env.get('PYTHONPATH', '')}"
        requirements_file = os.environ.get('REQS_FILE', "requirements_versions.txt")
        if not os.path.isfile(requirements_file):
            requirements_file = os.path.join(script_path, requirements_file)
        if os.path.isfile(requirements_file):
            # pip and uv split PIP_CONSTRAINT / UV_CONSTRAINT on whitespace, so pass the path as a file URI
            req_uri = Path(requirements_file).resolve().as_uri()
            env['PIP_CONSTRAINT'] = _merge_constraint_var(env.get('PIP_CONSTRAINT', ''), req_uri)
            env['UV_CONSTRAINT'] = _merge_constraint_var(env.get('UV_CONSTRAINT', ''), req_uri)
        if use_uv_enabled() and not env.get('USE_UV', '').strip():
            env['USE_UV'] = '1'

        # Cover installers that spawn pip or uv directly instead of using launch.run_pip.
        with _preserve_installed_torch(env) as installer_env:
            stdout = run(f'"{python}" "{path_installer}"', errdesc=f"Error running install.py for extension {extension_dir}", custom_env=installer_env, live=default_pip_live).strip()
        if stdout:
            print(stdout)
    except Exception as e:
        errors.report(str(e))


def list_extensions(settings_file):
    settings = {}

    try:
        with open(settings_file, "r", encoding="utf8") as file:
            settings = json.load(file)
    except FileNotFoundError:
        pass
    except Exception:
        errors.report(f'\nCould not load settings\nThe config file "{settings_file}" is likely corrupted\nIt has been moved to the "tmp/config.json"\nReverting config to default\n\n''', exc_info=True)
        os.replace(settings_file, os.path.join(script_path, "tmp", "config.json"))

    disabled_extensions = set(settings.get('disabled_extensions', []) + always_disabled_extensions)
    disable_all_extensions = settings.get('disable_all_extensions', 'none')

    if disable_all_extensions != 'none' or args.disable_extra_extensions or args.disable_all_extensions or not os.path.isdir(extensions_dir):
        return []

    return [x for x in os.listdir(extensions_dir) if x not in disabled_extensions and os.path.isdir(os.path.join(extensions_dir, x))]


def list_extensions_builtin(settings_file):
    settings = {}

    try:
        with open(settings_file, "r", encoding="utf8") as file:
            settings = json.load(file)
    except FileNotFoundError:
        pass
    except Exception:
        errors.report(f'\nCould not load settings\nThe config file "{settings_file}" is likely corrupted\nIt has been moved to the "tmp/config.json"\nReverting config to default\n\n''', exc_info=True)
        os.replace(settings_file, os.path.join(script_path, "tmp", "config.json"))

    disabled_extensions = set(settings.get('disabled_extensions', []))
    disable_all_extensions = settings.get('disable_all_extensions', 'none')

    if disable_all_extensions != 'none' or args.disable_extra_extensions or args.disable_all_extensions or not os.path.isdir(extensions_builtin_dir):
        return []

    return [x for x in os.listdir(extensions_builtin_dir) if x not in disabled_extensions and os.path.isdir(os.path.join(extensions_builtin_dir, x))]


def run_extensions_installers(settings_file):
    with startup_timer.subcategory("run extensions installers"):
        for dirname_extension in list_extensions(settings_file):
            logging.debug(f"Installing {dirname_extension}")

            path = os.path.join(extensions_dir, dirname_extension)

            if os.path.isdir(path):
                run_extension_installer(path)
                startup_timer.record(dirname_extension)

    if not os.path.isdir(extensions_builtin_dir):
        return

    with startup_timer.subcategory("run extensions_builtin installers"):
        for dirname_extension in list_extensions_builtin(settings_file):
            logging.debug(f"Installing {dirname_extension}")

            path = os.path.join(extensions_builtin_dir, dirname_extension)

            if os.path.isdir(path):
                run_extension_installer(path)
                startup_timer.record(dirname_extension)

    return


re_requirement = re.compile(r"\s*([-_a-zA-Z0-9]+)\s*(?:==\s*([-+_.a-zA-Z0-9]+))?\s*")


def requirements_met(requirements_file):
    """
    Parse a requirements.txt file using packaging.requirements.Requirement to determine
    if all applicable requirements are already installed and satisfy their specifiers.
    """

    import importlib.metadata
    import packaging.requirements
    import packaging.version

    with open(requirements_file, "r", encoding="utf8") as file:
        for raw_line in file:
            line = raw_line.partition("#")[0].strip()
            if not line:
                continue
            if line.startswith("-"):
                return False

            try:
                req = packaging.requirements.Requirement(line)
            except Exception:
                return False

            if req.marker is not None and not req.marker.evaluate():
                continue

            try:
                version_installed = importlib.metadata.version(req.name)
            except Exception:
                return False

            if req.specifier:
                try:
                    parsed_installed = packaging.version.parse(version_installed)
                except Exception:
                    return False
                if not req.specifier.contains(parsed_installed, prereleases=True):
                    return False

    return True

def get_cuda_comp_cap():
    """
    Returns float of CUDA Compute Capability using nvidia-smi
    Returns 0.0 on error
    CUDA Compute Capability
    ref https://developer.nvidia.com/cuda-gpus
    ref https://en.wikipedia.org/wiki/CUDA
    Blackwell consumer GPUs should return 12.0 data-center GPUs should return 10.0
    """
    try:
        return max(map(float, subprocess.check_output(['nvidia-smi', '--query-gpu=compute_cap', '--format=noheader,csv'], text=True, timeout=30).splitlines()))
    except Exception as _:
        return 0.0

def needs_legacy_torch():
    """True when every NVIDIA GPU is older than Turing: CUDA 13 wheels have no kernels for them."""
    if 'TORCH_COMMAND' in os.environ or 'TORCH_INDEX_URL' in os.environ or args.use_ipex:
        return False
    return 0 < get_cuda_comp_cap() < 7.5

def prepare_environment():
    torch_index_url = os.environ.get('TORCH_INDEX_URL', "https://download.pytorch.org/whl/cu134")
    torch_command = os.environ.get('TORCH_COMMAND', f"pip install torch==2.15.0 torchvision==0.29.2 --extra-index-url {torch_index_url}")
    if args.use_ipex:
        torch_index_url = os.environ.get('TORCH_INDEX_URL', "https://download.pytorch.org/whl/xpu")
        torch_command = os.environ.get('TORCH_COMMAND', f"pip install torch==2.15.0 torchvision==0.29.1 --index-url {torch_index_url}")
    requirements_file = os.environ.get('REQS_FILE', "requirements_versions.txt")
    if not os.path.isfile(requirements_file):
        requirements_file = os.path.join(script_path, requirements_file)
    requirements_file_for_npu = os.environ.get('REQS_FILE_FOR_NPU', "requirements_npu.txt")
    constraint_env = None
    if os.path.isfile(requirements_file):
        constraint_env = os.environ.copy()
        # pip and uv split PIP_CONSTRAINT / UV_CONSTRAINT on whitespace, so pass the path as a file URI
        req_uri = Path(requirements_file).resolve().as_uri()
        constraint_env['PIP_CONSTRAINT'] = _merge_constraint_var(constraint_env.get('PIP_CONSTRAINT', ''), req_uri)
        constraint_env['UV_CONSTRAINT'] = _merge_constraint_var(constraint_env.get('UV_CONSTRAINT', ''), req_uri)

    xformers_package = os.environ.get('XFORMERS_PACKAGE', '--index-url https://download.pytorch.org/whl/cu134 xformers==0.0.36 mslk==1.4.0')
    clip_package = os.environ.get('CLIP_PACKAGE', "https://github.com/openai/CLIP/archive/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6.zip")
    openclip_package = os.environ.get('OPENCLIP_PACKAGE', "open-clip-torch==2.30.0")

    try:
        # the existence of this file is a signal to webui.sh/bat that webui needs to be restarted when it stops execution
        os.remove(os.path.join(script_path, "tmp", "restart"))
        os.environ.setdefault('SD_WEBUI_RESTARTING', '1')
    except OSError:
        pass

    if not args.skip_python_version_check:
        check_python_version()

    startup_timer.record("checks")

    commit = commit_hash()
    tag = git_tag()
    startup_timer.record("git version info")

    print(f"Python {sys.version}")
    print(f"Version: {tag}")
    print(f"Commit hash: {commit}")
    if use_uv_enabled():
        uv_bin = find_uv()
        if uv_bin:
            print(f"Package installer: uv ({uv_bin})")
        else:
            print("Warning: uv requested (USE_UV/--use-uv) but not found on PATH; falling back to pip")

    if args.reinstall_torch or not is_installed("torch") or not is_installed("torchvision"):
        if needs_legacy_torch():
            print("GPU older than Turing detected: installing torch 2.14.1 (cu126), the last build that supports it")
            torch_command = "pip install torch==2.14.1 torchvision==0.29.1 --extra-index-url https://download.pytorch.org/whl/cu126"
        torch_env = constraint_env if 'TORCH_COMMAND' not in os.environ else None
        _run_torch_command(torch_command, custom_env=torch_env, live=default_pip_live)
        importlib.invalidate_caches()
        startup_timer.record("install torch")

    _heal_python313_numpy()

    gpu_check = "import torch; assert torch.xpu.is_available()" if args.use_ipex else "import torch; assert torch.cuda.is_available()"
    if not args.skip_torch_cuda_test:
        gpu_ok, gpu_err = run_python_check(gpu_check)
        if not gpu_ok:
            if gpu_err:
                print(gpu_err, file=sys.stderr)
            msg = (
                'Torch is not able to use GPU; '
                'add --skip-torch-cuda-test to COMMANDLINE_ARGS variable to disable this check'
            )
            if gpu_err:
                msg = f"{msg}\n{gpu_err}"
            raise RuntimeError(msg)
    startup_timer.record("torch GPU test")

    # Ensure build dependencies are installed before any package that might need them
    def ensure_build_dependencies():
        need_wheel = not is_installed("wheel")
        # <81 because pytorch_lightning 1.9.4 and modules/images.py still import pkg_resources
        try:
            setuptools_version = tuple(int(part) for part in importlib.metadata.version("setuptools").split(".")[:3])
            setuptools_ok = setuptools_version < (81,)
        except Exception:
            setuptools_ok = False
        if need_wheel and not setuptools_ok:
            run_pip('install wheel "setuptools<81"', "wheel and setuptools", custom_env=constraint_env)
        elif need_wheel:
            run_pip("install wheel", "wheel", custom_env=constraint_env)
        elif not setuptools_ok:
            run_pip('install "setuptools<81"', "setuptools", custom_env=constraint_env)
    # Install build dependencies early
    ensure_build_dependencies()

    if not is_installed("clip"):
        run_pip(f"install --no-build-isolation {clip_package}", "clip", custom_env=constraint_env)
        startup_timer.record("install clip")

    if 'OPENCLIP_PACKAGE' in os.environ and not is_installed("open_clip"):
        run_pip(f"install {openclip_package}", "open_clip")
        startup_timer.record("install open_clip")

    installed_torch = _installed_torch_version()

    if (not is_installed("xformers") or args.reinstall_xformers) and args.xformers:
        if 'XFORMERS_PACKAGE' not in os.environ and not (installed_torch or "").startswith("2.15."):
            print(f"Skipping xformers: the default package needs torch 2.15, installed torch is {installed_torch}. Set XFORMERS_PACKAGE to install a matching build.")
        else:
            run_pip(f"install -U -I --no-deps {xformers_package}", "xformers")
            startup_timer.record("install xformers")

    _ensure_triton_windows(installed_torch)
    _ensure_sageattention(installed_torch)
    _ensure_flash_attn(installed_torch)

    if not is_installed("ngrok") and args.ngrok:
        run_pip("install ngrok", "ngrok")
        startup_timer.record("install ngrok")

    if not os.path.isfile(requirements_file):
        requirements_file = os.path.join(script_path, requirements_file)

    if sys.version_info >= (3, 13) and platform.system() != "Windows":
        os.environ.setdefault('CFLAGS', '-Wno-error=incompatible-pointer-types')

    if not args.skip_install:
        try:
            legacy_rs_dist = importlib.metadata.distribution("gradio_rangeslider")
        except importlib.metadata.PackageNotFoundError:
            legacy_rs_dist = None
        if legacy_rs_dist is not None:
            _run_pip_command(
                "uninstall -y gradio_rangeslider",
                desc="Uninstalling legacy gradio_rangeslider",
                errdesc="Couldn't uninstall legacy gradio_rangeslider",
                live=default_command_live,
                append_install_defaults=False,
                fallback_command=f'"{python}" -m pip uninstall -y gradio_rangeslider',
            )
            importlib.invalidate_caches()

    if not requirements_met(requirements_file):
        run_pip(f"install -r \"{requirements_file}\"", "requirements")
        importlib.invalidate_caches()
        startup_timer.record("install requirements")

    if not is_installed("open_clip"):
        run_pip(f"install {openclip_package}", "open_clip", custom_env=constraint_env)
        startup_timer.record("install open_clip")

    if not os.path.isfile(requirements_file_for_npu):
        requirements_file_for_npu = os.path.join(script_path, requirements_file_for_npu)

    if "torch_npu" in torch_command and not requirements_met(requirements_file_for_npu):
        run_pip(f"install -r \"{requirements_file_for_npu}\"", "requirements_for_npu")
        startup_timer.record("install requirements_for_npu")

    if not args.skip_install:
        run_extensions_installers(settings_file=args.ui_settings_file)

    if args.update_check:
        version_check(commit)
        startup_timer.record("check version")

    if args.update_all_extensions:
        git_pull_recursive(extensions_dir)
        startup_timer.record("update extensions")

    if "--exit" in sys.argv:
        print("Exiting because of --exit argument")
        exit(0)



def configure_for_tests():
    if "--api" not in sys.argv:
        sys.argv.append("--api")
    if "--ckpt" not in sys.argv:
        sys.argv.append("--ckpt")
        sys.argv.append(os.path.join(script_path, "test/test_files/empty.pt"))
    if "--skip-torch-cuda-test" not in sys.argv:
        sys.argv.append("--skip-torch-cuda-test")
    if "--disable-nan-check" not in sys.argv:
        sys.argv.append("--disable-nan-check")

    os.environ['COMMANDLINE_ARGS'] = ""


def configure_forge_reference_checkout(a1111_home: Path):
    """Set model paths based on an existing A1111 checkout."""
    class ModelRef(NamedTuple):
        arg_name: str
        relative_path: str

    refs = [
        ModelRef(arg_name="--ckpt-dir", relative_path="models/Stable-diffusion"),
        ModelRef(arg_name="--vae-dir", relative_path="models/VAE"),
        ModelRef(arg_name="--embeddings-dir", relative_path="embeddings"),
        ModelRef(arg_name="--lora-dir", relative_path="models/Lora"),
        # Ref A1111 need to have sd-webui-controlnet installed.
        ModelRef(arg_name="--controlnet-dir", relative_path="models/ControlNet"),
        ModelRef(arg_name="--controlnet-preprocessor-models-dir", relative_path="extensions/sd-webui-controlnet/annotator/downloads"),
    ]

    for ref in refs:
        target_path = a1111_home / ref.relative_path
        if not target_path.exists():
            print(f"Path {target_path} does not exist. Skip setting {ref.arg_name}")
            continue

        if ref.arg_name in sys.argv:
            # Do not override existing dir setting.
            continue

        sys.argv.append(ref.arg_name)
        sys.argv.append(str(target_path))


_SECRET_LAUNCH_FLAGS = (
    "--gradio-auth",
    "--gradio-auth-path",
    "--api-auth",
    "--ngrok",
    "--ngrok-options",
    "--tls-keyfile",
    "--tls-keyfile-password",
)


def redact_launch_args(argv):
    redacted = []
    hide_next = False
    stop_flags = False

    def _is_secret_flag(arg):
        return len(arg) > len("--api") and any(flag.startswith(arg) for flag in _SECRET_LAUNCH_FLAGS)

    for item in argv:
        if hide_next:
            redacted.append("<hidden>")
            hide_next = False
            continue
        if stop_flags:
            redacted.append(item)
            continue
        if item == "--":
            stop_flags = True
            redacted.append(item)
            continue
        if _is_secret_flag(item):
            redacted.append(item)
            hide_next = True
            continue
        if "=" in item:
            flag, _val = item.split("=", 1)
            if _is_secret_flag(flag):
                redacted.append(f"{flag}=<hidden>")
                continue
        redacted.append(item)

    return redacted


def start():
    print(f"Launching {'API server' if '--nowebui' in sys.argv else 'Web UI'} with arguments: {shlex.join(redact_launch_args(sys.argv[1:]))}")
    # find_spec and not import: importing comfy_kitchen loads torch and the CUDA libraries before the backend sets the device
    if importlib.util.find_spec("comfy_kitchen") is None:
        with open(os.path.join(script_path, "requirements_versions.txt"), encoding="utf8") as file:
            pin = next((line.strip() for line in file if line.startswith("comfy-kitchen==")), "comfy-kitchen")
        errors.print_error_explanation(f"""
comfy-kitchen is required and it is not installed: the ComfyUI backend imports it.
Install the version from requirements_versions.txt with:
"{python}" -m pip install {pin}
""")
        sys.exit(1)
    try:
        import setuptools  # noqa: F401, loads the distutils shim that gradio needs on a fresh venv
    except ImportError:
        pass
    import webui
    if '--nowebui' in sys.argv:
        webui.api_only()
    else:
        webui.webui()

    from modules_forge import main_thread

    main_thread.loop()
    return


def dump_sysinfo():
    from modules import sysinfo
    import datetime

    text = sysinfo.get()
    filename = f"sysinfo-{datetime.datetime.utcnow().strftime('%Y-%m-%d-%H-%M')}.json"

    with open(filename, "w", encoding="utf8") as file:
        file.write(text)

    return filename
