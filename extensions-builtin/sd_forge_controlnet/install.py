import launch
import importlib.metadata
import sys
import os
import shutil
import platform
from pathlib import Path
from typing import Tuple, Optional


repo_root = Path(__file__).parent
main_req_file = repo_root / "requirements.txt"


def comparable_version(version: str):
    try:
        from packaging.version import Version
        return Version(version)
    except Exception:
        parts = []
        for part in version.split("."):
            digits = ""
            for ch in part:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            parts.append(int(digits) if digits else 0)
        return tuple(parts)


def get_installed_version(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def extract_base_package(package_string: str) -> str:
    base_package = package_string.split("@git")[0]
    return base_package


def collect_pending_requirements(req_file):
    pending = []
    with open(req_file, encoding="utf-8") as file:
        for raw_line in file:
            package = raw_line.partition("#")[0].strip()
            if not package:
                continue
            if "==" in package:
                package_name, package_version = package.split("==", 1)
                installed_version = get_installed_version(package_name.strip())
                if installed_version != package_version.strip():
                    pending.append((
                        package,
                        f"sd-forge-controlnet requirement: changing {package_name.strip()} version from {installed_version} to {package_version.strip()}",
                        True,
                    ))
            elif ">=" in package:
                package_name, package_version = package.split(">=", 1)
                installed_version = get_installed_version(package_name.strip())
                if not installed_version or comparable_version(
                    installed_version
                ) < comparable_version(package_version.strip()):
                    pending.append((
                        package,
                        f"sd-forge-controlnet requirement: changing {package_name.strip()} version from {installed_version} to {package_version.strip()}",
                        True,
                    ))
            elif not launch.is_installed(extract_base_package(package)):
                pending.append((
                    package,
                    f"sd-forge-controlnet requirement: {package}",
                    False,
                ))
    return pending


def install_requirements(req_file):
    pending = collect_pending_requirements(req_file)
    if not pending:
        return

    if len(pending) > 1:
        quoted = " ".join(f'"{pkg}"' for pkg, _, _ in pending)
        names = ", ".join(pkg for pkg, _, _ in pending)
        try:
            launch.run_pip(
                f"install -U {quoted}",
                f"sd-forge-controlnet requirements: {names}",
            )
            return
        except Exception as e:
            print(e)
            print("Batched sd-forge-controlnet install failed, retrying packages individually...")

    for package, desc, upgrade in pending:
        try:
            flag = "-U " if upgrade else ""
            launch.run_pip(f'install {flag}"{package}"', desc)
        except Exception as e:
            print(e)
            print(
                f"Warning: Failed to install {package}, some preprocessors may not work."
            )


install_requirements(main_req_file)
