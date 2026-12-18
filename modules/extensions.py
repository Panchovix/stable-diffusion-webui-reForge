from __future__ import annotations

import configparser
import dataclasses
import os
import subprocess
import threading
import re

from modules import shared, errors, cache, scripts
from modules.gitpython_hack import Repo
from modules.paths_internal import extensions_dir, extensions_builtin_dir, script_path  # noqa: F401
from modules_forge.config import always_disabled_extensions

extensions: list[Extension] = []
extension_paths: dict[str, Extension] = {}
loaded_extensions: dict[str, Exception] = {}


os.makedirs(extensions_dir, exist_ok=True)


def active():
    if shared.cmd_opts.disable_all_extensions or shared.opts.disable_all_extensions == "all":
        return []
    elif shared.cmd_opts.disable_extra_extensions or shared.opts.disable_all_extensions == "extra":
        return [x for x in extensions if x.enabled and x.is_builtin]
    else:
        return [x for x in extensions if x.enabled]


@dataclasses.dataclass
class CallbackOrderInfo:
    name: str
    before: list
    after: list


class ExtensionMetadata:
    filename = "metadata.ini"
    config: configparser.ConfigParser
    canonical_name: str
    requires: list

    def __init__(self, path, canonical_name):
        self.config = configparser.ConfigParser()

        filepath = os.path.join(path, self.filename)
        # `self.config.read()` will quietly swallow OSErrors (which FileNotFoundError is),
        # so no need to check whether the file exists beforehand.
        try:
            self.config.read(filepath)
        except Exception:
            errors.report(f"Error reading {self.filename} for extension {canonical_name}.", exc_info=True)

        self.canonical_name = self.config.get("Extension", "Name", fallback=canonical_name)
        self.canonical_name = canonical_name.lower().strip()

        self.requires = None

    def get_script_requirements(self, field, section, extra_section=None):
        """reads a list of requirements from the config; field is the name of the field in the ini file,
        like Requires or Before, and section is the name of the [section] in the ini file; additionally,
        reads more requirements from [extra_section] if specified."""

        x = self.config.get(section, field, fallback='')

        if extra_section:
            x = x + ', ' + self.config.get(extra_section, field, fallback='')

        listed_requirements = self.parse_list(x.lower())
        res = []

        for requirement in listed_requirements:
            loaded_requirements = (x for x in requirement.split("|") if x in loaded_extensions)
            relevant_requirement = next(loaded_requirements, requirement)
            res.append(relevant_requirement)

        return res

    def parse_list(self, text):
        """converts a line from config ("ext1 ext2, ext3  ") into a python list (["ext1", "ext2", "ext3"])"""

        if not text:
            return []

        # both "," and " " are accepted as separator
        return [x for x in re.split(r"[,\s]+", text.strip()) if x]

    def list_callback_order_instructions(self):
        for section in self.config.sections():
            if not section.startswith("callbacks/"):
                continue

            callback_name = section[10:]

            if not callback_name.startswith(self.canonical_name):
                errors.report(f"Callback order section for extension {self.canonical_name} is referencing the wrong extension: {section}")
                continue

            before = self.parse_list(self.config.get(section, 'Before', fallback=''))
            after = self.parse_list(self.config.get(section, 'After', fallback=''))

            yield CallbackOrderInfo(callback_name, before, after)


def _get_default_remote(repo):
    try:
        if not repo.head.is_detached:
            tracking = repo.active_branch.tracking_branch()
            if tracking is not None:
                return repo.remote(tracking.remote_name)
    except Exception:
        pass
    try:
        return repo.remote("origin")
    except ValueError:
        pass
    remotes = list(getattr(repo, "remotes", ()) or ())
    return remotes[0] if remotes else None


class Extension:
    lock = threading.Lock()
    cached_fields = ['remote', 'commit_date', 'branch', 'commit_hash', 'version']
    metadata: ExtensionMetadata

    def __init__(self, name, path, enabled=True, is_builtin=False, metadata=None):
        self.name = name
        self.path = path
        self.enabled = enabled
        self.status = ''
        self.can_update = False
        self.is_builtin = is_builtin
        self.commit_hash = ''
        self.commit_date = None
        self.version = ''
        self.branch = None
        self.remote = None
        self.have_info_from_repo = False
        self.metadata = metadata if metadata else ExtensionMetadata(self.path, name.lower())
        self.canonical_name = metadata.canonical_name

    def to_dict(self):
        return {x: getattr(self, x) for x in self.cached_fields}

    def from_dict(self, d):
        for field in self.cached_fields:
            setattr(self, field, d[field])

    def read_info_from_repo(self):
        if self.is_builtin or self.have_info_from_repo:
            return

        def read_from_repo():
            with self.lock:
                if self.have_info_from_repo:
                    return

                self.do_read_info_from_repo()

                return self.to_dict()

        git_dir = os.path.join(self.path, ".git")
        try:
            d = cache.cached_data_for_file('extensions-git', self.name, git_dir, read_from_repo)
            if d and (d.get("commit_hash") or not os.path.exists(git_dir)):
                self.from_dict(d)
                self.have_info_from_repo = True
            elif os.path.exists(git_dir):
                fresh = read_from_repo()
                if fresh:
                    self.from_dict(fresh)
        except OSError:
            pass
        self.status = 'unknown' if self.status == '' else self.status

    def do_read_info_from_repo(self):
        repo = None
        try:
            if os.path.exists(os.path.join(self.path, ".git")):
                repo = Repo(self.path)
        except Exception:
            errors.report(f"Error reading github repository info from {self.path}", exc_info=True)

        if repo is None or repo.bare:
            self.remote = None
        else:
            remote = _get_default_remote(repo)
            self.remote = next(remote.urls, None) if remote is not None else None
            try:
                commit = repo.head.commit
                self.commit_date = commit.committed_date
                if not repo.head.is_detached:
                    self.branch = repo.active_branch.name
                else:
                    self.branch = None
                self.commit_hash = commit.hexsha
                self.version = self.commit_hash[:8]

            except Exception:
                errors.report(f"Failed reading extension data from Git repository ({self.name})", exc_info=True)

        self.have_info_from_repo = True

    def list_files(self, subdir, extension):
        dirpath = os.path.join(self.path, subdir)
        if not os.path.isdir(dirpath):
            return []

        res = []
        for filename in sorted(os.listdir(dirpath)):
            res.append(scripts.ScriptFile(self.path, filename, os.path.join(dirpath, filename)))

        res = [x for x in res if os.path.splitext(x.path)[1].lower() == extension and os.path.isfile(x.path)]

        return res

    def _resolve_remote_ref(self, repo):
        if not repo.head.is_detached:
            tracking = repo.active_branch.tracking_branch()
            if tracking is not None:
                return tracking.remote_name, tracking.remote_head

        remote = _get_default_remote(repo)
        if remote is None:
            return None, None
        remote_name = remote.name
        remote_branch = self.branch
        if not repo.head.is_detached and not remote_branch:
            remote_branch = repo.active_branch.name
        return remote_name, remote_branch

    def _git_rc(self, repo, *args, env=None):
        cmd = [repo.git.GIT_PYTHON_GIT_EXECUTABLE, *args]
        if env:
            with repo.git.custom_environment(**env):
                status, _, _ = repo.git.execute(cmd, with_extended_output=True, with_exceptions=False)
        else:
            status, _, _ = repo.git.execute(cmd, with_extended_output=True, with_exceptions=False)
        return int(status)

    def _has_local_changes(self, repo):
        base = ("-c", "core.fileMode=false", "diff", "--quiet", "--no-ext-diff", "--no-textconv", "--ignore-cr-at-eol", "--ignore-submodules=all")
        return self._git_rc(repo, *base, "HEAD") != 0 or self._git_rc(repo, *base, "--cached", "HEAD") != 0

    def _unpushed_commits(self, repo):
        try:
            with repo.git.custom_environment(GIT_NO_LAZY_FETCH="1"):
                count = int(repo.git.rev_list("--count", "HEAD", "--not", "--remotes", "--tags").strip() or "0")
                if count == 0:
                    return 0

                remote_refs = repo.git.for_each_ref("--format=%(refname)", "refs/remotes").split()
                candidate_shas = []
                seen = set()

                def _add_sha(value):
                    sha = value.strip().lower()
                    if len(sha) in (40, 64) and sha not in seen and set(sha) != {"0"} and all(c in "0123456789abcdef" for c in sha):
                        seen.add(sha)
                        candidate_shas.append(sha)

                for ref in remote_refs:
                    try:
                        entries = repo.git.reflog("show", "--format=%H", ref).split()
                    except Exception:
                        continue
                    for sha in entries:
                        _add_sha(sha)
                    if entries:
                        status, old_sha, _ = repo.git.execute(
                            [repo.git.GIT_PYTHON_GIT_EXECUTABLE, "rev-parse", "--verify", "--quiet", f"{ref}@{{{len(entries)}}}"],
                            with_extended_output=True,
                            with_exceptions=False,
                        )
                        if status == 0 and old_sha:
                            _add_sha(old_sha)

                if not candidate_shas:
                    return count

                run_env = {**os.environ, **repo.git.environment(), "GIT_NO_LAZY_FETCH": "1"}
                proc = subprocess.run(
                    [
                        repo.git.GIT_PYTHON_GIT_EXECUTABLE,
                        "rev-list",
                        "--count",
                        "--ignore-missing",
                        "HEAD",
                        "--stdin",
                        "--not",
                        "--remotes",
                        "--tags",
                    ],
                    cwd=repo.working_tree_dir or self.path,
                    input="".join(f"^{sha}\n" for sha in candidate_shas),
                    env=run_env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return int(proc.stdout.strip() or "0")
        except Exception:
            errors.report(f"Error checking unpushed commits for extension {self.name}", exc_info=True)
            return 1

    def _is_ancestor_no_fetch(self, repo, anc_ref, desc_ref):
        return (
            self._git_rc(
                repo,
                "merge-base",
                "--is-ancestor",
                str(anc_ref),
                str(desc_ref),
                env={"GIT_NO_LAZY_FETCH": "1"},
            )
            == 0
        )

    def _set_update_status_local(self, repo, remote_ref, behind_status):
        if self._unpushed_commits(repo):
            self.can_update = False
            ahead = self._is_ancestor_no_fetch(repo, str(remote_ref), "HEAD")
            self.status = "ahead" if ahead else "diverged"
        elif self._has_local_changes(repo):
            self.can_update = False
            self.status = "local changes"
        else:
            self.can_update = True
            self.status = behind_status

    def check_updates(self):
        repo = Repo(self.path)
        remote_name, remote_branch = self._resolve_remote_ref(repo)
        if not remote_name:
            self.can_update = False
            self.status = "unknown"
            return
        refspec = f"refs/heads/{remote_branch}" if remote_branch else "HEAD"

        try:
            with repo.git.custom_environment(GIT_TERMINAL_PROMPT="0"):
                ls_out = repo.git.ls_remote(remote_name, refspec)
        except Exception:
            self.can_update = False
            self.status = "unknown (remote error)"
            return

        remote_sha = None
        for line in (ls_out or "").splitlines():
            parts = line.strip().split()
            if parts:
                remote_sha = parts[0]
                break

        if not remote_sha:
            if remote_branch:
                try:
                    origin = repo.rev_parse(f"{remote_name}/{remote_branch}")
                    if origin == repo.head.commit:
                        self.can_update = False
                        self.status = "latest"
                    else:
                        self._set_update_status_local(repo, origin.hexsha, "behind HEAD")
                    return
                except Exception:
                    pass
            self.can_update = False
            self.status = "unknown (remote error)"
            return

        head_commit = repo.head.commit
        local_sha = head_commit.hexsha
        if remote_sha == local_sha:
            self.can_update = False
            self.status = "latest"
            return

        behind_local_tracking = False
        if remote_branch:
            try:
                tracking_commit = repo.rev_parse(f"{remote_name}/{remote_branch}")
                behind_local_tracking = tracking_commit.hexsha == remote_sha
            except Exception:
                behind_local_tracking = False

        behind_status = "behind HEAD" if behind_local_tracking else "new commits"
        self._set_update_status_local(repo, remote_sha, behind_status)
        return

    def fetch_and_reset_hard(self, commit=None):
        repo = Repo(self.path)
        if self._has_local_changes(repo):
            raise RuntimeError(f"Extension {self.name} has uncommitted local changes; refusing hard reset")

        if commit is None and self._unpushed_commits(repo):
            raise RuntimeError(f"Extension {self.name} has local commits not present on any remote; refusing hard reset")

        if commit is None:
            remote_name, remote_branch = self._resolve_remote_ref(repo)
            if not remote_name:
                raise RuntimeError(f"Extension {self.name} has no git remote configured")
            commit = f"{remote_name}/{remote_branch}" if remote_branch else f"{remote_name}/HEAD"
        # Fix: `error: Your local changes to the following files would be overwritten by merge`,
        # because WSL2 Docker set 755 file permissions instead of 644, this results to the error.
        with repo.git.custom_environment(GIT_TERMINAL_PROMPT="0"):
            repo.git.fetch(all=True)

        repo.git.reset("--hard", "--no-recurse-submodules", commit)
        self.have_info_from_repo = False


def list_extensions():
    extensions.clear()
    extension_paths.clear()
    loaded_extensions.clear()

    if shared.cmd_opts.disable_all_extensions:
        print("*** \"--disable-all-extensions\" arg was used, will not load any extensions ***")
    elif shared.opts.disable_all_extensions == "all":
        print("*** \"Disable all extensions\" option was set, will not load any extensions ***")
    elif shared.cmd_opts.disable_extra_extensions:
        print("*** \"--disable-extra-extensions\" arg was used, will only load built-in extensions ***")
    elif shared.opts.disable_all_extensions == "extra":
        print("*** \"Disable all extensions\" option was set, will only load built-in extensions ***")


    # scan through extensions directory and load metadata
    for dirname in [extensions_builtin_dir, extensions_dir]:
        if not os.path.isdir(dirname):
            continue

        for extension_dirname in sorted(os.listdir(dirname)):
            path = os.path.join(dirname, extension_dirname)
            if not os.path.isdir(path):
                continue

            canonical_name = extension_dirname
            metadata = ExtensionMetadata(path, canonical_name)

            # check for duplicated canonical names
            already_loaded_extension = loaded_extensions.get(metadata.canonical_name)
            if already_loaded_extension is not None:
                errors.report(f'Duplicate canonical name "{canonical_name}" found in extensions "{extension_dirname}" and "{already_loaded_extension.name}". Former will be discarded.', exc_info=False)
                continue

            is_builtin = dirname == extensions_builtin_dir
            extension = Extension(name=extension_dirname, path=path, enabled=extension_dirname not in shared.opts.disabled_extensions + always_disabled_extensions, is_builtin=is_builtin, metadata=metadata)
            extensions.append(extension)
            extension_paths[extension.path] = extension
            loaded_extensions[canonical_name] = extension

    for extension in extensions:
        extension.metadata.requires = extension.metadata.get_script_requirements("Requires", "Extension")

    # check for requirements
    for extension in extensions:
        if not extension.enabled:
            continue

        for req in extension.metadata.requires:
            required_extension = loaded_extensions.get(req)
            if required_extension is None:
                errors.report(f'Extension "{extension.name}" requires "{req}" which is not installed.', exc_info=False)
                continue

            if not required_extension.enabled:
                errors.report(f'Extension "{extension.name}" requires "{required_extension.name}" which is disabled.', exc_info=False)
                continue


def find_extension(filename):
    parentdir = os.path.dirname(os.path.realpath(filename))

    while parentdir != filename:
        extension = extension_paths.get(parentdir)
        if extension is not None:
            return extension

        filename = parentdir
        parentdir = os.path.dirname(filename)

    return None
