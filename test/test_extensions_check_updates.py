import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("IGNORE_CMD_ARGS_ERRORS", "1")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import extensions


GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test Author",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test Committer",
    "GIT_COMMITTER_EMAIL": "test@example.com",
    "GIT_TERMINAL_PROMPT": "0",
}


def _git(args, cwd):
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=GIT_ENV,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_remote_and_writer(tmpdir, branch="main"):
    remote = os.path.join(tmpdir, "remote.git")
    os.makedirs(remote, exist_ok=True)
    _git(["init", "--bare", "-b", branch], cwd=remote)

    writer = os.path.join(tmpdir, "writer")
    os.makedirs(writer, exist_ok=True)
    _git(["init", "-b", branch], cwd=writer)
    _git(["remote", "add", "origin", remote], cwd=writer)
    return remote, writer


def _commit_and_push(writer, filename, content, message, branch="main"):
    with open(os.path.join(writer, filename), "w", encoding="utf-8") as f:
        f.write(content)
    _git(["add", filename], cwd=writer)
    _git(["commit", "-m", message], cwd=writer)
    _git(["push", "-u", "origin", branch], cwd=writer)
    return _git(["rev-parse", "HEAD"], cwd=writer)


def _commit_local(repo_dir, filename, content, message):
    with open(os.path.join(repo_dir, filename), "w", encoding="utf-8") as f:
        f.write(content)
    _git(["add", filename], cwd=repo_dir)
    _git(["commit", "-m", message], cwd=repo_dir)
    return _git(["rev-parse", "HEAD"], cwd=repo_dir)


def _clone_repo(remote, dest, branch=None):
    cmd = ["clone"]
    if branch is not None:
        cmd.extend(["-b", branch])
    cmd.extend([remote, dest])
    _git(cmd, cwd=os.path.dirname(dest))


def _make_extension(path, name="test-ext", read_info=True):
    metadata = extensions.ExtensionMetadata(path, name)
    ext = extensions.Extension(name=name, path=path, metadata=metadata)
    if read_info:
        ext.do_read_info_from_repo()
    return ext


def test_fresh_clone_remote_advances_no_fetch_head():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        assert not os.path.exists(os.path.join(clone, ".git", "FETCH_HEAD"))
        ext = _make_extension(clone)
        ext.check_updates()

        assert ext.can_update is True
        assert ext.status == "new commits"


def test_fresh_clone_up_to_date_no_fetch_head():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        assert not os.path.exists(os.path.join(clone, ".git", "FETCH_HEAD"))
        ext = _make_extension(clone)
        ext.check_updates()

        assert ext.can_update is False
        assert ext.status == "latest"


def test_fetched_tracking_ref_head_behind_origin():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")
        _git(["fetch", "origin"], cwd=clone)

        ext = _make_extension(clone)
        ext.check_updates()

        assert ext.can_update is True
        assert ext.status == "behind HEAD"


def test_fetch_and_reset_hard_updates_to_latest():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "new commits"

        ext.fetch_and_reset_hard()
        assert ext.have_info_from_repo is False
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev2

        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "latest"


def test_broken_remote_url_reports_unknown_remote_error():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        broken_url = os.path.join(tmpdir, "missing-remote.git")
        _git(["remote", "set-url", "origin", broken_url], cwd=clone)

        ext = _make_extension(clone)
        ext.check_updates()

        assert ext.can_update is False
        assert ext.status == "unknown (remote error)"


def test_custom_branch_name_reforge():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="reforge")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="reforge")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone, branch="reforge")

        assert not os.path.exists(os.path.join(clone, ".git", "FETCH_HEAD"))
        ext = _make_extension(clone)
        assert ext.branch == "reforge"

        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "latest"

        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="reforge")
        assert not os.path.exists(os.path.join(clone, ".git", "FETCH_HEAD"))

        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "new commits"

        ext.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev2

        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "latest"

        _commit_and_push(writer, "file.txt", "v3\n", "rev3", branch="reforge")
        _git(["fetch", "origin"], cwd=clone)
        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "behind HEAD"


def test_detached_head_reads_repo_info_and_checks_updates():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        rev1 = _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")
        _git(["checkout", "--detach", rev1], cwd=clone)

        ext = _make_extension(clone, read_info=True)
        assert ext.remote is not None
        assert ext.remote == remote
        assert ext.branch is None
        assert ext.commit_hash == rev1
        assert ext.version == rev1[:8]

        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "new commits"

        ext.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev2

        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "latest"


def test_git_terminal_prompt_disabled_on_check_and_fetch():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        observed = []
        orig_repo = extensions.Repo

        class RecordingGit(orig_repo.GitCommandWrapperType):
            def execute(self, command, *args, **kwargs):
                if isinstance(command, (list, tuple)) and len(command) >= 2:
                    subcmd = command[1]
                    if subcmd in ("ls-remote", "fetch", "reset"):
                        observed.append((subcmd, self.environment().get("GIT_TERMINAL_PROMPT")))
                return super().execute(command, *args, **kwargs)

        class RecordingRepo(orig_repo):
            GitCommandWrapperType = RecordingGit

        extensions.Repo = RecordingRepo
        try:
            ext = _make_extension(clone)
            ext.check_updates()
            assert ext.can_update is True
            assert ext.status == "new commits"

            ext.fetch_and_reset_hard()
            assert _git(["rev-parse", "HEAD"], cwd=clone) == rev2
        finally:
            extensions.Repo = orig_repo

        ls_remote_envs = [val for cmd, val in observed if cmd == "ls-remote"]
        fetch_envs = [val for cmd, val in observed if cmd == "fetch"]
        reset_envs = [val for cmd, val in observed if cmd == "reset"]

        assert ls_remote_envs == ["0"], f"unexpected ls-remote env: {observed}"
        assert fetch_envs == ["0"], f"unexpected fetch env: {observed}"
        assert reset_envs == [None], f"unexpected reset env: {observed}"


def test_ahead_repo_reports_ahead_and_refuses_reset():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        local1 = _commit_local(clone, "file.txt", "local v2\n", "local ahead")

        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "ahead"

        # Empty ls-remote fallback also detects ahead via tracking ref
        orig_repo = extensions.Repo

        class EmptyLsRemoteGit(orig_repo.GitCommandWrapperType):
            def ls_remote(self, *args, **kwargs):
                return ""

        class EmptyLsRemoteRepo(orig_repo):
            GitCommandWrapperType = EmptyLsRemoteGit

        extensions.Repo = EmptyLsRemoteRepo
        try:
            ext.check_updates()
        finally:
            extensions.Repo = orig_repo
        assert ext.can_update is False
        assert ext.status == "ahead"

        raised = False
        try:
            ext.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone) == local1
        assert open(os.path.join(clone, "file.txt"), encoding="utf-8").read() == "local v2\n"


def test_diverged_repo_reports_diverged_and_refuses_reset():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        local1 = _commit_local(clone, "local.txt", "local work\n", "local diverge")
        _commit_and_push(writer, "remote.txt", "remote work\n", "remote diverge", branch="main")

        ext = _make_extension(clone)
        # Even before fetching remote commit, fetch_and_reset_hard must fetch, detect divergence, and refuse wiping local1
        raised = False
        try:
            ext.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone) == local1
        assert os.path.isfile(os.path.join(clone, "local.txt"))

        # Now remote commit is local, so check_updates reports diverged
        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "diverged"


def test_dirty_tracked_repo_refuses_reset_but_allows_filemode_only():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        rev1 = _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        tracked = os.path.join(clone, "file.txt")
        with open(tracked, "w", encoding="utf-8") as f:
            f.write("dirty local edit\n")

        ext = _make_extension(clone)
        raised = False
        try:
            ext.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev1
        assert open(tracked, encoding="utf-8").read() == "dirty local edit\n"

        # Filemode-only change with clean content must still update cleanly
        with open(tracked, "w", encoding="utf-8") as f:
            f.write("v1\n")
        os.chmod(tracked, 0o755)
        ext.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev2


def main():
    tests = [
        test_fresh_clone_remote_advances_no_fetch_head,
        test_fresh_clone_up_to_date_no_fetch_head,
        test_fetched_tracking_ref_head_behind_origin,
        test_fetch_and_reset_hard_updates_to_latest,
        test_broken_remote_url_reports_unknown_remote_error,
        test_custom_branch_name_reforge,
        test_detached_head_reads_repo_info_and_checks_updates,
        test_git_terminal_prompt_disabled_on_check_and_fetch,
        test_ahead_repo_reports_ahead_and_refuses_reset,
        test_diverged_repo_reports_diverged_and_refuses_reset,
        test_dirty_tracked_repo_refuses_reset_but_allows_filemode_only,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print("OK" if failed == 0 else "FAIL")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
