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


def test_crlf_only_worktree_diff_allows_update_and_explicit_restore():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        rev1 = _commit_and_push(writer, "file.txt", "line1\nline2\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)
        _git(["config", "core.autocrlf", "false"], cwd=clone)

        rev2 = _commit_and_push(writer, "file.txt", "line1\nline2\nline3\n", "rev2", branch="main")

        tracked = os.path.join(clone, "file.txt")
        with open(tracked, "wb") as f:
            f.write(b"line1\r\nline2\r\n")
        assert _git(["status", "--porcelain"], cwd=clone) != ""

        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "new commits"

        ext.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev2

        # Explicit config-state restore to an older commit must also succeed with CRLF-only diff
        with open(tracked, "wb") as f:
            f.write(b"line1\r\nline2\r\nline3\r\n")
        assert _git(["status", "--porcelain"], cwd=clone) != ""

        ext.fetch_and_reset_hard(commit=rev1)
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev1


def test_dirty_worktree_patch_reports_local_changes_and_refuses_reset():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        rev1 = _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        tracked = os.path.join(clone, "file.txt")
        with open(tracked, "w", encoding="utf-8") as f:
            f.write("real local patch\n")

        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "local changes"

        raised = False
        try:
            ext.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev1
        assert open(tracked, encoding="utf-8").read() == "real local patch\n"

        # After fetching tracking ref, dirty worktree must still report local changes (not behind HEAD)
        _git(["fetch", "origin"], cwd=clone)
        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "local changes"


def test_staged_change_with_reverted_worktree_reports_local_changes_and_refuses_reset():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        rev1 = _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        tracked = os.path.join(clone, "file.txt")
        with open(tracked, "w", encoding="utf-8") as f:
            f.write("staged patch\n")
        _git(["add", "file.txt"], cwd=clone)
        # Revert working tree back to HEAD while keeping the index staged
        with open(tracked, "w", encoding="utf-8") as f:
            f.write("v1\n")

        wt_diff = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=clone, env=GIT_ENV)
        idx_diff = subprocess.run(["git", "diff", "--quiet", "--cached", "HEAD"], cwd=clone, env=GIT_ENV)
        assert wt_diff.returncode == 0
        assert idx_diff.returncode != 0

        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is False
        assert ext.status == "local changes"

        raised = False
        try:
            ext.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone) == rev1
        assert _git(["show", ":file.txt"], cwd=clone) == "staged patch"


def test_rewritten_upstream_force_push_before_and_after_fetch():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        # Also create a non-default branch to exercise single-line remote reflog old-oid handling
        _git(["checkout", "-b", "feat"], cwd=writer)
        _commit_and_push(writer, "feat.txt", "f1\n", "feat1", branch="feat")
        _git(["checkout", "main"], cwd=writer)

        clone_before = os.path.join(tmpdir, "clone_before")
        clone_after = os.path.join(tmpdir, "clone_after")
        clone_feat = os.path.join(tmpdir, "clone_feat")
        clone_local = os.path.join(tmpdir, "clone_local")
        _clone_repo(remote, clone_before)
        _clone_repo(remote, clone_after)
        _clone_repo(remote, clone_feat, branch="feat")
        _clone_repo(remote, clone_local)

        # Real unpushed local commit on clone_local
        local_commit = _commit_local(clone_local, "local.txt", "mine\n", "local work")

        # Rewrite upstream main (amend + force-push)
        with open(os.path.join(writer, "file.txt"), "w", encoding="utf-8") as f:
            f.write("v1 rewritten\n")
        _git(["add", "file.txt"], cwd=writer)
        _git(["commit", "--amend", "-m", "rev1 rewritten"], cwd=writer)
        _git(["push", "--force", "origin", "main"], cwd=writer)
        rewritten_main = _git(["rev-parse", "HEAD"], cwd=writer)

        # Rewrite upstream feat (amend + force-push)
        _git(["checkout", "feat"], cwd=writer)
        with open(os.path.join(writer, "feat.txt"), "w", encoding="utf-8") as f:
            f.write("f1 rewritten\n")
        _git(["add", "feat.txt"], cwd=writer)
        _git(["commit", "--amend", "-m", "feat1 rewritten"], cwd=writer)
        _git(["push", "--force", "origin", "feat"], cwd=writer)
        rewritten_feat = _git(["rev-parse", "HEAD"], cwd=writer)

        # 1) Clean clone BEFORE any fetch
        ext_before = _make_extension(clone_before)
        ext_before.check_updates()
        assert ext_before.can_update is True
        assert ext_before.status == "new commits"
        ext_before.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone_before) == rewritten_main

        # 2) Clean clone AFTER a prior git fetch
        _git(["fetch", "origin"], cwd=clone_after)
        ext_after = _make_extension(clone_after)
        ext_after.check_updates()
        assert ext_after.can_update is True
        assert ext_after.status == "behind HEAD"
        ext_after.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone_after) == rewritten_main

        # 3) Clean non-default branch clone AFTER a prior git fetch (plus pruned/missing SHA in reflog)
        _git(["fetch", "origin"], cwd=clone_feat)
        log_path = os.path.join(clone_feat, ".git", "logs", "refs", "remotes", "origin", "main")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        dead_sha = "deadbeef" * 5
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"0000000000000000000000000000000000000000 {dead_sha} Test Author <test@example.com> 1700000000 +0000\tfetch origin: pruned\n")
        ext_feat = _make_extension(clone_feat)
        ext_feat.check_updates()
        assert ext_feat.can_update is True
        assert ext_feat.status == "behind HEAD"
        ext_feat.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone_feat) == rewritten_feat

        # 4) Clone with a real unpushed local commit STILL blocks before and after fetch
        ext_local = _make_extension(clone_local)
        ext_local.check_updates()
        assert ext_local.can_update is False
        assert ext_local.status == "diverged"
        raised = False
        try:
            ext_local.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone_local) == local_commit

        _git(["fetch", "origin"], cwd=clone_local)
        ext_local.check_updates()
        assert ext_local.can_update is False
        assert ext_local.status == "diverged"
        raised = False
        try:
            ext_local.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone_local) == local_commit


def test_partial_clone_blob_none_check_updates_no_lazy_fetch():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _git(["config", "uploadpack.allowFilter", "true"], cwd=remote)
        _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        clone = os.path.join(tmpdir, "clone")
        _git(["clone", "--filter=blob:none", f"file://{remote}", clone], cwd=tmpdir)

        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        no_lazy_env = {**GIT_ENV, "GIT_NO_LAZY_FETCH": "1"}
        assert subprocess.run(["git", "cat-file", "-e", rev2], cwd=clone, env=no_lazy_env).returncode != 0

        orig_repo = extensions.Repo
        commit_calls = []

        class NoRemoteCommitRepo(orig_repo):
            def commit(self, rev=None):
                commit_calls.append(rev)
                if rev == rev2:
                    raise AssertionError("check_updates must not call repo.commit(remote_sha)")
                return super().commit(rev)

        extensions.Repo = NoRemoteCommitRepo
        try:
            ext = _make_extension(clone)
            ext.check_updates()
            assert ext.can_update is True
            assert ext.status == "new commits"
            assert rev2 not in commit_calls
            assert subprocess.run(["git", "cat-file", "-e", rev2], cwd=clone, env=no_lazy_env).returncode != 0

            # Even with a local unpushed commit, checking diverged status must not lazy-fetch rev2
            _commit_local(clone, "local.txt", "local\n", "local commit")
            ext.check_updates()
            assert ext.can_update is False
            assert ext.status == "diverged"
            assert rev2 not in commit_calls
            assert subprocess.run(["git", "cat-file", "-e", rev2], cwd=clone, env=no_lazy_env).returncode != 0
        finally:
            extensions.Repo = orig_repo


def test_detached_head_pinned_tag_updates_and_unpushed_local_refuses():
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        rev1 = _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")

        # Create a side commit reachable ONLY via tag (not on any remote branch)
        _git(["checkout", "--detach", rev1], cwd=writer)
        tag_commit = _commit_local(writer, "tag.txt", "tagged\n", "tag release")
        _git(["tag", "v1.0-pin", tag_commit], cwd=writer)
        _git(["push", "origin", "refs/tags/v1.0-pin"], cwd=writer)

        _git(["checkout", "main"], cwd=writer)
        rev2 = _commit_and_push(writer, "file.txt", "v2\n", "rev2", branch="main")

        # 1) Detached HEAD pinned on a remote tag updates cleanly
        clone_tag = os.path.join(tmpdir, "clone_tag")
        _clone_repo(remote, clone_tag)
        _git(["checkout", "--detach", "v1.0-pin"], cwd=clone_tag)

        ext_tag = _make_extension(clone_tag)
        ext_tag.check_updates()
        assert ext_tag.can_update is True
        assert ext_tag.status == "new commits"
        ext_tag.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone_tag) == rev2

        # 2) Detached HEAD on an unpushed local commit reports ahead and refuses reset
        clone_local = os.path.join(tmpdir, "clone_local")
        _clone_repo(remote, clone_local)
        _git(["checkout", "--detach", rev2], cwd=clone_local)
        local_detached = _commit_local(clone_local, "local.txt", "detached work\n", "local detached")

        ext_local = _make_extension(clone_local)
        ext_local.check_updates()
        assert ext_local.can_update is False
        assert ext_local.status == "ahead"

        raised = False
        try:
            ext_local.fetch_and_reset_hard()
        except RuntimeError:
            raised = True
        assert raised
        assert _git(["rev-parse", "HEAD"], cwd=clone_local) == local_detached
        assert os.path.isfile(os.path.join(clone_local, "local.txt"))


def test_submodule_gitlink_update_does_not_block_subsequent_update():
    with tempfile.TemporaryDirectory() as tmpdir:
        sub_remote = os.path.join(tmpdir, "sub_remote.git")
        sub_writer = os.path.join(tmpdir, "sub_writer")
        os.makedirs(sub_remote)
        os.makedirs(sub_writer)
        _git(["init", "--bare", "-b", "main"], cwd=sub_remote)
        _git(["init", "-b", "main"], cwd=sub_writer)
        _git(["remote", "add", "origin", sub_remote], cwd=sub_writer)
        s1 = _commit_and_push(sub_writer, "sub.txt", "s1\n", "sub rev1", branch="main")

        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        _commit_and_push(writer, "file.txt", "p1\n", "parent rev1", branch="main")
        _git(["-c", "protocol.file.allow=always", "submodule", "add", f"file://{sub_remote}", "sub"], cwd=writer)
        _git(["commit", "-m", "add submodule"], cwd=writer)
        _git(["push", "origin", "main"], cwd=writer)

        clone = os.path.join(tmpdir, "clone")
        _git(["-c", "protocol.file.allow=always", "clone", "--recurse-submodules", f"file://{remote}", clone], cwd=tmpdir)
        # Enable submodule.recurse=true to ensure --no-recurse-submodules protects submodule worktree
        _git(["config", "submodule.recurse", "true"], cwd=clone)
        sub_worktree_file = os.path.join(clone, "sub", "sub.txt")
        with open(sub_worktree_file, "w", encoding="utf-8") as f:
            f.write("local sub edit\n")

        # Advance submodule and move gitlink in parent (p2)
        s2 = _commit_and_push(sub_writer, "sub.txt", "s2\n", "sub rev2", branch="main")
        _git(["-c", "protocol.file.allow=always", "fetch", "origin"], cwd=os.path.join(writer, "sub"))
        _git(["checkout", s2], cwd=os.path.join(writer, "sub"))
        _git(["add", "sub"], cwd=writer)
        _git(["commit", "-m", "bump submodule"], cwd=writer)
        _git(["push", "origin", "main"], cwd=writer)
        p2 = _git(["rev-parse", "HEAD"], cwd=writer)

        # 1st update moves parent gitlink without clobbering submodule worktree
        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "new commits"
        ext.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone) == p2
        assert _git(["rev-parse", "HEAD"], cwd=os.path.join(clone, "sub")) == s1
        assert open(sub_worktree_file, encoding="utf-8").read() == "local sub edit\n"

        # Now parent gitlink is dirty (M sub) relative to submodule HEAD
        assert "sub" in _git(["status", "--porcelain"], cwd=clone)

        # Push another parent commit (p3) and ensure 2nd update succeeds without false dirty block
        p3 = _commit_and_push(writer, "file.txt", "p3\n", "parent rev3", branch="main")
        ext.check_updates()
        assert ext.can_update is True
        assert ext.status == "new commits"
        ext.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone) == p3
        assert open(sub_worktree_file, encoding="utf-8").read() == "local sub edit\n"


def test_diff_drivers_do_not_hide_or_invent_local_changes():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1) textconv returning constant output must NOT hide real tracked edits
        t1 = os.path.join(tmpdir, "t1")
        t2 = os.path.join(tmpdir, "t2")
        os.makedirs(t1, exist_ok=True)
        os.makedirs(t2, exist_ok=True)
        remote1, writer1 = _init_remote_and_writer(t1, branch="main")
        _commit_and_push(writer1, "data.dat", "v1\n", "rev1", branch="main")
        clone1 = os.path.join(tmpdir, "clone_textconv")
        _clone_repo(remote1, clone1)
        _commit_and_push(writer1, "data.dat", "v2\n", "rev2", branch="main")

        with open(os.path.join(clone1, ".git", "info", "attributes"), "a", encoding="utf-8") as f:
            f.write("*.dat diff=const\n")
        _git(["config", "diff.const.textconv", "sh -c 'echo constant'"], cwd=clone1)
        with open(os.path.join(clone1, "data.dat"), "w", encoding="utf-8") as f:
            f.write("local real edit\n")

        ext1 = _make_extension(clone1)
        ext1.check_updates()
        assert ext1.can_update is False, f"textconv hid local edit: {ext1.status}"
        assert ext1.status == "local changes", ext1.status
        refused = False
        try:
            ext1.fetch_and_reset_hard()
        except RuntimeError:
            refused = True
        assert refused, "expected fetch_and_reset_hard to refuse with textconv-masked local edit"
        assert open(os.path.join(clone1, "data.dat"), encoding="utf-8").read() == "local real edit\n"

        # 2) diff.external without trustExitCode must NOT turn CRLF-only clone into false local changes
        remote2, writer2 = _init_remote_and_writer(t2, branch="main")
        _commit_and_push(writer2, "file.txt", "line1\nline2\n", "rev1", branch="main")
        clone2 = os.path.join(tmpdir, "clone_extdiff")
        _clone_repo(remote2, clone2)
        rev2 = _commit_and_push(writer2, "file.txt", "line1\nline2\nline3\n", "rev2", branch="main")

        _git(["config", "diff.external", "sh -c 'exit 0'"], cwd=clone2)
        with open(os.path.join(clone2, "file.txt"), "wb") as f:
            f.write(b"line1\r\nline2\r\n")

        ext2 = _make_extension(clone2)
        ext2.check_updates()
        assert ext2.can_update is True, f"diff.external invented local changes on CRLF-only clone: {ext2.status}"
        assert ext2.status == "new commits", ext2.status
        ext2.fetch_and_reset_hard()
        assert _git(["rev-parse", "HEAD"], cwd=clone2) == rev2


def test_unpushed_commits_stdin_handles_pruned_reflog_many_shas_and_logs_errors():
    from unittest import mock
    with tempfile.TemporaryDirectory() as tmpdir:
        remote, writer = _init_remote_and_writer(tmpdir, branch="main")
        r1 = _commit_and_push(writer, "file.txt", "v1\n", "rev1", branch="main")
        clone = os.path.join(tmpdir, "clone")
        _clone_repo(remote, clone)

        # Force-push a rewritten commit upstream so clone's HEAD (r1) is no longer in refs/remotes
        _git(["checkout", "--orphan", "rewritten"], cwd=writer)
        with open(os.path.join(writer, "file.txt"), "w", encoding="utf-8") as f:
            f.write("rewritten\n")
        _git(["add", "file.txt"], cwd=writer)
        _git(["commit", "-m", "rewritten"], cwd=writer)
        r_new = _git(["rev-parse", "HEAD"], cwd=writer)
        _git(["push", "--force", "origin", "rewritten:main"], cwd=writer)
        _git(["fetch", "origin"], cwd=clone)

        # Inject a pruned/missing SHA into the remote reflog alongside >1000 synthetic SHAs and r1
        reflog_path = os.path.join(clone, ".git", "logs", "refs", "remotes", "origin", "main")
        pruned_sha = "deadbeef" * 5
        lines = []
        prev = "0" * 40
        for i in range(1050):
            cur = f"{i + 1:040x}"
            lines.append(f"{prev} {cur} Test <t@t> 1700000000 +0000\tfetch: synthetic\n")
            prev = cur
        lines.append(f"{pruned_sha} {r1} Test <t@t> 1700000001 +0000\tfetch: old\n")
        lines.append(f"{r1} {r_new} Test <t@t> 1700000002 +0000\tfetch: forced-update\n")
        with open(reflog_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

        ext = _make_extension(clone)
        ext.check_updates()
        assert ext.can_update is True, f"expected updateable after stdin reflog check: {ext.status}"
        assert ext.status == "behind HEAD", ext.status

        # Verify fail-closed + errors.report on subprocess error
        with mock.patch.object(extensions.subprocess, "run", side_effect=OSError("boom")), \
             mock.patch.object(extensions.errors, "report") as spy_report:
            with extensions.Repo(clone) as repo:
                assert ext._unpushed_commits(repo) == 1
        assert spy_report.call_count == 1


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
        test_crlf_only_worktree_diff_allows_update_and_explicit_restore,
        test_dirty_worktree_patch_reports_local_changes_and_refuses_reset,
        test_staged_change_with_reverted_worktree_reports_local_changes_and_refuses_reset,
        test_rewritten_upstream_force_push_before_and_after_fetch,
        test_partial_clone_blob_none_check_updates_no_lazy_fetch,
        test_detached_head_pinned_tag_updates_and_unpushed_local_refuses,
        test_submodule_gitlink_update_does_not_block_subsequent_update,
        test_diff_drivers_do_not_hide_or_invent_local_changes,
        test_unpushed_commits_stdin_handles_pruned_reflog_many_shas_and_logs_errors,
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
