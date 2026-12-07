import importlib
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_git_extension(data):
    import git

    path = os.path.join(data, "extensions", "git-extension")
    os.makedirs(path)
    repo = git.Repo.init(path)
    with open(os.path.join(path, "README.md"), "w") as f:
        f.write("x\n")
    repo.index.add(["README.md"])
    author = git.Actor("test", "test@example.com")
    commit = repo.index.commit("init", author=author, committer=author)
    repo.create_remote("origin", "https://example.com/git-extension")
    return commit


def run_checks(data):
    # GitPython gives the commit date as an int, the response model declares a str
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from modules.api import api, models

    commit = make_git_extension(data)
    app = FastAPI()
    app.add_api_route("/sdapi/v1/extensions", lambda: api.Api.get_extensions_list(None), methods=["GET"], response_model=list[models.ExtensionItem])
    response = TestClient(app, raise_server_exceptions=False).get("/sdapi/v1/extensions")
    items = [item for item in response.json() if item.get("name") == "git-extension"] if response.status_code == 200 else []
    return {
        "GET /sdapi/v1/extensions answers 200 with a git extension": response.status_code == 200,
        "the git extension is listed with its commit hash": len(items) == 1 and items[0]["commit_hash"] == commit.hexsha,
        "commit_date is the commit timestamp as a string": len(items) == 1 and items[0]["commit_date"] == str(commit.committed_date),
    }


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data:
        sys.argv = [os.path.join(ROOT, "launch.py"), "--always-cpu", "--skip-prepare-environment", "--data-dir", data]
        from modules_forge import bootstrap
        bootstrap.initialize()
        from modules import shared_init
        shared_init.initialize()
        importlib.import_module("modules.processing")
        checks = run_checks(data)
    for name, ok in checks.items():
        print("ok  " if ok else "FAIL", name)
    print("OK" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


def test_api_extensions():
    result = subprocess.run([sys.executable, "-I", "-B", __file__], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip().splitlines()[-1:] == ["OK"], result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(main())
