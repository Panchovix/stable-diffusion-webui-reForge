import argparse
import ast
import copy
import difflib
import hashlib
import json
import os
import subprocess
import sys
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTRACT = os.path.join(REPO, "tools", "comfy_contract.json")
RECIPES = os.path.join(REPO, "modules_forge", "comfy_recipes")
KEYS = ["source", "symbol", "commit", "body_hash", "local_delta"]
# a function of reForge that chains copies: the hash of its own source and the copies it calls
LOCAL_KEYS = ["kind", "calls", "body_hash"]
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def parse(source, filename):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source, filename=filename)


def find(module, symbol):
    owner, node, body = None, None, module.body
    for name in symbol.split("."):
        if node is not None:
            if not isinstance(node, ast.ClassDef):
                return None, None
            owner = node
        found = [n for n in body if isinstance(n, DEFS) and n.name == name]
        if not found:
            return None, None
        node = found[-1]
        body = node.body if isinstance(node, ast.ClassDef) else []
    return owner, node


def own_returns(nodes):
    for node in nodes:
        if isinstance(node, ast.Return):
            yield node
        elif not isinstance(node, DEFS + (ast.Lambda,)):
            yield from own_returns(ast.iter_child_nodes(node))


def unwrap(value):
    if isinstance(value, ast.Tuple) and len(value.elts) == 1:
        return value.elts[0]
    if isinstance(value, ast.Call) and ast.unparse(value.func) in ("io.NodeOutput", "IO.NodeOutput") and value.args and not value.keywords:
        return value.args[0] if len(value.args) == 1 else ast.Tuple(elts=value.args, ctx=ast.Load())
    return value


def canonical_origin(owner, node):
    node = copy.deepcopy(node)
    if isinstance(node, ast.ClassDef):
        return node
    node.name, node.decorator_list, node.returns = "recipe", [], None
    if owner is not None:
        node.args.args = node.args.args[1:]
    for ret in own_returns(node.body):
        ret.value = unwrap(ret.value)
    return node


def canonical_recipe(node, origin, owner, siblings):
    node, problems = copy.deepcopy(node), []
    if isinstance(node, ast.ClassDef) or isinstance(origin, ast.ClassDef):
        return node, problems
    node.name, node.returns = "recipe", None
    if node.args.args and origin.args.args:
        local, upstream = node.args.args[0].arg, origin.args.args[0].arg
        for n in ast.walk(node):
            if isinstance(n, ast.arg) and n.arg == local:
                n.arg = upstream
            elif isinstance(n, ast.Name) and n.id == local:
                n.id = upstream
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in siblings:
            cls, _, method = siblings[n.func.id].rpartition(".")
            if owner is None or cls not in [owner.name] + [ast.unparse(b) for b in owner.bases]:
                problems.append(f"calls {n.func.id}, but {cls} is not the class of the origin nor one of its bases")
            n.func = ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr=method, ctx=ast.Load())
    return node, problems


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def upstream_source(clone, commit, source):
    result = subprocess.run(["git", "-C", clone, "show", f"{commit}:{source}"], capture_output=True, text=True)
    return parse(result.stdout, source) if result.returncode == 0 else None


def local_source(local_dir, file):
    path = os.path.join(local_dir, file + ".py")
    return parse(read(path), path) if os.path.isfile(path) else None


def compare(name, recipe, origin_module, local_module, siblings):
    symbol, commit, delta = recipe["symbol"], recipe["commit"], recipe["local_delta"]
    local_name = name.split(".", 1)[1]
    owner, origin = find(origin_module, symbol) if origin_module is not None else (None, None)
    if origin is None:
        return [f"{symbol} is missing in {recipe['source']} at {commit}"]
    node = find(local_module, local_name)[1] if local_module is not None else None
    if node is None:
        return [f"{local_name} is missing in {name.split('.', 1)[0]}.py"]
    if hashlib.sha256(ast.unparse(origin).encode("utf-8")).hexdigest() != recipe["body_hash"]:
        return [f"body_hash is not the hash of {symbol} at {commit}"]
    expected = canonical_origin(owner, origin)
    actual, problems = canonical_recipe(node, expected, owner, siblings)
    same = ast.dump(expected) == ast.dump(actual)
    local_hash = hashlib.sha256(ast.unparse(actual).encode("utf-8")).hexdigest()
    if delta is None:
        if not same:
            diff = difflib.unified_diff(ast.unparse(expected).splitlines(), ast.unparse(actual).splitlines(), lineterm="", n=0)
            problems.append(f"differs from {symbol} at {commit} and local_delta is null: " + " | ".join(list(diff)[2:8]))
    elif not isinstance(delta, dict) or sorted(delta) != ["hash", "note"]:
        problems.append('local_delta must be null or {"note": ..., "hash": ...}')
    elif same:
        problems.append(f"local_delta is declared but the recipe matches {symbol} at {commit}")
    elif delta["hash"] != local_hash:
        problems.append(f"the difference from {symbol} is not the declared local_delta (now {local_hash})")
    return problems


def local(recipe):
    return recipe.get("kind") == "local"


def compare_local(name, recipe, recipes, local_module):
    file, local_name = name.split(".", 1)
    copied = [key for key in KEYS if key in recipe and key != "body_hash"]
    if copied:
        return [f"is a local function and also registered as a copy ({', '.join(copied)})"]
    missing = [key for key in LOCAL_KEYS if key not in recipe]
    if missing:
        return [f"lacks {', '.join(missing)}"]
    node = find(local_module, local_name)[1] if local_module is not None else None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [f"{local_name} is missing in {file}.py"]
    problems, source_hash = [], hashlib.sha256(ast.unparse(node).encode("utf-8")).hexdigest()
    if source_hash != recipe["body_hash"]:
        problems.append(f"the source of {local_name} is not the one of body_hash (now {source_hash})")
    called = {f"{file}.{n.func.id}" if isinstance(n.func, ast.Name) else ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
    if not recipe["calls"]:
        problems.append("calls no copy")
    for call in recipe["calls"]:
        if call not in recipes or local(recipes[call]):
            problems.append(f"calls {call}, which is not a copy in the contract")
        elif call not in called:
            problems.append(f"does not call {call}")
    return problems


def verify_local(recipes, local_dir=RECIPES):
    # the local functions, checked against every recipe of the contract: no clone needed
    modules = {}
    for name, recipe in sorted(recipes.items()):
        if not local(recipe):
            continue
        file = name.split(".", 1)[0]
        if file not in modules:
            modules[file] = local_source(local_dir, file)
        problems = compare_local(name, recipe, recipes, modules[file])
        for problem in problems:
            yield "red", f"{name}: {problem}"
        if not problems:
            yield "ok", f"{name} is local, its source matches body_hash and it calls {', '.join(recipe['calls'])}"


def verify(clone, recipes, local_dir=RECIPES):
    origins, locals_by_file, siblings = {}, {}, {}
    for name, recipe in recipes.items():
        if "." in recipe.get("symbol", ""):
            siblings.setdefault(name.split(".", 1)[0], {})[name.split(".", 1)[1]] = recipe["symbol"]
    for name, recipe in sorted(recipes.items()):
        if local(recipe):
            continue
        missing = [key for key in KEYS if key not in recipe]
        if missing:
            yield "red", f"{name} lacks {', '.join(missing)}"
            continue
        file = name.split(".", 1)[0]
        key = (recipe["commit"], recipe["source"])
        if key not in origins:
            origins[key] = upstream_source(clone, *key)
        if file not in locals_by_file:
            locals_by_file[file] = local_source(local_dir, file)
        problems = compare(name, recipe, origins[key], locals_by_file[file], siblings.get(file, {}))
        for problem in problems:
            yield "red", f"{name}: {problem}"
        if not problems:
            delta = recipe["local_delta"]
            yield "ok", f"{name} matches {recipe['symbol']} at {recipe['commit']}" + (f" with local_delta: {delta['note']}" if delta else "")
    yield from verify_local(recipes, local_dir)


def main():
    parser = argparse.ArgumentParser(prog="recipes_check.py", description="Compare every recipe of modules_forge/comfy_recipes with the upstream body it was copied from, and every local function with the hash of its source")
    parser.add_argument("--clone", required=True, help="ComfyUI clone with the commit of every recipe, never fetched")
    args = parser.parse_args()
    with open(CONTRACT, encoding="utf-8") as f:
        recipes = json.load(f).get("recipes", {})
    problems = 0
    for level, message in verify(os.path.abspath(args.clone), recipes):
        problems += level != "ok"
        print(f"{level.upper():<7}{message}")
    functions = sum(local(recipe) for recipe in recipes.values())
    print(f"recipes_check: {len(recipes) - functions} recipes, {functions} local functions, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
