"""Build versioned distributions from a clean, already reviewed Git checkout."""
from pathlib import Path
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile

root = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.check_output(args, cwd=root, text=True).strip()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def pack(output, entries, stamp):
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name, stamp)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(output) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(entries), "Corrupt zip")
        for name, data in entries.items():
            require(archive.read(name) == data, "Archive changed " + name)


def build():
    require(run("git", "rev-parse", "--show-toplevel") == str(root), "Use the Git checkout")
    require(not run("git", "status", "--porcelain", "--untracked-files=no"), "Commit or restore tracked edits first")
    sha = run("git", "rev-parse", "HEAD")
    version = json.loads((root / "package.json").read_text())["version"]
    require(re.fullmatch(r"\d+\.\d+\.\d+", version), "Invalid version")
    stamp = datetime.datetime.fromtimestamp(int(run("git", "log", "-1", "--format=%ct")),
                                             datetime.timezone.utc).timetuple()[:6]
    tracked = run("git", "ls-files", "-z").rstrip("\0").split("\0")
    # The release never sweeps the working directory, local runs or checkpoints.
    files = {}
    for path in tracked:
        p = Path(path)
        allowed = {"docs", "native", "research", "results", "scripts", "tests", ".github",
                   "CREDITS.md", "README.md", "CONTRIBUTING.md", "LICENSE", ".gitignore", "package.json"}
        require(p.parts[0] in allowed and ".." not in p.parts and not p.is_absolute(), "Unexpected path " + path)
        require(not any(part.startswith(".env") or part in {"work", "node_modules", "__pycache__"}
                        for part in p.parts), "Unexpected local path")
        require(not re.search(r"(?:private|local|\.fw)\.|(?:^|/)(?:probes|trace)\.json$|\.(?:pt|bin|pth|gguf|safetensors)$",
                              path, re.I), "Possible private fixture " + path)
        source = root / p
        require(source.is_file() and source.resolve() == source, "Only regular files may ship")
        data = source.read_bytes()
        require(not re.search(rb"(/(?:Users|private/var)/|gh[porsu]_\w{15}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-proj-\w{12}|Bearer [A-Za-z0-9_-]{20})",
                              data), "Possible local or sensitive content in " + path)
        files[path] = data
    out = root / "work" / ("release-v" + version + "-" + sha[:8])
    require(not out.exists(), "A bundle already exists for this commit")
    out.parent.mkdir(exist_ok=True)
    # Build in a fresh tree so even an untracked imported module cannot enter
    # the standalone HTML. Only the reviewed project sources are executed.
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        base = Path(temporary)
        for name, data in files.items():
            dest = base / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        subprocess.run(["node", "scripts/offline.mjs"], cwd=base, check=True)
        stage = base / "packages"
        stage.mkdir()
        shutil.copyfile(base / "work/first-weights.html", stage / f"first-weights-{version}.html")
        site = {name[5:]:data for name, data in files.items() if name.startswith("docs/")}
        site["LICENSE"] = files["LICENSE"]
        credits = files["CREDITS.md"].decode().replace("(docs/assets/", "(assets/")
        for folder in ("research", "native"):
            credits = credits.replace("("+folder+"/", f"(https://github.com/nazeeh111/First-Weights/blob/{sha}/{folder}/")
        site["CREDITS.md"] = credits.encode()
        pack(stage / f"first-weights-site-{version}.zip", site, stamp)
        pack(stage / f"first-weights-lab-{version}.zip",
             {f"First-Weights-{version}/"+k:v for k,v in files.items()}, stamp)
        recordings = {}
        for name in ("copy", "flags", "conflict", "sky"):
            raw = files[f"docs/runs/{name}.json"]
            require(json.loads(raw)["body"]["config"]["privateText"] is False, "Recording marked private")
            recordings[name+".fw.json"] = raw
        for name in ("adapters", "scale", "badges"):
            raw = files[f"docs/runs/{name}.json"]
            trace = json.loads(raw)
            require(trace["format"] == "first-weights/lora-trace-1" and
                    trace["controlStep"] == trace["config"]["steps"], "Incomplete native recording")
            recordings[name+".trace.json"] = raw
        recordings["README.txt"] = (b"Open *.fw.json in Files to restore a complete browser run.\n"
            b"Use LoRA > Open trace for *.trace.json. Traces contain observations only.\n"
            b"To train or resume local adapters see native/README.md in the lab source.\n")
        pack(stage / f"recordings-{version}.zip", recordings, stamp)
        require(run("git", "rev-parse", "HEAD") == sha and
                not run("git", "status", "--porcelain", "--untracked-files=no"), "Source changed during the build")
        stage.rename(out)
    print("Verified", len(files), "tracked files at", sha)
    for item in sorted(out.iterdir()):
        print(hashlib.sha256(item.read_bytes()).hexdigest(), item.name)


if __name__ == "__main__":
    build()
