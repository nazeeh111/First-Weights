"""Build versioned distributions from a clean, already reviewed Git checkout."""
from pathlib import Path
import datetime
import hashlib
import io
import json
import re
import subprocess
import zipfile

root = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.check_output(args, cwd=root, text=True).strip()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def committed_files(sha):
    # Read blobs from the selected commit, including dotfiles. Git status can
    # omit ignored paths, skip-worktree entries or files marked assume-unchanged.
    listing = subprocess.check_output(["git", "ls-tree", "-r", "-z", sha], cwd=root)
    entries = []
    for line in listing.rstrip(b"\0").split(b"\0"):
        header, path = line.split(b"\t", 1)
        mode, kind, oid = header.split()
        require(kind == b"blob" and mode in (b"100644", b"100755"), "Only regular files may ship")
        entries.append((path.decode(), oid))
    batch = b"".join(oid + b"\n" for _, oid in entries)
    stream = io.BytesIO(subprocess.check_output(["git", "cat-file", "--batch"], cwd=root, input=batch))
    for path, oid in entries:
        returned, kind, length = stream.readline().split()
        require(oid == returned and kind == b"blob", "Unexpected Git object for " + path)
        data = stream.read(int(length))
        require(len(data) == int(length) and stream.read(1) == b"\n", "Incomplete Git object for " + path)
        yield path, data
    require(not stream.read(1), "Unexpected trailing objects")


def standalone(files):
    manifest = {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}
    html = subprocess.check_output(["node", "scripts/offline.mjs", "--release"], cwd=root,
                                   input=json.dumps(manifest).encode())
    require(html.startswith(b"<!doctype html>") and b"connect-src 'none'" in html and
            html.rstrip().endswith(b"</html>"), "Unexpected standalone output")
    return html


def pack(entries, stamp):
    output = io.BytesIO()

    with zipfile.ZipFile(output, "w") as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name, stamp)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(output) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(entries), "Corrupt zip")
        for name, data in entries.items():
            require(archive.read(name) == data, "Archive changed " + name)

    return output.getvalue()


def build():
    require(run("git", "rev-parse", "--show-toplevel") == str(root), "Use the Git checkout")
    require(not run("git", "status", "--porcelain", "--untracked-files=no"), "Commit or restore tracked edits first")
    sha = run("git", "rev-parse", "HEAD")
    stamp = datetime.datetime.fromtimestamp(int(run("git", "log", "-1", "--format=%ct")),
                                             datetime.timezone.utc).timetuple()[:6]
    # The release never sweeps the working directory, local runs or checkpoints.
    files = {}
    for path, data in committed_files(sha):
        p = Path(path)
        allowed = {"docs", "examples", "native", "research", "results", "scripts", "tests", ".github",
                   "CREDITS.md", "README.md", "CONTRIBUTING.md", "LICENSE", ".gitignore", "package.json"}
        require(p.parts[0] in allowed and ".." not in p.parts and not p.is_absolute(), "Unexpected path " + path)
        require(not any(part.startswith(".env") or part in {"work", "node_modules", "__pycache__"}
                        for part in p.parts), "Unexpected local path")
        require(not re.search(r"(?:private|local|\.fw|\.lesson|\.features|\.fwproject|\.fwmodel|\.fwsequence|\.examples|\.predict)\.|(?:^|/)(?:probes|trace)\.json$|\.(?:pt|bin|pth|gguf|safetensors)$",
                              path, re.I), "Possible private fixture " + path)
        source = root / p
        require(source.is_file() and source.resolve() == source, "Only regular files may ship")
        require(data == source.read_bytes(), "Tracked file differs from the commit at " + path)
        require(not re.search(rb"(/(?:Users|private/var)/|gh[porsu]_\w{15}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-proj-\w{12}|Bearer [A-Za-z0-9_-]{20})",
                              data), "Possible local or sensitive content in " + path)
        files[path] = data
    version = json.loads(files["package.json"])["version"]
    require(re.fullmatch(r"\d+\.\d+\.\d+", version), "Invalid version")
    out = root / "work" / ("release-v" + version + "-" + sha[:8])
    require(not out.exists(), "A bundle already exists for this commit")
    out.parent.mkdir(exist_ok=True)
    # Build and verify in memory. Publishing creates only the four deliverables.
    # Directory moves and deleting a temporary Git workflow tree can be blocked
    # on managed devices. Exclusive writes also preserve earlier builds.
    packages = {f"first-weights-{version}.html": standalone(files)}
    site = {name[5:]: data for name, data in files.items() if name.startswith("docs/")}
    site["LICENSE"] = files["LICENSE"]
    credits = files["CREDITS.md"].decode().replace("(docs/assets/", "(assets/")
    for folder in ("research", "native"):
        credits = credits.replace("("+folder+"/", f"(https://github.com/nazeeh111/First-Weights/blob/{sha}/{folder}/")
    site["CREDITS.md"] = credits.encode()
    packages[f"first-weights-site-{version}.zip"] = pack(site, stamp)
    packages[f"first-weights-lab-{version}.zip"] = pack(
        {f"First-Weights-{version}/"+k: v for k, v in files.items()}, stamp)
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
    inputs = {name: files[f"docs/runs/{name}.json"].decode() for name in ("vela", "lunar")}
    lessons = json.loads(subprocess.check_output(
        ["node", "scripts/export-lessons.mjs"], cwd=root, input=json.dumps(inputs).encode()))
    require(set(lessons) == {"vela.lesson.json", "lunar-135m.lesson.json", "lunar-1.7b.lesson.json"},
            "Unexpected public lesson")
    for name, text in lessons.items():
        require(json.loads(text)["format"] == "first-weights/lesson-1", "Invalid adapter checkpoint")
        recordings[name] = text.encode()
    # Generate only the authored inbox examples from the committed fixture.
    # Refuse any per-user artifact in the source tree, even if force-added.
    examples = json.loads(subprocess.check_output(
        ["node", "scripts/export-inbox.mjs"], cwd=root, input=files["results/inbox.json"]))
    names = {"inbox.fwproject.json", "support-inbox.csv", "inbox-metrics.csv"}
    names.update(f"inbox-{model}.{suffix}" for model in ("transformer", "bayes")
                 for suffix in ("html", "fwmodel.json", "predict.mjs"))
    require(set(examples) == names, "Unknown starter file")
    for name, text in examples.items():
        recordings["inbox/"+name] = text.encode("utf-8")
    recordings["README.txt"] = (b"Open *.fw.json in Files to restore a complete browser run.\n"
        b"Select Teach 1.7B > Open for *.lesson.json. These include both adapters and optimizer state.\n"
        b"Vela opens the reworded Earth sky question. Lunar files use the same question on both model sizes.\n"
        b"Use LoRA > Open trace for *.trace.json. Traces contain observations only.\n"
        b"To train or resume local adapters see native/README.md in the lab source.\n\n"
        b"In inbox, double-click either HTML to classify your own messages offline.\n"
        b"Use Build > Open with inbox.fwproject.json to rewind the transformer or fork a checkpoint.\n"
        b"The CSV contains the 144 invented support messages and the split assignments.\n"
        b"Import predict from a .predict.mjs module, or run classify.mjs predict on a .fwmodel.json file.\n")
    packages[f"recordings-{version}.zip"] = pack(recordings, stamp)
    require(run("git", "rev-parse", "HEAD") == sha and
            not run("git", "status", "--porcelain", "--untracked-files=no"), "Source changed during the build")
    out.mkdir()
    for name, data in sorted(packages.items()):
        with (out / name).open("xb") as stream:
            stream.write(data)
        require((out / name).read_bytes() == data, "Incomplete write of " + name)

    print("Verified", len(files), "tracked files at", sha)
    for item in sorted(out.iterdir()):
        print(hashlib.sha256(item.read_bytes()).hexdigest(), item.name)


if __name__ == "__main__":
    build()
