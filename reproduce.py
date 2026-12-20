"""One-file reproducibility driver for Windows, Linux and macOS.

It only uses the Python standard library to drive the process (NumPy is
imported to hash the cached arrays), so the same commands work
on the three systems:

    python reproduce.py all --profile review      # setup + datasets + run + verify
    python reproduce.py setup                    # .venv with pinned packages (needs internet)
    python reproduce.py check                    # print the environment actually in use
    python reproduce.py run --profile review      # run main.py with reproducibility settings
    python reproduce.py freeze --profile review   # author: write the reference manifest
    python reproduce.py verify --profile review   # reader: compare with the reference manifest
    python reproduce.py data --fetch             # download the public datasets (at the reference commits)
    python reproduce.py data                     # real datasets: what is present, where the rest comes from

On Windows use ``py reproduce.py ...`` if ``python`` is not on PATH.

What "reproducible" means here (three levels, all reported by ``verify``)
    1. Code      SHA-256 of every source file equals the manifest.
    2. Data      The simulated corpus is a pure function of fixed seeds.  Labels,
                 graphs and masks are compared exactly; telemetry is compared
                 after rounding to three decimals so that last-bit differences
                 of the C math library between systems cannot matter.
    3. Results   Classical models must match the reference within ``--tol-classical``
                 and neural models within ``--tol-neural`` (GPU kernels differ
                 between hardware, so bit-identical neural results are only
                 expected on the same machine and library versions).

    4. Real data The files converted from public datasets (``data_real/``) are hashed
                 byte by byte, their upstream git commit is recorded, and the detector's
                 outcome on each documented incident is compared.  A dataset that is not
                 on this machine is reported as a warning, never as a failure.

If the data hash differs on your system, copy the ``cache/<profile>_<hash>``
folder published with the article next to this file: ``main.py`` then loads it
instead of simulating, and everybody trains on identical arrays.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
TORCH_VERSION = "2.15.0"
TORCH_INDEX = {"cuda": "https://download.pytorch.org/whl/cu132",      # CUDA 13.2 builds
               "cpu": "https://download.pytorch.org/whl/cpu"}
SOURCES = ["config.py", "simulator.py", "data.py", "models.py", "neural.py", "engine.py", "rag.py", "realdata.py",
           "report.py", "main.py", "knowledge_base.json", "reproduce.py", "empirical_data_reference.json", "ruff.toml"]
CLASSICAL = {"LR", "RF", "HGB", "HGB-win"}        # CPU models: expected to match closely everywhere
REAL = ROOT / "data_real"

# Fixed empirical sources of the official STRATA protocol.
REFERENCE_COMMITS = {
    "qubic": "33c7473e98f593273a0e5dba6086f26f9283bc6b",
    "block-arrival-times": "1bb1c1b750dcc4633a54f01cbaaed8d789c3f4c0",
    "stale-blocks": "2b71614e7c85129aee7f6acfc767985226b53895",
}
# Public datasets read by realdata.py.  "git" entries can be cloned by "data --fetch".
DATASETS = [
    {"name": "qubic", "git": "https://github.com/shlee-lab/Qubic-selfish-mining-study",
     "what": "Monero, Qubic selfish-mining campaign of 2025: main-chain and orphan blocks",
     "gives": "data_real/xmr_qubic2025.csv"},
    {"name": "block-arrival-times", "git": "https://github.com/bitcoin-data/block-arrival-times",
     "what": "Bitcoin: arrival time of every block at several observer nodes (CC0)",
     "gives": "data_real/btc_arrivals.csv"},
    {"name": "stale-blocks", "git": "https://github.com/bitcoin-data/stale-blocks",
     "what": "Bitcoin: stale blocks observed on the network",
     "gives": "data_real/calibration/btc_stale_blocks.csv"},
    {"name": "kit", "url": "https://www.dsn.kastel.kit.edu/bitcoin/data.html",
     "what": "KIT DSN Bitcoin P2P monitoring: daily JSON snapshots (CC BY 4.0); download a few by hand",
     "gives": "data_real/calibration/btc_kit_propagation.csv"},
    {"name": "forks", "url": "https://bitquery.io/blog/attacker-stole-807k-etc-in-ethereum-classic-51-attack",
     "what": "Both branches of a reorganization as <chain>_<name>_main.csv and <chain>_<name>_stale.csv "
             "(Ethereum Classic 2020: ask Bitquery for the two datasets)",
     "gives": "data_real/<chain>_<name>.csv"},
    {"name": "mempool", "url": "https://data.mendeley.com/datasets/t2x25md2pj/1",
     "what": "Mempool time series or transaction logs as CSV",
     "gives": "data_real/calibration/mempool_load.csv"},
]
REPRO_ENV = {"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONUTF8": "1",
             "PYTORCH_ENABLE_MPS_FALLBACK": "1"}


# ==========================================================================
# Helpers
# ==========================================================================
def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def interpreter() -> str:
    """The virtual environment if it exists, otherwise the current interpreter."""
    vp = venv_python()
    return str(vp) if vp.exists() else sys.executable


def sh(cmd: Sequence[str | os.PathLike[str]], dry: bool = False, env: dict[str, str] | None = None) -> int:
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    if dry:
        return 0
    return subprocess.call([str(c) for c in cmd], cwd=str(ROOT), env=env)


def sha256_file(path: Path) -> str:
    """Hash of a text file with normalized line endings (git may convert them on Windows)."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def manifest_path(profile: str) -> Path:
    return ROOT / f"reproducibility_manifest_{profile}.json"


def pinned_requirements() -> list[str]:
    """Package pins of ``requirements.txt`` (comments and blank lines removed)."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


# ==========================================================================
# setup / check / run
# ==========================================================================
def cmd_setup(a) -> int:
    """Create ``.venv`` and install the pinned packages."""
    dry = a.dry_run
    print(f"[setup] {platform.system()} {platform.machine()}, Python {platform.python_version()}")
    minimum_python = (3, 11)
    if sys.version_info < minimum_python:
        print("[setup] Python 3.11 or newer is required (the reference results used 3.15.2).")
        return 1
    if not VENV.exists() and sh([sys.executable, "-m", "venv", VENV], dry):
        return 1
    py = venv_python()
    sh([py, "-m", "pip", "install", "--upgrade", "pip"], dry)
    backend = a.backend
    if backend == "auto":
        backend = "default" if platform.system() == "Darwin" else ("cuda" if has_nvidia() else "cpu")
    cmd = [py, "-m", "pip", "install", f"torch=={TORCH_VERSION}"]
    if backend in TORCH_INDEX:
        cmd += ["--index-url", TORCH_INDEX[backend]]
    print(f"[setup] PyTorch {TORCH_VERSION}, backend: {backend}")
    if sh(cmd, dry):
        print("[setup] PyTorch could not be installed; see https://pytorch.org/get-started/locally/")
        return 1
    # One package at a time and wheels only: a pin without a wheel for this Python is the only one
    # that is relaxed, and nothing is compiled from source (that needs the Python headers).
    relaxed = []
    for pin in pinned_requirements():
        if pin.startswith("torch"):
            continue                                      # installed above from its own index
        if sh([py, "-m", "pip", "install", "--only-binary", ":all:", pin], dry):
            loose = pin.replace("==", ">=")
            print(f"[setup] {pin} has no wheel for this Python; installing {loose}")
            if sh([py, "-m", "pip", "install", "--only-binary", ":all:", loose], dry):
                return 1
            relaxed.append(pin)
    if relaxed:
        print(f"[setup] installed newer versions of: {', '.join(relaxed)} (see 'python reproduce.py check')")
    if not dry:
        lock = subprocess.run([str(py), "-m", "pip", "freeze"], check=False, capture_output=True, text=True).stdout
        (ROOT / "csv").mkdir(exist_ok=True)
        name = f"requirements_lock_{platform.system().lower()}_{platform.machine().lower()}.txt"
        (ROOT / "csv" / name).write_text(lock, encoding="utf-8")
        print(f"[setup] exact versions written to csv/{name}")
    return 0


def environment() -> dict:
    """Environment of the interpreter that runs the experiments."""
    code = ("import json,platform,sys\n"
            "out={'python':platform.python_version(),'system':platform.system(),'release':platform.release(),"
            "'machine':platform.machine(),'implementation':platform.python_implementation()}\n"
            "for m in ('numpy','scipy','pandas','sklearn','matplotlib','torch'):\n"
            "    try:\n"
            "        out[m]=__import__(m).__version__\n"
            "    except Exception as e:\n"
            "        out[m]='missing'\n"
            "try:\n"
            "    import torch\n"
            "    out['cuda']=torch.version.cuda if torch.cuda.is_available() else None\n"
            "    out['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None\n"
            "    out['mps']=bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())\n"
            "except Exception:\n"
            "    pass\n"
            "print(json.dumps(out))\n")
    res = subprocess.run([interpreter(), "-c", code], check=False, capture_output=True, text=True, cwd=str(ROOT))
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):                  # the interpreter printed no JSON line
        return {"error": (res.stderr or res.stdout).strip()[-400:]}


def cmd_check() -> int:
    env = environment()
    print(f"[check] interpreter: {interpreter()}")
    for k, v in env.items():
        print(f"  {k:15s} {v}")
    want = {"python": "3.15.2", "torch": TORCH_VERSION}
    for k, v in want.items():
        got = str(env.get(k, "missing")).split("+")[0]
        if got != v:
            print(f"[check] note: {k} is {got}; the reference results used {v}")
    missing = [m for m in ("numpy", "scipy", "pandas", "sklearn", "matplotlib") if env.get(m) == "missing"]
    if missing:
        print(f"[check] missing packages: {missing}; run 'python reproduce.py setup'")
        return 1
    return 0


def validate_empirical(allow_missing: bool = False) -> None:
    """Enforce the frozen source and derived CSV inventory for Review."""
    reference = json.loads((ROOT / "empirical_data_reference.json").read_text(encoding="utf-8"))
    if reference["sources"] != {name: {"commit": commit} for name, commit in REFERENCE_COMMITS.items()}:
        raise ValueError("Empirical reference commits differ from the protocol.")
    src = REAL / "sources"
    if {p.name for p in src.iterdir() if p.is_dir()} != set(REFERENCE_COMMITS) or missing_datasets():
        raise ValueError("Invalid empirical source inventory or revision.")
    expected = reference["files"] | reference["sidecars"]
    found = {p.relative_to(ROOT).as_posix() for p in (*REAL.glob("*.csv"), *REAL.glob("*.json"),
                                                     *(REAL / "calibration").glob("*.csv"))}
    if found - set(expected) or (not allow_missing and found != set(expected)):
        raise ValueError("Empirical CSV inventory differs from the protocol.")
    for name in found:
        path = ROOT / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected[name]["sha256"] or path.stat().st_size != expected[name]["bytes"]:
            raise ValueError(f"Empirical hash mismatch: {name}")


def cmd_run(a) -> int:
    absent = missing_datasets()
    if absent and a.profile != "smoke" and (not a.stages or "real" in a.stages.split(",")):
        print(f"[run] Missing or modified required datasets: {', '.join(absent)}")
        print("[run] Validate them with 'python reproduce.py data'.")
        return 1
    if a.profile == "review" and (not a.stages or "real" in a.stages.split(",")):
        validate_empirical(allow_missing=True)
    env = dict(os.environ, **REPRO_ENV)
    if a.strict:      # single-threaded numerics: slower, removes thread-order effects
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cmd = [interpreter(), ROOT / "main.py", "--profile", a.profile]
    if a.stages:
        cmd += ["--stages", a.stages]
    if a.force:
        cmd += ["--force"]
    if a.device:
        cmd += ["--device", a.device]
    return sh(cmd, env=env)


# ==========================================================================
# manifest
# ==========================================================================
HASH_CODE = """
import hashlib, json, sys
from pathlib import Path
import numpy as np
out = {}
for d in sorted(Path(sys.argv[1]).glob(sys.argv[2] + "_*")):
    if not d.is_dir():
        continue
    for f in sorted(d.glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            exact = hashlib.sha256()
            for key in ("y", "node_y", "adj", "mask"):
                exact.update(np.ascontiguousarray(z[key]).astype("<i8").tobytes())
            rounded = hashlib.sha256()
            for key in ("G", "X"):
                q = np.round(z[key].astype(np.float64) * 1000.0).astype("<i8")
                rounded.update(np.ascontiguousarray(q).tobytes())
            out[d.name + "/" + f.stem] = {"labels": exact.hexdigest(), "telemetry": rounded.hexdigest(),
                                          "simulations": int(z["y"].shape[0])}
print(json.dumps(out))
"""


def _dataset_hashes(profile: str) -> dict:
    """Exact hash of labels/graphs and rounded hash of the telemetry of every split.

    NumPy is needed to read the cached arrays, so the hashing runs in the interpreter of the
    experiments (``.venv`` when it exists); this script itself keeps to the standard library.
    """
    res = subprocess.run([interpreter(), "-c", HASH_CODE, str(ROOT / "cache"), profile], check=False,
                         capture_output=True, text=True, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"[reproduce] could not hash the cached data with {interpreter()}:\n"
                         f"{res.stderr.strip()[-600:]}\nRun 'python reproduce.py setup' first.")
    return json.loads(res.stdout.strip().splitlines()[-1]) if res.stdout.strip() else {}


def _rows(path: Path) -> list[dict[str, str]]:
    """Rows of a CSV file as text (standard library only: this script also runs before ``setup``)."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _flag(text: str) -> bool:
    return text.strip().lower() in ("true", "1", "1.0")


def _result_summary(profile: str) -> dict:
    """Mean Macro-F1 on the test split of every (stage, task, model)."""
    out = {}
    for stage in ("main", "ablation"):
        path = ROOT / "csv" / f"results_{stage}_{profile}.csv"
        if not path.exists():
            continue
        groups: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in _rows(path):
            if row["split"] == "test":
                groups.setdefault((row["task"], row["model"]), []).append(row)
        for (task, model), rows in sorted(groups.items()):
            scores = [float(row["macro_f1"]) for row in rows if row["macro_f1"] not in ("", "nan")]
            mean = math.fsum(scores) / len(scores)
            sd = math.sqrt(math.fsum((x - mean) ** 2 for x in scores) / len(scores))
            flags = [row["deterministic"] for row in rows if row.get("deterministic", "") != ""]
            out[f"{stage}|{task}|{model}"] = {
                "macro_f1": round(mean, 6), "sd": round(sd, 6), "seeds": len({row["seed"] for row in rows}),
                "deterministic": _flag(rows[0].get("deterministic", "")) if flags else False}
    return out


def _git_commit(folder: Path) -> str:
    if not (folder / ".git").exists():
        return ""
    try:
        return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], check=False, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):     # git missing or not answering
        return ""


def _real_data() -> dict:
    """Byte hashes of the converted real files and provenance of the raw datasets."""
    files = {}
    if REAL.exists():
        found = [*REAL.glob("*.csv"), *REAL.glob("*.json"), *(REAL / "calibration").glob("*.csv")]
        for f in sorted(found):
            files[f.relative_to(REAL).as_posix()] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
    sources = {}
    src = REAL / "sources"
    if src.exists():
        for d in sorted(x for x in src.iterdir() if x.is_dir()):
            content = [f for f in d.rglob("*") if f.is_file() and ".git" not in f.parts]
            sources[d.name] = {"commit": _git_commit(d), "files": len(content),
                               "bytes": int(sum(f.stat().st_size for f in content))}
    return {"files": files, "sources": sources}


def _real_results(profile: str) -> dict:
    """Outcome of the header-only detector on every real file and scope."""
    path = ROOT / "csv" / f"real_summary_{profile}.csv"
    out = {}
    if path.exists():
        for row in _rows(path):
            if _flag(row["real"]):
                key = f"{row['file']}|{row['scope']}"
                if row.get("protocol"):
                    key = f"{row['file']}|{row['protocol']}|{row['scope']}"
                out[key] = {
                    "detected": _flag(row["detected"]), "delay_blocks": int(float(row["delay_blocks"])),
                    "share_flagged": round(float(row["share_flagged"] or "nan"), 6), "detector": row["detector"]}
    return out


def build_manifest(profile: str) -> dict:
    return {"profile": profile, "environment": environment(),
            "code": {f: sha256_file(ROOT / f) for f in SOURCES if (ROOT / f).exists()},
            "data": _dataset_hashes(profile), "results": _result_summary(profile),
            "real_data": _real_data(), "real_results": _real_results(profile)}


def _pinned_commits(profile: str) -> dict[str, str]:
    """Return fixed dataset commits and validate any reference manifest."""
    path = manifest_path(profile)
    commits = dict(REFERENCE_COMMITS)

    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        sources = manifest.get("real_data", {}).get("sources", {})

        for name, expected in commits.items():
            recorded = sources.get(name, {}).get("commit")

            if recorded and recorded != expected:
                raise ValueError(
                    f"{name}: manifest commit {recorded} "
                    f"differs from reference {expected}"
                )

    return commits


def _source_valid(folder: Path, expected: str) -> bool:
    """Validate the revision and cleanliness of a research repository."""
    if _git_commit(folder) != expected:
        return False

    result = subprocess.run(
        [
            "git", "-C", str(folder),
            "status", "--porcelain",
            "--untracked-files=all",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    return result.returncode == 0 and not result.stdout.strip()


def _checkout(folder: Path, url: str, commit: str, dry: bool) -> int:
    """Download an exact revision without overwriting existing sources."""
    if folder.exists():
        print(f"[data] Refusing to overwrite existing repository: {folder}")
        return 1

    if not dry:
        folder.mkdir(parents=True)

    if sh(["git", "-C", folder, "init", "--quiet"], dry):
        return 1

    if sh(["git", "-C", folder, "remote", "add", "origin", url], dry):
        return 1

    if sh(["git", "-C", folder, "fetch", "--depth", "1", "origin", commit], dry):
        return 1

    return sh(
        ["git", "-C", folder, "checkout", "--quiet", "--detach", "FETCH_HEAD"],
        dry,
    )


def cmd_data(a) -> int:
    """Inspect or download the fixed empirical sources of STRATA."""
    src = REAL / "sources"
    fetch = bool(getattr(a, "fetch", False))
    dry = bool(getattr(a, "dry_run", False))
    pinned = _pinned_commits(getattr(a, "profile", "review"))
    rc = 0

    print("=== REQUIRED EMPIRICAL DATASETS ===")

    for dataset in DATASETS:
        name = dataset["name"]

        if name not in pinned:
            continue

        folder = src / name
        expected = pinned[name]

        print(f"\\n{name}: {dataset['what']}")
        print(f"  repository: {dataset['git']}")
        print(f"  reference:  {expected}")

        if fetch and not folder.exists():
            if _checkout(folder, dataset["git"], expected, dry):
                print("  [FAIL] Download failed.")
                rc = 1
                continue

            if dry:
                print("  [PLAN] Exact revision download.")
                continue

        if _source_valid(folder, expected):
            print("  [PASS] Reference revision; clean working tree.")
        else:
            current = _git_commit(folder) or "missing"
            print(f"  [FAIL] Missing or modified source: {current}")
            rc = 1

        print(f"  output: {dataset['gives']}")

    print("\\n=== OPTIONAL EXTENSIONS (NOT REQUIRED) ===")

    for dataset in DATASETS:
        name = dataset["name"]

        if name in pinned:
            continue

        folder = src / name
        present = folder.exists() and any(
            item.is_file() for item in folder.rglob("*")
        )

        state = "present" if present else "not installed"
        print(f"  {name}: {state}")
        print(f"    {dataset['url']}")

    print("\\nOptional extensions are not part of the reference protocol.")

    if rc == 0 and not dry:
        print("[PASS] All required empirical sources validated.")

    return rc


def missing_datasets() -> list[str]:
    """Return absent or modified mandatory empirical repositories."""
    return [
        name
        for name, expected in REFERENCE_COMMITS.items()
        if not _source_valid(REAL / "sources" / name, expected)
    ]


def _validate_review_results() -> None:
    """Check the expected experiment grid, not just the presence of a cache."""
    from config import ABLATIONS, ALL_MODELS, REGIMES_OOD, TRAIN_SEEDS

    splits = {"test", "test_normal", *REGIMES_OOD, "cov8", "cov4"}
    for stage, tasks, models in (("main", ("general", "early"), ALL_MODELS),
                                 ("ablation", ("early",), ABLATIONS)):
        rows = _rows(ROOT / "csv" / f"results_{stage}_review.csv")
        expected = {(task, model, str(seed), split) for task in tasks for model in models
                    for seed in TRAIN_SEEDS for split in splits}
        actual = [(r["task"], r["model"], r["seed"], r["split"]) for r in rows]
        if set(actual) != expected or len(actual) != len(expected):
            raise ValueError(f"Incomplete or duplicate Review grid: {stage}")
    rows = _rows(ROOT / "csv" / "zeroday_review.csv")
    expected_shots = {(attack, str(seed), str(shot)) for attack in ("STUB", "FAW", "ECL", "TW", "FLOOD")
                      for seed in TRAIN_SEEDS for shot in (0, 1, 2, 5, 10)}
    actual_shots = [(r["held_out"], r["seed"], r["shots"]) for r in rows]
    if set(actual_shots) != expected_shots or len(actual_shots) != len(expected_shots):
        raise ValueError("Incomplete or duplicate few-shot grid.")
    real = _rows(ROOT / "csv" / "real_summary_review.csv")
    incident_info = json.loads((REAL / "xmr_qubic2025.json").read_text(encoding="utf-8"))
    expected_scopes = {inc["name"] for inc in incident_info["incidents"]} | {"outside incidents"}
    for protocol in ("retrospective", "timestamp_only"):
        scopes = [r["scope"] for r in real if r["file"] == "xmr_qubic2025.csv" and r.get("protocol") == protocol]
        if not expected_scopes.issubset(scopes) or len(scopes) != len(set(scopes)):
            raise ValueError(f"Incomplete or duplicate Monero scopes: {protocol}")
    if not any(r["file"] == "btc_arrivals.csv" and r.get("protocol") == "reference" for r in real):
        raise ValueError("Bitcoin reference scoring is missing.")
    for name in ("tab11_robustness", "tab15_few_shot_memory", "tab17_localization", "tab20_real_chains"):
        if not (ROOT / "tables" / f"{name}.md").is_file():
            raise ValueError(f"Missing report: {name}")


def cmd_freeze(a) -> int:
    if a.profile == "review":
        validate_empirical()
        _validate_review_results()
    m = build_manifest(a.profile)
    if a.profile == "review" and len(m["data"]) != 12:
        raise ValueError("Unexpected Review cache inventory; inspect cached splits.")
    if not m["data"]:
        print("[freeze] no cached dataset found; run the pipeline first")
        return 1
    manifest_path(a.profile).write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"[freeze] {manifest_path(a.profile).name}: {len(m['code'])} files, {len(m['data'])} splits, "
          f"{len(m['results'])} result rows, {len(m['real_data']['files'])} real-data files, "
          f"{len(m['real_results'])} real-data outcomes")
    return 0


def cmd_verify(a) -> int:
    ref_path = manifest_path(a.profile)
    if not ref_path.exists():
        print(f"[verify] {ref_path.name} not found. The authors create it with 'python reproduce.py freeze'.")
        return 1
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    cur = build_manifest(a.profile)
    lines, fails, warns = [], 0, 0

    def add(level: str, item: str, detail: str) -> None:
        nonlocal fails, warns
        fails += level == "FAIL"
        warns += level == "WARN"
        lines.append(f"| {level} | {item} | {detail} |")

    # 1. code
    for f, h in ref["code"].items():
        got = cur["code"].get(f)
        add("PASS" if got == h else "FAIL", f"code: {f}", "identical" if got == h else "file differs from the reference")
    # 2. data
    for key, h in ref["data"].items():
        got = cur["data"].get(key)
        if got is None:
            add("WARN", f"data: {key}", "split not generated on this machine")
        elif got["labels"] != h["labels"]:
            add("FAIL", f"data: {key}", "labels differ: the simulation followed another trajectory")
        elif got["telemetry"] != h["telemetry"]:
            add("WARN", f"data: {key}", "same labels, telemetry differs beyond the third decimal")
        else:
            add("PASS", f"data: {key}", f"{h['simulations']} simulations identical")
    # 3. results
    for key, r in ref["results"].items():
        got = cur["results"].get(key)
        if got is None:
            add("WARN", f"result: {key}", "not computed on this machine")
            continue
        tol = a.tol_classical if key.rsplit("|", 1)[-1] in CLASSICAL else a.tol_neural
        diff = abs(got["macro_f1"] - r["macro_f1"])
        add("PASS" if diff <= tol else "FAIL", f"result: {key}",
            f"Macro-F1 {got['macro_f1']:.4f} vs {r['macro_f1']:.4f} (|diff| {diff:.4f}, tolerance {tol})")
    # 4. real data (a dataset that is absent here is a warning: it has to be downloaded separately)
    ref_real, cur_real = ref.get("real_data", {}), cur["real_data"]
    for name, h in ref_real.get("files", {}).items():
        got = cur_real["files"].get(name)
        if got is None:
            add("WARN", f"real data: {name}", "not on this machine (python reproduce.py data)")
        else:
            same = got["sha256"] == h["sha256"]
            add("PASS" if same else "FAIL", f"real data: {name}",
                "identical" if same else "file differs from the one used by the authors")
    for name, h in ref_real.get("sources", {}).items():
        got = cur_real["sources"].get(name)
        if got is not None and h.get("commit") and got.get("commit") and got["commit"] != h["commit"]:
            add("WARN", f"real source: {name}", f"upstream commit {got['commit'][:12]} instead of {h['commit'][:12]}")
    for key, r in ref.get("real_results", {}).items():
        got = cur["real_results"].get(key)
        if got is None:
            add("WARN", f"real result: {key}", "not computed on this machine")
            continue
        diff = abs(got["share_flagged"] - r["share_flagged"]) if r["share_flagged"] == r["share_flagged"] else 0.0
        ok = got["detected"] == r["detected"] and diff <= a.tol_real
        add("PASS" if ok else "FAIL", f"real result: {key}",
            f"detected {got['detected']} vs {r['detected']}, flagged share {got['share_flagged']:.3f} vs "
            f"{r['share_flagged']:.3f} (tolerance {a.tol_real})")
    env_ref, env_cur = ref.get("environment", {}), cur["environment"]
    changed = [f"{k}: {env_ref.get(k)} -> {env_cur.get(k)}" for k in sorted(set(env_ref) | set(env_cur))
               if env_ref.get(k) != env_cur.get(k)]
    head = [f"# Reproducibility report ({a.profile})", "",
            (f"Reference: {env_ref.get('system')} {env_ref.get('machine')}, Python {env_ref.get('python')}, "
            f"NumPy {env_ref.get('numpy')}, PyTorch {env_ref.get('torch')}"), "",
            (f"This machine: {env_cur.get('system')} {env_cur.get('machine')}, Python {env_cur.get('python')}, "
            f"NumPy {env_cur.get('numpy')}, PyTorch {env_cur.get('torch')}"), "",
            "Environment differences: " + ("; ".join(changed) if changed else "none"), "",
            f"**{sum(1 for ln in lines if ln.startswith('| PASS'))} passed, {warns} warnings, {fails} failed**", "",
            "| Status | Item | Detail |", "|---|---|---|"]
    out = ROOT / "csv" / f"reproducibility_report_{a.profile}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    for ln in lines:
        if not ln.startswith("| PASS") or a.verbose:
            print(" ", ln)
    print(f"[verify] {sum(1 for ln in lines if ln.startswith('| PASS'))} passed, {warns} warnings, {fails} failed"
          f" -> csv/{out.name}")
    return 1 if fails else 0


def cmd_all(a) -> int:
    if not venv_python().exists() and not a.no_setup and cmd_setup(a):
        return 1
    cmd_check()
    a.fetch = not a.no_fetch
    if cmd_data(a):
        print("[all] Required empirical sources failed validation.")
        return 1
    if cmd_run(a):
        return 1
    if manifest_path(a.profile).exists():
        return cmd_verify(a)
    print("[all] no reference manifest for this profile: nothing to compare against "
          "(create one with 'python reproduce.py freeze').")
    return 0


def _profile_options(parser: argparse.ArgumentParser, with_run: bool = False) -> None:
    parser.add_argument("--profile", default="review", choices=["smoke", "fast", "review"])
    if with_run:
        parser.add_argument("--stages", default="")
        parser.add_argument("--device", default="")
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--strict", action="store_true", help="single-threaded numerics")


def _setup_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "cpu", "default"])
    parser.add_argument("--dry-run", action="store_true")


def _tolerance_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tol-classical", type=float, default=0.005)
    parser.add_argument("--tol-neural", type=float, default=0.03)
    parser.add_argument("--tol-real", type=float, default=0.02)
    parser.add_argument("--verbose", action="store_true")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    setup = sub.add_parser("setup", help="create .venv and install pinned packages")
    _setup_options(setup)
    sub.add_parser("check", help="show the environment in use")
    _profile_options(sub.add_parser("run", help="run the pipeline"), with_run=True)
    _profile_options(sub.add_parser("freeze", help="write the reference manifest"))
    verify = sub.add_parser("verify", help="compare this machine with the reference manifest")
    _profile_options(verify)
    _tolerance_options(verify)
    everything = sub.add_parser("all", help="setup, run and verify")
    _profile_options(everything, with_run=True)
    _setup_options(everything)
    everything.add_argument("--no-setup", action="store_true")
    everything.add_argument("--no-fetch", action="store_true", help="do not download the public datasets")
    _tolerance_options(everything)
    data = sub.add_parser("data", help="status of the real datasets (and --fetch the public git ones)")
    data.add_argument("--fetch", action="store_true")
    data.add_argument("--profile", default="review", choices=["smoke", "fast", "review"],
                      help="manifest whose dataset commits are fetched")
    data.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return cmd_check()
    return {"setup": cmd_setup, "run": cmd_run, "freeze": cmd_freeze,
            "verify": cmd_verify, "all": cmd_all, "data": cmd_data}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
