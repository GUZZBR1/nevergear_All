#!/usr/bin/env python3
"""Run the deferred GPU and real-Chromium experiments in the authenticated Colab T4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


ROOT = Path("/content")
OUT = ROOT / "results/nevergear_experiments"
OUT.mkdir(parents=True, exist_ok=True)


def run(command: list[str], *, env: dict[str, str] | None = None, timeout: int = 3600) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env, timeout=timeout)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def join_parts(prefix: str, suffixes: list[str], destination: Path, expected: str) -> Path:
    with destination.open("wb") as output:
        for suffix in suffixes:
            part = ROOT / f"{prefix}{suffix}"
            if not part.is_file():
                raise FileNotFoundError(part)
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, 4 * 1024 * 1024)
    actual = sha256(destination)
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {destination}: {actual}")
    print("VERIFIED", destination, destination.stat().st_size, actual, flush=True)
    return destination


def resource_samples(stop: threading.Event, samples: list[dict]) -> None:
    while not stop.wait(5):
        row: dict = {"utc_epoch": time.time()}
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    row["system_available_kb"] = int(line.split()[1])
                    break
        except Exception as exc:
            row["memory_error"] = str(exc)
        try:
            row["gpu"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free",
                 "--format=csv,noheader,nounits"], text=True, timeout=5
            ).strip()
        except Exception as exc:
            row["gpu_error"] = str(exc)
        samples.append(row)


class IsolatedStaticHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()


def browser_setup(browser_root: Path) -> str:
    node = shutil.which("node")
    if not node:
        run(["apt-get", "update"], timeout=900)
        run(["apt-get", "install", "-y", "nodejs", "npm"], timeout=1800)
        node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is unavailable in this Colab runtime")
    run(["npm", "install", "--prefix", str(browser_root), "--no-save", "playwright-core@1.65.2"], timeout=900)
    core = browser_root / "node_modules/playwright-core/cli.js"
    installed = subprocess.run([node, str(core), "install", "--with-deps", "chromium"], timeout=1800)
    if installed.returncode:
        print("PLAYWRIGHT_DEP_INSTALL_STATUS", installed.returncode, flush=True)
        run([node, str(core), "install", "chromium"], timeout=1200)
    chrome = subprocess.check_output([
        node, "-e", f"const {{chromium}}=require({json.dumps(str(browser_root / 'node_modules/playwright-core'))});console.log(chromium.executablePath())"
    ], text=True).strip()
    if not Path(chrome).is_file():
        raise FileNotFoundError(f"Playwright Chromium was not installed at {chrome}")
    return chrome


def browser_profiles() -> None:
    browser_root = ROOT / "browser"
    archive = join_parts(
        "browser_bundle.part.", ["00", "01", "02"], ROOT / "nevergear_browser_bundle.tgz",
        "a3eb0a12f712478481ae9523f63d6ca15db90aefd139a0df0c66a5408d46bd05",
    )
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(ROOT)
    chrome = browser_setup(browser_root)
    server = ThreadingHTTPServer(("127.0.0.1", 8000),
                                 lambda *args, **kwargs: IsolatedStaticHandler(*args, directory=str(ROOT), **kwargs))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        cases = [
            ("webgpu_default", "?profile=1", False, 30),
            ("webgpu_mixed", "?profile=1&mixed=1", False, 30),
            ("webgpu_graph_capture", "?profile=1&graph=1", False, 30),
            ("wasm_forced", "?profile=1", True, 30),
            ("opt_disabled", "?profile=1&opt=disabled", False, 30),
            ("opt_basic", "?profile=1&opt=basic", False, 30),
            ("opt_extended", "?profile=1&opt=extended", False, 30),
            ("opt_all", "?profile=1&opt=all", False, 30),
        ]
        for name, query, disable_gpu, seconds in cases:
            run_profile(name, query, disable_gpu, seconds, 10, chrome)
        run_profile("soak_10min", "?profile=1", False, 600, 10, chrome)
    finally:
        server.shutdown()
        server.server_close()


def run_profile(name: str, query: str, disable_gpu: bool, seconds: int,
                warmup: int, chrome: str) -> None:
    browser_root = ROOT / "browser"
    output = OUT / f"browser_{name}.json"
    logs = OUT / f"browser_{name}.log"
    env = os.environ.copy()
    env.update({
        "CHROME_PATH": chrome,
        "PROFILE_URL": f"http://127.0.0.1:8000/browser/index.html{query}",
        "PROFILE_SECONDS": str(seconds),
        "PROFILE_WARMUP": str(warmup),
        "PROFILE_OUTPUT": str(output),
    })
    if disable_gpu:
        env["DISABLE_WEBGPU"] = "1"
    else:
        env.pop("DISABLE_WEBGPU", None)
    samples: list[dict] = []
    stop = threading.Event()
    monitor = threading.Thread(target=resource_samples, args=(stop, samples), daemon=True)
    monitor.start()
    command = [shutil.which("node") or "node", str(browser_root / "tests/profile-browser.mjs")]
    print("PROFILE_START", name, seconds, query, flush=True)
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True,
                                timeout=seconds + warmup + 420)
        logs.write_text(result.stdout + "\n--- STDERR ---\n" + result.stderr, encoding="utf-8")
        if result.returncode:
            (OUT / f"browser_{name}_failure.json").write_text(json.dumps({
                "exit_code": result.returncode,
                "stdout_tail": result.stdout[-8000:],
                "stderr_tail": result.stderr[-8000:],
            }, indent=2), encoding="utf-8")
        print("PROFILE_DONE", name, "exit", result.returncode, "resource_samples", len(samples), flush=True)
    except Exception as exc:
        (OUT / f"browser_{name}_failure.json").write_text(json.dumps({"error": repr(exc)}, indent=2), encoding="utf-8")
        print("PROFILE_FAILED", name, repr(exc), flush=True)
    finally:
        stop.set()
        monitor.join(timeout=10)
        (OUT / f"browser_{name}_resources.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")


def train_emg_mlp() -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The requested EMG model training requires the Colab CUDA GPU")
    print("CUDA_DEVICE", torch.cuda.get_device_name(0), flush=True)
    dataset = join_parts(
        "upper_limb_emg_cv.part.", ["00", "01", "02", "03"], ROOT / "upper_limb_emg_cv.npz",
        "95d537a4a348f6dcad27a77387a88d0bc11dfb14fc70f937f41cd53b3d9dec",
    )
    with zipfile.ZipFile(dataset) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Corrupt upper-limb EMG package")
    sidecar = ROOT / "upper_limb_emg_cv.json"
    if not sidecar.is_file():
        raise FileNotFoundError(sidecar)
    run([
        sys.executable, str(ROOT / "train_neural_emg_cv.py"),
        "--dataset", str(dataset), "--output", str(OUT / "neural_emg_cv.json"),
        "--max-train-samples", "50000", "--epochs", "60",
    ], timeout=1800)


def evaluate_rehab_pilot() -> None:
    script = ROOT / "evaluate_rehab.py"
    results = ROOT / "results/rehab_corrected"
    if not script.is_file() or not results.is_dir():
        raise FileNotFoundError("The completed REHAB pilot outputs or evaluator are missing")
    env = os.environ.copy()
    env["REHAB_RESULTS"] = str(results)
    run([sys.executable, str(script)], env=env, timeout=1800)
    for name in ("rehab_summary.json", "rehab_per_recording.json", "pilot_resources.csv"):
        source = results / name
        if source.is_file():
            shutil.copy2(source, OUT / name)


def benchmark_mjwarp() -> None:
    model = ROOT / "nevergear_myofullbody.mjb"
    script = ROOT / "benchmark_mjwarp.py"
    if not model.is_file() or not script.is_file():
        raise FileNotFoundError(f"MJWarp inputs missing: {model} or {script}")
    run([sys.executable, "-m", "pip", "install", "mujoco==3.17.0", "mujoco-warp==4.1.0"], timeout=1800)
    run([sys.executable, str(script), str(model), str(OUT / "mjwarp_benchmark.json")], timeout=2400)


def archive_results() -> None:
    destination = ROOT / "nevergear_experiments_results.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(ROOT))
    print("RESULT_ARCHIVE", destination, destination.stat().st_size, sha256(destination), flush=True)


def main() -> None:
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
        (OUT / "colab_gpu.txt").write_text(gpu + "\n", encoding="utf-8")
        print("COLAB_GPU", gpu, flush=True)
    except Exception as exc:
        (OUT / "gpu_probe_error.txt").write_text(repr(exc), encoding="utf-8")
    for name, action in (("rehab_metrics", evaluate_rehab_pilot),
                         ("neural_emg", train_emg_mlp),
                         ("mujoco_warp", benchmark_mjwarp),
                         ("chromium_webgpu", browser_profiles)):
        try:
            print("STAGE_START", name, flush=True)
            action()
            print("STAGE_DONE", name, flush=True)
        except Exception as exc:
            (OUT / f"{name}_stage_error.json").write_text(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2), encoding="utf-8"
            )
            print("STAGE_FAILED", name, repr(exc), flush=True)
    archive_results()


if __name__ == "__main__":
    main()
