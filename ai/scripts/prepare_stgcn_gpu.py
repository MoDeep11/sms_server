"""Resume pinned GPU runtime downloads, verify hashes, install and run acceptance gate."""

import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ai/artifacts/gpu-wheelhouse"
CAMPAIGN = ROOT / "ai/artifacts/sentence-stgcn-benchmark-v2"
GPU_PYTHON = ROOT / "ai/.venv-gpu/bin/python"
PACKAGES = {
    "nvidia-cuda-runtime-cu12": "12.6.77",
    "nvidia-cuda-cupti-cu12": "12.6.80",
    "nvidia-curand-cu12": "10.3.7.77",
    "nvidia-cusparse-cu12": "12.5.4.2",
    "nvidia-nvtx-cu12": "12.6.77",
    "nvidia-nvjitlink-cu12": "12.6.85",
    "networkx": "3.4.2",
    "fsspec": "2026.7.0",
    "typing_extensions": "4.16.0",
    "nvidia-cuda-nvrtc-cu12": "12.6.77",
    "nvidia-cudnn-cu12": "9.10.2.21",
    "nvidia-cublas-cu12": "12.6.4.1",
    "nvidia-cufft-cu12": "11.3.0.4",
    "nvidia-cusolver-cu12": "11.7.1.2",
    "nvidia-cusparselt-cu12": "0.7.1",
    "nvidia-nccl-cu12": "2.27.5",
    "nvidia-nvshmem-cu12": "3.3.20",
    "nvidia-cufile-cu12": "1.11.1.6",
    "triton": "3.5.1",
    "filelock": "3.32.3",
    "sympy": "1.14.0",
    "jinja2": "3.1.6",
    "MarkupSafe": "3.0.3",
    "mpmath": "1.3.0",
    "numpy": "1.26.4",
    "pytest": "8.4.2",
    "PyYAML": "6.0.3",
    "packaging": "26.3",
    "pluggy": "1.7.0",
    "pygments": "2.21.0",
    "iniconfig": "2.3.1",
    "exceptiongroup": "1.3.1",
    "tomli": "2.5.0",
}


def open_retry(request):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(request, timeout=30)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def metadata(item):
    name, version = item
    cache = OUT / (name + "-" + version + ".metadata.json")
    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        with open_retry("https://pypi.org/pypi/" + name + "/" + version + "/json") as r:
            data = json.load(r)
        cache.write_text(json.dumps(data))
    candidates = [
        x
        for x in data["urls"]
        if x["filename"].endswith(".whl")
        and (
            "-py3-none-any.whl" in x["filename"]
            or "-py2.py3-none-any.whl" in x["filename"]
            or (
                "manylinux" in x["filename"]
                and "x86_64" in x["filename"]
                and ("-cp310-" in x["filename"] or "-py3-none-" in x["filename"])
            )
        )
    ]
    if not candidates:
        raise ValueError((name, "no compatible wheel"))
    m = max(candidates, key=lambda x: x["upload_time_iso_8601"])
    if not m["url"].startswith("https://files.pythonhosted.org/"):
        raise ValueError("unexpected wheel host")
    return m


def chunk(task):
    m, start, end = task
    p = OUT / (m["filename"] + ".part-" + str(start))
    if p.exists() and p.stat().st_size == end - start + 1:
        return p
    for attempt in range(20):
        have = p.stat().st_size if p.exists() else 0
        if have == end - start + 1:
            return p
        request = urllib.request.Request(
            m["url"], headers={"Range": f"bytes={start+have}-{end}"}
        )
        try:
            with open_retry(request) as r, p.open("ab") as f:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range")
                    != f'bytes {start+have}-{end}/{m["size"]}'
                ):
                    raise ValueError("invalid range response")
                while b := r.read(128 * 1024):
                    f.write(b)
            if p.stat().st_size != end - start + 1:
                raise ValueError("short range")
            return p
        except Exception:
            if attempt == 19:
                raise
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1024 * 1024):
            h.update(b)
    return h.hexdigest()


def fetch_wheels():
    OUT.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(6) as pool:
        metas = list(pool.map(metadata, PACKAGES.items()))
    tasks = []
    step = 32 * 1024**2
    for m in metas:
        p = OUT / m["filename"]
        if p.exists() and sha(p) == m["digests"]["sha256"]:
            continue
        tasks.extend(
            (m, start, min(start + step, m["size"]) - 1)
            for start in range(0, m["size"], step)
        )
    print("Packages", len(metas), "chunks", len(tasks), flush=True)
    with cf.ThreadPoolExecutor(16) as pool:
        for index, future in enumerate(
            cf.as_completed([pool.submit(chunk, t) for t in tasks]), 1
        ):
            future.result()
            if index % 10 == 0 or index == len(tasks):
                print("Chunks completed", index, "/", len(tasks), flush=True)
    for m in metas:
        dest = OUT / m["filename"]
        if not dest.exists() or sha(dest) != m["digests"]["sha256"]:
            temp = dest.with_suffix(".whl.assembling")
            with temp.open("wb") as f:
                for start in range(0, m["size"], step):
                    p = OUT / (m["filename"] + ".part-" + str(start))
                    with p.open("rb") as part:
                        while b := part.read(1024 * 1024):
                            f.write(b)
            if sha(temp) != m["digests"]["sha256"]:
                raise ValueError("wheel SHA256 mismatch: " + m["filename"])
            temp.replace(dest)
            for start in range(0, m["size"], step):
                (OUT / (m["filename"] + ".part-" + str(start))).unlink()
        print("Verified", m["filename"], flush=True)
    (OUT / "pypi-sha256.json").write_text(
        json.dumps({m["filename"]: m["digests"]["sha256"] for m in metas}, indent=2)
        + "\n"
    )


def status(stage, **details):
    path = CAMPAIGN / "protocol/gpu-preparation-status.json"
    value = {
        "stage": stage,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def offline_install_command(wheel):
    # Requirements-file index options can re-enable pip's index search.
    # Pass only package pins and the verified wheel path to the offline install.
    return [str(GPU_PYTHON), "-m", "pip", "install", "--no-index",
            "--find-links", str(OUT), str(wheel),
            "numpy==1.26.4", "pytest==8.4.2", "PyYAML==6.0.3"]


def main():
    import fcntl

    lock_path = CAMPAIGN / "protocol/gpu-preparation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("downloading")
        fetch_wheels()
        wheel = OUT / "torch-2.9.1+cu126-cp310-cp310-manylinux_2_28_x86_64.whl"
        if (
            sha(wheel)
            != "8840a4439668cad44961933cedee9b1242eb67da93ec49c1ab552f4dbce10bbb"
        ):
            raise ValueError("preserved official PyTorch wheel changed")
        status("installing")
        subprocess.run(offline_install_command(wheel), check=True)
        subprocess.run([str(GPU_PYTHON), "-m", "pip", "check"], check=True)
        freeze = subprocess.check_output(
            [str(GPU_PYTHON), "-m", "pip", "freeze"], text=True
        )
        (CAMPAIGN / "protocol/gpu-runtime-freeze.txt").write_text(freeze)
        status("verifying")
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "ai/src"),
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "0,1",
        }
        subprocess.run(
            [str(GPU_PYTHON), "-u", str(ROOT / "ai/scripts/verify_stgcn_gpu.py")],
            cwd=ROOT,
            env=env,
            check=True,
        )
        gate = json.loads((CAMPAIGN / "protocol/gpu-compatibility.json").read_text())
        if not gate.get("passed"):
            raise ValueError("GPU acceptance failed")
        status(
            "completed",
            passed=True,
            gate_sha256=sha(CAMPAIGN / "protocol/gpu-compatibility.json"),
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", error=str(exc), exception=type(exc).__name__)
        raise
