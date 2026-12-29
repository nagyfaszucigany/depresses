import hashlib
import shutil
import subprocess
from pathlib import Path

import modal

app = modal.App("jaide-unified-rsf")
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi", create_if_missing=True)
mounts = {"/data": volume}
data = Path("/data/unified")
source = Path(__file__).resolve().parents[1] / "src/unified/cuda"
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .entrypoint([])
    .add_local_dir(source, "/code")
)


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@app.function(image=image, cpu=8, memory=16384, volumes=mounts, timeout=3600)
def build():
    name = "unified-" + digest(source / "kernels.cu")[:12] + "-" + digest(source / "engine.cu")[:12]
    target = data / name
    data.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print("cached " + name, flush=True)
        return name
    result = subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-O3",
            "-arch=sm_100",
            "-Xptxas=-v",
            "-I",
            "/code",
            "/code/kernels.cu",
            "/code/engine.cu",
            "-lcublas",
            "-o",
            "/root/jaide-unified-cuda",
        ],
        capture_output=True,
        text=True,
    )
    print(result.stdout, flush=True)
    print(result.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError("nvcc failed")
    shutil.copy2("/root/jaide-unified-cuda", target)
    volume.commit()
    print("built " + name, flush=True)
    return name


@app.function(image=image, gpu="B200:1", cpu=8, memory=65536, volumes=mounts, timeout=7200)
def bench(name: str, positions: int, steps: int):
    volume.reload()
    binary = data / name
    binary.chmod(0o755)
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    )
    print(smi.strip(), flush=True)
    result = subprocess.run(
        [str(binary), "bench", str(positions), str(steps)], capture_output=True, text=True
    )
    print(result.stdout, flush=True)
    print(result.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError("bench failed with code " + str(result.returncode))
    return result.stdout


@app.local_entrypoint()
def main(positions: int = 2048, steps: int = 20):
    name = build.remote()
    for batch in (positions, positions * 4):
        print("=== positions " + str(batch) + " ===", flush=True)
        bench.remote(name, batch, steps)
