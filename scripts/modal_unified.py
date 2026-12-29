import hashlib
import os
import pathlib
import shutil
import subprocess

import modal

APP_NAME = "jaide-unified-rsf"
CUDA_IMAGE = "nvidia/cuda:12.9.1-devel-ubuntu24.04"
NVCC_FLAGS = ["-std=c++17", "-O3", "-arch=sm_100", "-Xptxas=-v"]


def cuda_source() -> pathlib.Path:
    override = os.environ.get("JAIDE_CUDA_SRC")
    if override:
        root = pathlib.Path(override).expanduser().resolve()
    else:
        here = pathlib.Path(__file__).resolve()
        root = here.parents[1] / "src" / "unified" / "cuda"
    if not (root / "kernels.cu").is_file() or not (root / "engine.cu").is_file():
        raise SystemExit(
            "cuda sources not found under %s (set JAIDE_CUDA_SRC to the directory holding kernels.cu and engine.cu)"
            % root
        )
    return root


SOURCE = cuda_source()
app = modal.App(APP_NAME)
volume = modal.Volume.from_name("jaide-1b-fineweb-ssi", create_if_missing=True)
mounts = {"/data": volume}
store = pathlib.Path("/data/unified")
image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.11")
    .entrypoint([])
    .add_local_dir(str(SOURCE), "/code")
)


def source_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(SOURCE.glob("*")):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def compile_command(output: str) -> list:
    return ["nvcc", *NVCC_FLAGS, "-I", "/code", "/code/kernels.cu", "/code/engine.cu", "-lcublas", "-o", output]


@app.function(image=image, cpu=8, memory=16384, volumes=mounts, timeout=3600)
def build() -> str:
    name = "unified-" + source_digest()
    store.mkdir(parents=True, exist_ok=True)
    target = store / name
    if target.is_file():
        print("cached " + name, flush=True)
        return name
    result = subprocess.run(compile_command("/root/jaide-unified-cuda"), capture_output=True, text=True)
    print(result.stdout, flush=True)
    print(result.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError("nvcc failed with code %d" % result.returncode)
    shutil.copy2("/root/jaide-unified-cuda", target)
    volume.commit()
    print("built " + name, flush=True)
    return name


@app.function(image=image, gpu="B200:1", cpu=8, memory=65536, volumes=mounts, timeout=7200)
def bench(name: str, positions: int, steps: int) -> str:
    volume.reload()
    binary = store / name
    if not binary.is_file():
        print("cached binary missing, rebuilding in this container", flush=True)
        result = subprocess.run(compile_command("/root/jaide-unified-cuda"), capture_output=True, text=True)
        print(result.stdout, flush=True)
        print(result.stderr, flush=True)
        if result.returncode != 0:
            raise RuntimeError("nvcc failed with code %d" % result.returncode)
        binary = pathlib.Path("/root/jaide-unified-cuda")
    binary.chmod(0o755)
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    )
    print(smi.strip(), flush=True)
    result = subprocess.run([str(binary), "bench", str(positions), str(steps)], capture_output=True, text=True)
    print(result.stdout, flush=True)
    print(result.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError("bench failed with code %d" % result.returncode)
    return result.stdout


@app.local_entrypoint()
def main(positions: int = 2048, steps: int = 20, batches: str = ""):
    print("cuda sources " + str(SOURCE), flush=True)
    name = build.remote()
    sizes = [int(value) for value in batches.split(",") if value.strip()] if batches else [positions, positions * 4]
    for batch in sizes:
        print("=== positions " + str(batch) + " ===", flush=True)
        bench.remote(name, batch, steps)
