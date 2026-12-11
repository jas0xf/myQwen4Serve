#!/usr/bin/env bash
# Build SM80 CUDA extensions (tree_selector.so & tree_gdn_mtp.so) into kernels/tree_pkg/
# Run inside the vLLM container (or any PyTorch + CUDA 12+ environment targeting SM80/SM86/SM89).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/tree_pkg}"
CUDA_ARCH="${CUDA_ARCH:-8.0}"
SM_CODE="${SM_CODE:-sm_80}"
COMPUTE_ARCH="${COMPUTE_ARCH:-compute_80}"

mkdir -p "$OUT_DIR"

python3 - "$SCRIPT_DIR" "$OUT_DIR" "$CUDA_ARCH" "$COMPUTE_ARCH" "$SM_CODE" <<'PY'
import os, shutil, sys
from torch.utils.cpp_extension import load

src_dir, out_dir, cuda_arch, compute_arch, sm_code = sys.argv[1:6]
os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch
flags = ["-O3", "--use_fast_math", f"-gencode=arch={compute_arch},code={sm_code}"]

for name, src in [
    ("tree_selector", os.path.join(src_dir, "tree_selector.cu")),
    ("tree_gdn_mtp", os.path.join(src_dir, "tree_gdn_mtp.cu")),
]:
    build_dir = f"/tmp/build_{name}"
    os.makedirs(build_dir, exist_ok=True)
    print(f"[build] compiling {name} from {src} ({compute_arch}/{sm_code})...", flush=True)
    ext = load(
        name=name,
        sources=[src],
        extra_cuda_cflags=flags,
        build_directory=build_dir,
        verbose=False,
    )
    dst = os.path.join(out_dir, f"{name}.so")
    shutil.copy2(ext.__file__, dst)
    print(f"[build] installed {dst}", flush=True)

shutil.copy2(os.path.join(src_dir, "tree_verify_state.py"), os.path.join(out_dir, "tree_verify_state.py"))
shutil.copy2(os.path.join(src_dir, "marlin_draft_opt.py"), os.path.join(out_dir, "marlin_draft_opt.py"))
print(f"[build] tree_pkg ready at {out_dir}")
PY
