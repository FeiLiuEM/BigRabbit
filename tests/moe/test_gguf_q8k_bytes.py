"""FP32 activation rows become ggml's Q8_K blocks on the CPU, byte for byte, whichever compiler built the kernels."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from bigrabbit.kernel import ggml_cpu
from bigrabbit.third_party.gguf import GGMLQuantizationType
from torch.utils.cpp_extension import CUDA_HOME

pytestmark = pytest.mark.skipif(ggml_cpu.select() is None, reason="this build has no ggml-cpu variant")
ROOT = Path(__file__).resolve().parents[2]
K = 256


class Kernel(ctypes.Structure):  # br_ggml_row_kernel
    _fields_ = [("vec_dot", ctypes.c_void_p), ("vec_dot_rows", ctypes.c_void_p),
                ("from_float", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)),
                ("act_type", ctypes.c_int), ("row_bytes", ctypes.c_size_t), ("act_row_bytes", ctypes.c_size_t)]


class Api(ctypes.Structure):  # br_ggml_cpu_api
    _fields_ = [("abi", ctypes.c_int), ("name", ctypes.c_char_p), ("br_ggml_cpu_init", ctypes.CFUNCTYPE(None)),
                ("br_ggml_cpu_row_kernel", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(Kernel)))]


def _compile(compiler, out):
    from distutils.core import run_setup

    # setup.py has the flags; a copy of them here would miss a change
    libraries, variant = dict(run_setup(str(ROOT / "setup.py"), stop_after="init").libraries), ggml_cpu.select().name
    jobs = []
    for name in (f"bigrabbit_ggml_cpu_{variant}", f"bigrabbit_ggml_cpu_vec_{variant}", "bigrabbit_ggml_base"):
        flags = [*libraries[name]["cflags"], "-fvisibility=default", *(f"-I{ROOT / d}" for d in libraries[name]["include_dirs"])]
        jobs += [subprocess.Popen([compiler, *flags, "-c", ROOT / source, "-o", out / f"{name}{i}.o"])
                 for i, source in enumerate(libraries[name]["sources"])]
    codes = [job.wait() for job in jobs]
    assert not any(codes)
    subprocess.run([compiler, "-shared", *out.glob("*.o"), "-o", out / "kernels.so", "-lstdc++", "-lm"], check=True)
    return ctypes.CDLL(str(out / "kernels.so"))


def _reference(x):
    """ggml's quantize_row_q8_K. numpy rounds each product to FP32 before it goes to the nearest integer."""
    out = np.zeros(len(x), dtype=[("d", "<f4"), ("codes", "i1", K), ("sums", "<i2", K // 16)])
    largest = np.take_along_axis(x, np.abs(x).argmax(1)[:, None], 1)
    used = largest[:, 0] != 0
    scale = np.float32(-127) / largest[used]
    out["d"][used] = (1 / scale)[:, 0]
    out["codes"][used] = np.minimum(np.rint(scale * x[used]), 127)
    out["sums"] = out["codes"].reshape(len(x), -1, 16).sum(2)
    return out.view(np.uint8).reshape(len(x), -1)


@pytest.mark.parametrize("build", ["installed", "gcc", "clang"])
def test_q8_k_blocks_have_the_bytes_of_ggml(build, tmp_path):
    if build != "installed" and not (shutil.which(build) and CUDA_HOME):
        pytest.skip(f"needs {build}, and the CUDA toolkit for setup.py")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4096, K), dtype=np.float32)
    x[2048:] *= 10.0 ** rng.integers(-6, 6, (2048, 1)).astype(np.float32)
    x[1::2] = (x[1::2].view(np.uint32) & 0xFFFF0000).view(np.float32)  # BF16 values, as the engine has them
    x[:3] = 0  # block 0 stays zero
    x[1, :2] = 3, 1.5  # the exact product is above -63.5, the FP32 one is -63.5 and goes to -64
    x[2, 5:7] = -2, 2  # the first of two largest values gives the sign

    kernels = _compile(build, tmp_path) if build != "installed" else Api.from_address(ggml_cpu.select().api)
    kernels.br_ggml_cpu_init()
    kernel = Kernel()
    assert kernels.br_ggml_cpu_row_kernel(int(GGMLQuantizationType.Q4_K), ctypes.c_int64(x.size), ctypes.byref(kernel)) == 0
    assert kernel.act_type == int(GGMLQuantizationType.Q8_K)
    got = np.full((len(x), kernel.act_row_bytes // len(x)), 0xAA, np.uint8)
    kernel.from_float(x.ctypes.data, got.ctypes.data, x.size)
    wrong = np.argwhere(got != _reference(x))
    assert not len(wrong), f"{len(np.unique(wrong[:, 0]))} of {len(x)} blocks differ, first (block, byte): {wrong[0]}"
