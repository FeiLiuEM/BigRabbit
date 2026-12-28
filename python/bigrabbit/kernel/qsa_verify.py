"""CUDA attention for QSA prompts and resolved verification windows."""
from functools import cache

from .utils import load_jit

NAME = "qsa_verify_prompt"


def load_module(build_directory=None):
    return load_jit(NAME, cuda_files=["qsa_verify.cuh"],
                    cuda_wrappers=[("run", "&qsa_verify::run"), ("prompt", "&qsa_verify::prompt")],
                    build_directory=str(build_directory) if build_directory else None)


module = cache(load_module)
