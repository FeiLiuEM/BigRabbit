"""Read named tensors from a checkpoint's safetensors shards."""

from __future__ import annotations

from collections.abc import Mapping
import glob
import json
import os
from types import MappingProxyType

import torch
from bigrabbit.utils import download_hf_weight


def iter_weight_files(model_path: str) -> list[str]:
    model_folder = download_hf_weight(model_path)
    files = glob.glob(f"{model_folder}/*.safetensors")
    return [f for f in files if not f.endswith("consolidated.safetensors")] or files


class ShardReader:
    """Serves tensors by name across safetensors shards (handles opened lazily).

    The quant scales of a ``weight_packed`` can land in a DIFFERENT shard than the
    packed weight itself (llm-compressor exports can split a down_proj across
    the shard boundary), so sibling lookups must go through the index's weight_map
    rather than the shard the packed weight came from."""

    def __init__(self, model_path: str, device: torch.device):
        # An explicit checkpoint must not pick up an older index or sibling tensors.
        explicit = os.path.isfile(model_path)
        folder = os.path.dirname(model_path) if explicit else download_hf_weight(model_path)
        path = os.fspath(model_path) if explicit else os.path.join(folder, "model.safetensors.index.json")
        if path.endswith(".index.json") and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            self._map = {
                name: os.path.join(folder, shard) for name, shard in weight_map.items()
            }
        else:
            import safetensors

            self._map = {}
            files = [path] if explicit else iter_weight_files(folder)
            for file in files:
                with safetensors.safe_open(file, framework="pt", device="cpu") as f:
                    for name in f.keys():
                        self._map[name] = file
        self._device = str(device)
        self._handles: dict[str, object] = {}

    def names(self):
        return self._map.keys()

    @property
    def file_map(self) -> Mapping[str, str]:
        """Read-only view of the checkpoint's tensor names and shard paths."""
        return MappingProxyType(self._map)

    def files(self) -> list[str]:
        return sorted(set(self._map.values()))

    def names_in(self, file: str) -> list[str]:
        return [name for name, shard in self._map.items() if shard == file]

    def get_tensor(self, name: str) -> torch.Tensor:
        import safetensors

        file = self._map[name]
        h = self._handles.get(file)
        if h is None:
            h = safetensors.safe_open(file, framework="pt", device=self._device).__enter__()
            self._handles[file] = h
        return h.get_tensor(name)

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:  # noqa: BLE001 -- best-effort handle cleanup
                pass
        self._handles.clear()
