import ctypes as ct

import pytest
import torch


def _capture_tail(cuda, stream):
    status, graph, count = ct.c_int(), ct.c_void_p(), ct.c_size_t()
    nodes = ct.POINTER(ct.c_void_p)()
    result = cuda.cuStreamGetCaptureInfo_v3(
        ct.c_void_p(stream.cuda_stream), ct.byref(status), None, ct.byref(graph),
        ct.byref(nodes), None, ct.byref(count),
    )
    assert result == 0 and count.value == 1
    return graph, ct.c_void_p(nodes[0])


def _set_programmatic_edge(cuda, graph, src, dst):
    # CUgraphEdgeData: programmatic output port, default input port, programmatic type.
    edge = (ct.c_ubyte * 8)(1, 0, 1)
    endpoints = graph, ct.byref(src), ct.byref(dst)
    assert cuda.cuGraphRemoveDependencies_v2(*endpoints, None, ct.c_size_t(1)) == 0
    assert cuda.cuGraphAddDependencies_v2(*endpoints, edge, ct.c_size_t(1)) == 0
    parent, data, count = ct.c_void_p(), type(edge)(), ct.c_size_t(1)
    result = cuda.cuGraphNodeGetDependencies_v2(dst, ct.byref(parent), data, ct.byref(count))
    assert result == 0 and parent.value == src.value and bytes(data) == bytes(edge)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("programmatic", [False, True], ids=["default", "programmatic"])
def test_graph_paths_edge_data(programmatic):
    if programmatic and torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("programmatic dependencies require compute capability 9.0 or newer")

    from bigrabbit.kernel._graph_paths import GraphPaths

    if programmatic:
        cuda = ct.CDLL("libcuda.so.1")
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    paths = GraphPaths()
    load, compute, offload = 1, 2, 3
    source = torch.tensor([7.0], pin_memory=True)
    saved = torch.empty_like(source, pin_memory=True)
    weight = torch.empty_like(source, device="cuda")
    calls = torch.zeros_like(weight)
    with torch.cuda.graph(graph, stream=stream):
        weight.copy_(source, non_blocking=True)
        paths.mark(stream.cuda_stream, load)
        # The kernels can overlap because they operate on independent tensors.
        calls.add_(1)
        if programmatic:
            _, first = _capture_tail(cuda, stream)
        weight.mul_(2)
        if programmatic:
            raw, second = _capture_tail(cuda, stream)
            _set_programmatic_edge(cuda, raw, first, second)
        paths.mark(stream.cuda_stream, compute)
        saved.copy_(weight, non_blocking=True)
        paths.mark(stream.cuda_stream, offload)

    for skipped, expected in [
        ({compute}, (7, 7, 0)),
        ({load}, (6, 6, 1)),
        ({offload}, (14, -1, 2)),
        (set(), (14, 14, 3)),
    ]:
        saved.fill_(-1)
        with torch.cuda.stream(stream):
            weight.fill_(3)
            paths.select(graph.raw_cuda_graph(), skipped)
            paths.launch(stream.cuda_stream)
        stream.synchronize()
        assert (weight.item(), saved.item(), calls.item()) == expected, skipped
