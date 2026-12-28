// A captured CUDA graph that holds several ways through parts of a model: an executable graph is
// built from it without the ways the model's present state does not take.
#include <cuda_runtime_api.h>
#include <set>
#include <torch/extension.h>
#include <unordered_map>

namespace {

using Node = cudaGraphNode_t;

void check(cudaError_t error) {
  if (error != cudaSuccess) {
    cudaGetLastError();  // or the next kernel launch would report it
    TORCH_CHECK(false, "CUDA graph: ", cudaGetErrorString(error));
  }
}

std::vector<Node> nodes_of(cudaGraph_t graph) {
  size_t count = 0;
  check(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<Node> nodes(count);
  if (count)
    check(cudaGraphGetNodes(graph, nodes.data(), &count));
  return nodes;
}

class GraphPaths {
public:
  ~GraphPaths() { drop(); }

  // The nodes captured on ``stream`` since the last call belong to ``path``.
  void mark(int64_t stream, int64_t path) {
    cudaStreamCaptureStatus status;
    cudaGraph_t graph = nullptr;
    check(cudaStreamGetCaptureInfo(reinterpret_cast<cudaStream_t>(stream), &status, nullptr, &graph));
    for (Node node : nodes_of(graph))
      path_of_.try_emplace(node, path);
  }

  // Build the executable graph without ``skipped`` paths, in place of the last one: what waits
  // for a skipped node waits for what that node waits for.
  void select(int64_t captured, const std::set<int64_t> &skipped) {
    drop();
    const auto graph = reinterpret_cast<cudaGraph_t>(captured);
    cudaGraph_t clone;
    check(cudaGraphClone(&clone, graph));
    std::unordered_map<Node, std::set<Node>> stands_for;  // its copy, or what a skipped node waits for
    std::vector<Node> unused, from, to, direct;
    std::vector<cudaGraphEdgeData> edge_data;
    const auto skips = [&](Node node) { return skipped.count(path_of_.at(node)) != 0; };
    for (Node node : nodes_of(graph)) {  // at() below fails if a node came before what it waits for
      Node copy;
      check(cudaGraphNodeFindInClone(&copy, node, clone));
      size_t count = 0;
      check(cudaGraphNodeGetDependencies(node, nullptr, nullptr, &count));
      // CUDA requires edge data when listing dependencies with programmatic launches.
      direct.resize(count);
      edge_data.resize(count);
      if (count)
        check(cudaGraphNodeGetDependencies(node, direct.data(), edge_data.data(), &count));
      std::set<Node> before, kept;
      for (Node other : direct) {
        const auto &nodes = stands_for.at(other);
        before.insert(nodes.begin(), nodes.end());
        if (!skips(other))
          kept.insert(nodes.begin(), nodes.end());
      }
      if (skips(node)) {
        unused.push_back(copy);
        stands_for[node] = before;
        continue;
      }
      stands_for[node] = {copy};
      for (Node other : before)
        if (!kept.count(other))
          from.push_back(other), to.push_back(copy);
    }
    for (Node node : unused)
      check(cudaGraphDestroyNode(node));
    // The clone retains the original edge data. New edges across skipped work wait for completion.
    if (!from.empty())
      check(cudaGraphAddDependencies(clone, from.data(), to.data(), nullptr, from.size()));
    check(cudaGraphInstantiateWithFlags(&exec_, clone, cudaGraphInstantiateFlagUseNodePriority));  // as PyTorch
    check(cudaGraphDestroy(clone));
  }

  void launch(int64_t stream) {
    check(cudaGraphLaunch(exec_, reinterpret_cast<cudaStream_t>(stream)));
  }

private:
  // It may still run: "If the executable graph is in-flight, it will not be terminated, but rather
  // freed asynchronously on completion" (cuda.h, cuGraphExecDestroy, on the same handle type).
  void drop() {
    if (exec_)
      cudaGraphExecDestroy(exec_);
    exec_ = nullptr;
  }

  std::unordered_map<Node, int64_t> path_of_;
  cudaGraphExec_t exec_ = nullptr;
};

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<GraphPaths>(m, "GraphPaths")
      .def(pybind11::init<>())
      .def("mark", &GraphPaths::mark)
      .def("select", &GraphPaths::select)
      .def("launch", &GraphPaths::launch);
}
