// Included inside backend.cpp's anonymous namespace, immediately after static_graph.inc.
// Additive TP StaticGraph P2P/IPC channel and parallel multi-GPU CUgraphExec replay bridge.
using TpChannelCommand = int (*)(uint32_t, uint32_t, uint32_t, const uint32_t*, size_t, size_t,
                                 uint64_t, const uint8_t*, uint8_t*, void**, uint64_t*, uint64_t*);
using TpRunnerCommand = int (*)(uint32_t, void**, void* const*, size_t);
TpChannelCommand tp_channel_native = nullptr;
TpRunnerCommand tp_runner_native = nullptr;

at::Tensor upload_tp_comm_words(c10::DeviceIndex dev_idx, const uint64_t* words) {
  auto cpu = at::empty({24}, at::TensorOptions().dtype(at::kLong).device(c10::kCPU));
  std::memcpy(cpu.data_ptr<int64_t>(), words, 24 * sizeof(uint64_t));
  ScopedDeviceIndex scope(dev_idx);
  return cpu.to(c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
}

class TpRunnerBridge {
  void* runner_ = nullptr;
  std::vector<std::shared_ptr<StaticGraphBridge>> graphs_;
  std::mutex mutex_;

 public:
  explicit TpRunnerBridge(const std::vector<std::shared_ptr<StaticGraphBridge>>& graphs)
      : graphs_(graphs) {
    TORCH_CHECK(tp_runner_native, "RUDA TP StaticGraph runner API 1 is unavailable; rebuild Rust and C++");
    TORCH_CHECK(!graphs_.empty() && graphs_.size() <= 8,
                "MultiDeviceStaticGraph runner requires 1..=8 component StaticGraphs");
    std::vector<c10::DeviceIndex> seen;
    std::vector<void*> raw_plans;
    seen.reserve(graphs_.size());
    raw_plans.reserve(graphs_.size());
    for (const auto& g : graphs_) {
      TORCH_CHECK(g != nullptr, "null StaticGraph in MultiDeviceStaticGraph runner");
      const auto dev = g->device_index();
      TORCH_CHECK(std::find(seen.begin(), seen.end(), dev) == seen.end(),
                  "MultiDeviceStaticGraph requires distinct RUDA devices per rank graph");
      seen.push_back(dev);
      raw_plans.push_back(g->raw_plan());
    }
    check(tp_runner_native(0, &runner_, raw_plans.data(), raw_plans.size()));
    TORCH_CHECK(runner_, "native TP runner build returned a null handle");
  }

  ~TpRunnerBridge() {
    if (runner_) {
      if (tp_runner_native(4, &runner_, nullptr, 0)) {
        std::fprintf(stderr, "RUDA TP runner cleanup failed: %s\n",
                     error_native ? error_native() : "unknown error");
      }
    }
  }

  void run(bool eager = false) {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(runner_, "TP StaticGraph runner is closed");
    std::vector<std::unique_lock<std::mutex>> graph_locks;
    graph_locks.reserve(graphs_.size());
    for (const auto& g : graphs_) {
      graph_locks.emplace_back(g->mutex());
      g->prepare_parallel_run();
    }
    check(tp_runner_native(eager ? 2 : 1, &runner_, nullptr, 0));
  }

  void synchronize() {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(runner_, "TP StaticGraph runner is closed");
    check(tp_runner_native(3, &runner_, nullptr, 0));
  }

  void close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (runner_) {
      check(tp_runner_native(4, &runner_, nullptr, 0));
    }
    graphs_.clear();
  }

  size_t world_size() const { return graphs_.size(); }
};
