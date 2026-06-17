#pragma once

#include <cuda/experimental/stf.cuh>

#include <stdexcept>
#include <utility>

class task_graph
{
public:
  cuda::experimental::stf::stackable_ctx& context()
  {
    if (finalized_)
    {
      throw std::runtime_error("task_graph::context() after finalize");
    }
    return ctx_;
  }

  template <typename F>
  void record(F&& f)
  {
    if (finalized_)
    {
      throw std::runtime_error("task_graph::record() after finalize");
    }
    if (graph_)
    {
      throw std::runtime_error("task_graph::record() called twice");
    }

    ctx_.push();
    std::forward<F>(f)();
    graph_ = ctx_.pop_prologue_shared();
  }

  void launch()
  {
    if (!graph_)
    {
      throw std::runtime_error("task_graph::launch() before record");
    }
    graph_.launch();
  }

  cudaStream_t stream() const
  {
    if (!graph_)
    {
      throw std::runtime_error("task_graph::stream() before record");
    }
    return graph_.stream();
  }

  void finalize()
  {
    if (finalized_)
    {
      return;
    }
    graph_.reset();
    ctx_.finalize();
    finalized_ = true;
  }

private:
  cuda::experimental::stf::stackable_ctx ctx_;
  cuda::experimental::stf::stackable_ctx::launchable_graph graph_;
  bool finalized_ = false;
};
