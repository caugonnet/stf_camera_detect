// Standalone CUDASTF camera-detection fan-in example.

#include <cuda/experimental/stf.cuh>

// task_graph is provided here until it becomes part of STF.
#include "task_graph.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cuda::experimental::stf;

static void check_cuda(cudaError_t status, const char* what)
{
  if (status != cudaSuccess)
  {
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

static unsigned long long cycles_for_us(float microseconds)
{
  int device = 0;
  int clock_rate_khz = 0;
  check_cuda(cudaGetDevice(&device), "cudaGetDevice");
  check_cuda(cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, device), "cudaDeviceGetAttribute(clockRate)");

  // cudaDevAttrClockRate is in kHz, so cycles/us is clockRate / 1000.
  return static_cast<unsigned long long>(microseconds * static_cast<float>(clock_rate_khz) / 1000.0f);
}

__device__ void busy_wait_cycles(unsigned long long cycles)
{
  const unsigned long long start = clock64();
  while (clock64() - start < cycles)
  {
  }
}

__global__ void fake_camera_detection_kernel(float* det, int det_size, int camera_id, unsigned long long cycles)
{
  if (threadIdx.x == 0 && blockIdx.x == 0)
  {
    busy_wait_cycles(cycles);
    det[0] = static_cast<float>(camera_id);
    det[det_size - 1] += 1.0f;
  }
}

__global__ void fake_merge_association_kernel(
  float* merge_out, float** det, int n_cams, int det_size, unsigned long long cycles)
{
  if (threadIdx.x == 0 && blockIdx.x == 0)
  {
    busy_wait_cycles(cycles);

    float sum = 0.0f;
    for (int c = 0; c < n_cams; ++c)
    {
      sum += det[c][0] + det[c][det_size - 1];
    }
    merge_out[0] = sum;
  }
}

int main(int argc, char** argv)
{
  const int n_cams   = argc > 1 ? std::atoi(argv[1]) : 8;
  const int n_frames = argc > 2 ? std::atoi(argv[2]) : 1000;
  constexpr int det_size = 1024;

  if (n_cams <= 0 || n_frames <= 0)
  {
    std::fprintf(stderr, "usage: %s [n_cams>0] [n_frames>0]\n", argv[0]);
    return EXIT_FAILURE;
  }

  const unsigned long long detection_cycles = cycles_for_us(12.7f);
  const unsigned long long merge_cycles     = cycles_for_us(3.7f);

  std::vector<float*> det(n_cams);
  for (int c = 0; c < n_cams; ++c)
  {
    check_cuda(cudaMalloc(&det[c], det_size * sizeof(float)), "cudaMalloc(det)");
    check_cuda(cudaMemset(det[c], 0, det_size * sizeof(float)), "cudaMemset(det)");
  }

  float* merge_out = nullptr;
  check_cuda(cudaMalloc(&merge_out, det_size * sizeof(float)), "cudaMalloc(merge_out)");
  check_cuda(cudaMemset(merge_out, 0, det_size * sizeof(float)), "cudaMemset(merge_out)");

  float** d_det = nullptr;
  check_cuda(cudaMalloc(&d_det, n_cams * sizeof(float*)), "cudaMalloc(d_det)");
  check_cuda(
    cudaMemcpy(d_det, det.data(), n_cams * sizeof(float*), cudaMemcpyHostToDevice),
    "cudaMemcpy(d_det)");

  auto graph = task_graph();
  auto& ctx  = graph.context();

  std::vector<stackable_logical_data<void_interface>> tokens;
  tokens.reserve(n_cams);
  for (int c = 0; c < n_cams; ++c)
  {
    auto token = ctx.token();
    token.set_symbol("camera_token_" + std::to_string(c));
    tokens.push_back(token);
  }

  graph.record([&] {
    for (int c = 0; c < n_cams; ++c)
    {
      ctx.task(tokens[c].write()).set_symbol("camera_detection")->*[=](cudaStream_t stream, auto) {
        fake_camera_detection_kernel<<<1, 1, 0, stream>>>(det[c], det_size, c, detection_cycles);
      };
    }

    auto merge = ctx.task();
    for (int c = 0; c < n_cams; ++c)
    {
      merge.add_deps(tokens[c].read());
    }

    merge.set_symbol("merge_association")->*[=](cudaStream_t stream) {
      fake_merge_association_kernel<<<1, 1, 0, stream>>>(merge_out, d_det, n_cams, det_size, merge_cycles);
    };
  });

  for (int frame = 0; frame < 20; ++frame)
  {
    graph.launch();
  }
  check_cuda(cudaStreamSynchronize(graph.stream()), "warmup synchronize");

  const auto start = std::chrono::steady_clock::now();
  for (int frame = 0; frame < n_frames; ++frame)
  {
    graph.launch();
  }
  check_cuda(cudaStreamSynchronize(graph.stream()), "benchmark synchronize");
  const auto stop = std::chrono::steady_clock::now();

  const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();
  std::printf("stf_task_graph_parallel\n");
  std::printf("  cameras:       %d\n", n_cams);
  std::printf("  frames:        %d\n", n_frames);
  std::printf("  detection:     target %.1f us/kernel\n", 12.7);
  std::printf("  merge:         target %.1f us/kernel\n", 3.7);
  std::printf("  total:         %.3f ms\n", total_ms);
  std::printf("  per frame:     %.3f us\n", total_ms * 1000.0 / static_cast<double>(n_frames));

  graph.finalize();

  for (float* ptr : det)
  {
    check_cuda(cudaFree(ptr), "cudaFree(det)");
  }
  check_cuda(cudaFree(merge_out), "cudaFree(merge_out)");
  check_cuda(cudaFree(d_det), "cudaFree(d_det)");

  return EXIT_SUCCESS;
}
