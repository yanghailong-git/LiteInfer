/**
 * @brief CUDA 运行时配置结构体
 *
 * CudaConfig 聚合了与 CUDA 执行相关的上下文资源，
 * 目前主要包含一个 CUDA stream，供所有 CUDA kernel 异步执行使用。
 *
 * 通过 std::shared_ptr<CudaConfig> 在 Layer 间共享，确保同一模型内的
 * 所有 CUDA 操作都在同一个 stream 上执行，保证执行顺序。
 *
 * 析构时自动销毁 stream，避免资源泄漏。
 */
#ifndef BLAS_HELPER_H
#define BLAS_HELPER_H
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
namespace kernel {

struct CudaConfig {
  /** @brief CUDA 异步执行流；nullptr 表示使用默认流（同步） */
  cudaStream_t stream = nullptr;

  ~CudaConfig() {
    if (stream) {
      cudaStreamDestroy(stream);
    }
  }
};

}  // namespace kernel
#endif  // BLAS_HELPER_H
