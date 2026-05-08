/**
 * @brief Argmax 采样器实现
 *
 * 确定性采样策略：始终选择 logits 中最大值对应的 token。
 * 支持 CPU（std::max_element）和 CUDA（argmax_kernel_cu）两种后端。
 */
#ifndef LLAMA_INFER_NON_SAMPLER_H
#define LLAMA_INFER_NON_SAMPLER_H
#include <base/base.h>
#include "sampler.h"
namespace sampler {

class ArgmaxSampler : public Sampler {
 public:
  explicit ArgmaxSampler(base::DeviceType device_type) : Sampler(device_type) {}

  size_t sample(const float* logits, size_t size, void* stream) override;
};

}  // namespace sampler
#endif  // LLAMA_INFER_NON_SAMPLER_H
