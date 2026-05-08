/**
 * @brief 采样器（Sampler）抽象基类
 *
 * 定义了从模型输出的 logits 中采样下一个 token 的统一接口。
 * 子类实现不同的采样策略（如 Argmax、Temperature、Top-K、Top-P 等）。
 */
#ifndef LLAMA_INFER_SAMPLER_H
#define LLAMA_INFER_SAMPLER_H
#include <cstddef>
#include <cstdint>
namespace sampler {

class Sampler {
 public:
  explicit Sampler(base::DeviceType device_type) : device_type_(device_type) {}

  /**
   * @brief 从 logits 中采样一个 token ID
   * @param logits 模型输出的原始 logits 数组指针
   * @param size   logits 数组长度（词表大小）
   * @param stream CUDA 流指针（CPU 模式下忽略）
   * @return 采样得到的 token ID
   */
  virtual size_t sample(const float* logits, size_t size, void* stream = nullptr) = 0;

 protected:
  base::DeviceType device_type_;  // 运行设备类型（决定使用 CPU 还是 CUDA 采样）
};

}  // namespace sampler
#endif  // LLAMA_INFER_SAMPLER_H
