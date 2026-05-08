/**
 * @brief Argmax 采样器实现
 *
 * ArgmaxSampler 执行确定性采样：在模型输出的 logits 数组中找到最大值对应的索引，
 * 即选择概率最高的 token 作为下一个生成 token。
 *
 * 支持两种后端：
 *   - CPU：使用 std::max_element 在主机内存上查找最大值位置
 *   - CUDA：调用 argmax_kernel_cu 在 GPU 上执行并行归约查找
 */
#include "sampler/argmax_sampler.h"
#include <algorithm>
#include "../op/kernels/cuda/argmax_kernel.cuh"
namespace sampler {

/**
 * @brief 对 logits 执行 argmax 采样
 * @param logits      模型输出的原始 logits 数组指针
 * @param size        logits 数组长度（即词表大小 vocab_size）
 * @param stream      CUDA 流指针（CPU 模式下忽略）
 * @return 采样得到的 token ID（logits 中最大值对应的索引）
 */
size_t ArgmaxSampler::sample(const float* logits, size_t size, void* stream) {
  if (device_type_ == base::DeviceType::kDeviceCPU) {
    size_t next = std::distance(logits, std::max_element(logits, logits + size));
    return next;
  } else {
    size_t next = kernel::argmax_kernel_cu(logits, size, stream);
    return next;
  }
}
}  // namespace sampler