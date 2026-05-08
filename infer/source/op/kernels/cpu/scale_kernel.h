#ifndef SCALE_KERNEL_H
#define SCALE_KERNEL_H
#include <tensor/tensor.h>

namespace kernel {

/**
 * @brief CPU 原地缩放内核（in-place）
 * @param scale  缩放系数
 * @param tensor 被缩放的张量（结果直接写回该张量）
 * @param stream CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void scale_inplace_cpu(float scale, const tensor::Tensor& tensor, void* stream = nullptr);

}  // namespace kernel

#endif  // SCALE_KERNEL_H
