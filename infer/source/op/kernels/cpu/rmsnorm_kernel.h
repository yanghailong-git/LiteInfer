#ifndef LLAMA_INFER_RMSNORM_KERNEL_H
#define LLAMA_INFER_RMSNORM_KERNEL_H
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU RMSNorm 内核
 *
 * 计算 output = weight × (input / sqrt(mean(input^2) + eps))
 *
 * @param input   输入张量
 * @param weight  RMSNorm 缩放权重张量
 * @param output  输出张量
 * @param stream  CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void rmsnorm_kernel_cpu(const tensor::Tensor& input, const tensor::Tensor& weight,
                        const tensor::Tensor& output, void* stream = nullptr);

}  // namespace kernel

#endif  // LLAMA_INFER_RMSNORM_KERNEL_H
