#ifndef LLAMA_INFER_SOFTMAX_KERNEL_H
#define LLAMA_INFER_SOFTMAX_KERNEL_H
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU Softmax 内核（原地计算）
 *
 * 对输入张量逐元素计算 softmax：
 *   x_i = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
 *
 * @param input  输入张量（结果原地写回）
 * @param stream CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void softmax_inplace_cpu(const tensor::Tensor& input, void* stream = nullptr);

}  // namespace kernel

#endif  // LLAMA_INFER_SOFTMAX_KERNEL_H
