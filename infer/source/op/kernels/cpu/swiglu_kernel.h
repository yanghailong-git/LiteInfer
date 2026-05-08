#ifndef LLAMA_INFER_SWIGLU_KERNEL_H
#define LLAMA_INFER_SWIGLU_KERNEL_H
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU SwiGLU 激活内核
 *
 * 计算 output = Swish(input1) ⊙ input2
 * 其中 Swish(x) = x × sigmoid(x) = x / (1 + exp(-x))
 *
 * @param input1 门控分支输入（经过 Swish 激活）
 * @param input2 上采样分支输入
 * @param output 输出张量
 * @param stream CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void swiglu_kernel_cpu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& output, void* stream);

}  // namespace kernel

#endif  // LLAMA_INFER_SWIGLU_KERNEL_H
