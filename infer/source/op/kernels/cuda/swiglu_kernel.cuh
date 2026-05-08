#ifndef SWIGLU_KERNEL_CU_CUH
#define SWIGLU_KERNEL_CU_CUH
#include <tensor/tensor.h>

namespace kernel {

/**
 * @brief CUDA SwiGLU 激活内核
 *
 * 计算 output = Swish(input1) ⊙ input2
 * 其中 Swish(x) = x × sigmoid(x) = x / (1 + exp(-x))
 *
 * @param input1 门控分支输入（经过 Swish 激活，GPU 显存）
 * @param input2 上采样分支输入（GPU 显存）
 * @param output 输出张量（GPU 显存）
 * @param stream CUDA 流（异步执行时使用）
 */
void swiglu_kernel_cu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                      const tensor::Tensor& output, void* stream);

}  // namespace kernel

#endif  // SWIGLU_KERNEL_CU_CUH
