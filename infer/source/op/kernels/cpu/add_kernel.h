#ifndef INFER_INCLUDE_OP_KERNEL
#define INFER_INCLUDE_OP_KERNEL
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU 逐元素加法内核
 * @param input1  第一个输入张量
 * @param input2  第二个输入张量
 * @param output  输出张量（input1 + input2）
 * @param stream  CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void add_kernel_cpu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                    const tensor::Tensor& output, void* stream = nullptr);

}  // namespace kernel

#endif
