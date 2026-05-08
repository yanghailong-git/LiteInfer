#ifndef ADD_CU_H
#define ADD_CU_H
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CUDA 逐元素加法内核
 * @param input1  第一个输入张量（GPU 显存）
 * @param input2  第二个输入张量（GPU 显存）
 * @param output  输出张量（input1 + input2，GPU 显存）
 * @param stream  CUDA 流（异步执行时使用）
 */
void add_kernel_cu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                   const tensor::Tensor& output, void* stream = nullptr);

}  // namespace kernel

#endif  // ADD_CU_H
