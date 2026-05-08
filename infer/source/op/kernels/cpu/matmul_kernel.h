#ifndef LLAMA_INFER_MATMUL_KERNEL_H
#define LLAMA_INFER_MATMUL_KERNEL_H
#include "base/cuda_config.h"
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU 矩阵乘法内核
 *
 * 计算 output = input × weight^T × scale
 * input 支持 1D 或 2D，weight 为 2D。
 *
 * @param input  输入张量 [in_dim0, in_dim1] 或 [in_dim0]
 * @param weight 权重张量 [out_dim, in_dim0]
 * @param output 输出张量
 * @param scale  输出缩放系数（默认 1.0）
 * @param config CUDA 配置（CPU 实现中不使用，为统一接口保留）
 */
void matmul_kernel_cpu(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, float scale = 1.f,
                       const CudaConfig* config = nullptr);

}  // namespace kernel

#endif  // LLAMA_INFER_MATMUL_KERNEL_H
