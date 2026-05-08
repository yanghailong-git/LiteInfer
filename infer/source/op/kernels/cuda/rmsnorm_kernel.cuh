#ifndef RMSNORM_KERNEL_CU_CUH
#define RMSNORM_KERNEL_CU_CUH
#include <tensor/tensor.h>

namespace kernel {

/**
 * @brief CUDA RMSNorm 内核（单向量版本）
 *
 * 计算 output = weight × (input / sqrt(mean(input^2) + eps))
 *
 * @param input   输入张量（GPU 显存）
 * @param weight  RMSNorm 缩放权重张量（GPU 显存）
 * @param output  输出张量（GPU 显存）
 * @param stream  CUDA 流（异步执行时使用）
 */
void rmsnorm_kernel_cu(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, void* stream = nullptr);

/**
 * @brief CUDA RMSNorm 内核（多维按行版本）
 *
 * 对多维输入按最后一维（dim）逐行计算 RMSNorm。
 * 例如输入 [batch, dim]，则对每行独立做 RMSNorm。
 *
 * @param input   输入张量（GPU 显存）
 * @param weight  RMSNorm 缩放权重张量（GPU 显存）
 * @param output  输出张量（GPU 显存）
 * @param dim     每行的维度大小
 * @param stream  CUDA 流（异步执行时使用）
 */
void rmsnorm_kernel_cu_dim(const tensor::Tensor& input, const tensor::Tensor& weight,
                           const tensor::Tensor& output, int32_t dim, void* stream = nullptr);

}  // namespace kernel

#endif  // RMSNORM_KERNEL_CU_CUH
