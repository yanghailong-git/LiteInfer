#ifndef MATMUL_KERNEL_CU_CUH
#define MATMUL_KERNEL_CU_CUH
#include "../kernels_interface.h"
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CUDA FP32 矩阵乘法内核
 *
 * 计算 output = input × weight^T × scale
 *
 * @param input  输入张量（GPU 显存）
 * @param weight 权重张量（GPU 显存）
 * @param output 输出张量（GPU 显存）
 * @param scale  输出缩放系数（默认 1.0）
 * @param config CUDA 配置（含 stream）
 */
void matmul_kernel_cu(const tensor::Tensor& input, const tensor::Tensor& weight,
                      const tensor::Tensor& output, float scale = 1.f,
                      const CudaConfig* config = nullptr);

/**
 * @brief CUDA INT8 量化矩阵乘法内核
 *
 * 计算 output = input × dequant(weight) × scale
 * 其中 weight 为 INT8 量化权重，按 group_size 分组存储 scale 进行反量化。
 *
 * @param input      输入张量（GPU 显存）
 * @param weight     INT8 量化权重张量（GPU 显存）
 * @param output     输出张量（GPU 显存）
 * @param group_size 量化分组大小
 * @param scale      反量化 scale 张量（GPU 显存）
 * @param config     CUDA 配置（含 stream）
 */
void matmul_kernel_cu_qint8(const tensor::Tensor& input, const tensor::Tensor& weight,
                            const tensor::Tensor& output, int32_t group_size,
                            const tensor::Tensor& scale, const CudaConfig* config = nullptr);

}  // namespace kernel

#endif  // MATMUL_KERNEL_CU_CUH
