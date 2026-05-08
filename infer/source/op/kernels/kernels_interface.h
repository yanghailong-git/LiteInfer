/**
 * @brief Kernel 统一接口层（函数指针类型定义 + 工厂函数声明）
 *
 * 本文件为 LiteInfer 中所有计算 kernel 的抽象接口，定义了两类内容：
 *   1) Kernel 函数指针类型（typedef）：统一 CPU 与 CUDA 实现的函数签名
 *   2) 工厂函数 get_*_kernel()：根据 device_type 返回对应后端的实际 kernel 函数指针
 *
 * 通过这种设计，上层算子（如 Model 的 forward）无需关心底层是 CPU 还是 CUDA，
 * 只需调用工厂函数获取函数指针，再按统一签名调用即可。
 */
#ifndef KERNELS_INTERFACE_H
#define KERNELS_INTERFACE_H
#include <base/cuda_config.h>
#include "tensor/tensor.h"
namespace kernel {

/** @brief 逐元素加法 kernel：output = input1 + input2 */
typedef void (*AddKernel)(const tensor::Tensor& input1, const tensor::Tensor& input2,
                          const tensor::Tensor& output, void* stream);

/** @brief FP32 矩阵乘法 kernel：output = input × weight × scale */
typedef void (*MatmulKernel)(const tensor::Tensor& input, const tensor::Tensor& weight,
                             const tensor::Tensor& output, float scale, const CudaConfig* config);

/** @brief INT8 量化矩阵乘法 kernel：output = input × dequant(weight) */
typedef void (*MatmulKernelQuant)(const tensor::Tensor& input, const tensor::Tensor& weight,
                                  const tensor::Tensor& output, int32_t group_size,
                                  const tensor::Tensor& scale, const CudaConfig* config);

/** @brief 词嵌入查找 kernel：output = weight[input[token_id]] */
typedef void (*EmbeddingKernel)(const tensor::Tensor& input, const tensor::Tensor& weight,
                                const tensor::Tensor& output, int32_t vocab_size, void* stream);

/** @brief SwiGLU 激活 kernel：output = Swish(input1) ⊙ input2 */
typedef void (*SwigluKernel)(const tensor::Tensor& input1, const tensor::Tensor& input2,
                             const tensor::Tensor& output, void* stream);

/** @brief Multi-Head Attention kernel（支持 MHA / GQA） */
typedef void (*MHAKernel)(int32_t pos, int32_t head_num, int32_t layer_index, int32_t seq_len,
                          int32_t kv_dim, int32_t kv_mul, int32_t head_size,
                          const tensor::Tensor& mha_out, const tensor::Tensor& query_tensor,
                          const tensor::Tensor& score_tensor,
                          const tensor::Tensor& key_cache_tensor,
                          const tensor::Tensor& value_cache_tensor, base::DeviceType device_type,
                          CudaConfig*);

/** @brief RMSNorm kernel：对最后一个维度做归一化（标准版，用于 input norm / post attn norm） */
typedef void (*RMSNormKernel)(const tensor::Tensor& input, const tensor::Tensor& weight,
                              const tensor::Tensor& output, void* stream);

/** @brief RMSNorm kernel（指定维度版）：对指定的 dim 个元素做归一化（用于 Qwen3 的 Q/K norm） */
typedef void (*RMSNormKernelDim)(const tensor::Tensor& input, const tensor::Tensor& weight,
                                 const tensor::Tensor& output, int32_t dim, void* stream);

/** @brief RoPE（旋转位置编码）kernel：对 Q/K 应用旋转位置编码 */
typedef void (*RoPEKernel)(int32_t dim, int32_t kv_dim, int32_t head_size,
                           const tensor::Tensor& input_q, const tensor::Tensor& input_k,
                           const tensor::Tensor& input_pos, const tensor::Tensor& sin_cache,
                           const tensor::Tensor& cos_cache, void* stream);

/** @brief 原地缩放 kernel：input *= scale */
typedef void (*ScaleKernel)(float scale, const tensor::Tensor& input, void* stream);

/** @brief 原地 Softmax kernel：对 input 做 softmax 并写回 */
typedef void (*SoftmaxInplaceKernel)(const tensor::Tensor& input, void* stream);

/** @brief 缩放求和 kernel：output = Σ(value × scale)，用于注意力分数加权后的 reduce */
typedef void (*ScaleSumKernel)(const tensor::Tensor& value, const tensor::Tensor& scale,
                               const tensor::Tensor& output, int t, int size, int stride,
                               void* stream);

/**
 * @brief CPU 端原地 softmax 辅助函数（供 CPU MHA 内部调用，不通过工厂分发）
 * @param input_ptr 输入数组指针
 * @param size      数组长度
 */
void softmax_inplace_cpu(const float* input_ptr, size_t size);

/** @brief 获取加法 kernel（CPU: add_kernel_cpu / CUDA: add_kernel_cu） */
AddKernel get_add_kernel(base::DeviceType device_type);

/** @brief 获取嵌入查找 kernel（CPU: emb_kernel_normal / CUDA: emb_kernel_cu） */
EmbeddingKernel get_emb_kernel(base::DeviceType device_type);

/** @brief 获取 FP32 矩阵乘法 kernel（CPU: matmul_kernel_cpu / CUDA: matmul_kernel_cu） */
MatmulKernel get_matmul_kernel(base::DeviceType device_type);

/** @brief 获取 INT8 量化矩阵乘法 kernel（仅 CUDA: matmul_kernel_cu_qint8） */
MatmulKernelQuant get_matmul_kernel_quant8(base::DeviceType device_type);

/** @brief 获取 MHA kernel（CPU: mha_kernel / CUDA: mha_kernel_cu） */
MHAKernel get_mha_kernel(base::DeviceType device_type);

/** @brief 获取 RMSNorm kernel（CPU: rmsnorm_kernel_cpu / CUDA: rmsnorm_kernel_cu） */
RMSNormKernel get_rmsnorm_kernel(base::DeviceType device_type);

/** @brief 获取 RoPE kernel（CPU: rope_kernel_cpu / CUDA: rope_kernel_cu） */
RoPEKernel get_rope_kernel(base::DeviceType device_type);

/** @brief 获取 Scale kernel（仅 CPU: scale_inplace_cpu） */
ScaleKernel get_scale_kernel(base::DeviceType device_type);

/** @brief 获取 Softmax kernel（仅 CPU: softmax_inplace_cpu） */
SoftmaxInplaceKernel get_softmax_kernel(base::DeviceType device_type);

/** @brief 获取 SwiGLU kernel（CPU: swiglu_kernel_cpu / CUDA: swiglu_kernel_cu） */
SwigluKernel get_swiglu_kernel(base::DeviceType device_type, void* stream = nullptr);

/** @brief 获取 ScaleSum kernel（仅 CPU: scale_sum_kernel_cpu） */
ScaleSumKernel get_scale_sum_kernel(base::DeviceType device_type);

/** @brief 获取指定维度的 RMSNorm kernel（仅 CUDA: rmsnorm_kernel_cu_dim） */
RMSNormKernelDim get_rmsnorm_dim_kernel(base::DeviceType device_type);
}  // namespace kernel
#endif  // KERNELS_INTERFACE_H
