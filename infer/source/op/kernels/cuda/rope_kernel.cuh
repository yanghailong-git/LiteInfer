#ifndef ROPE_KERNEL_CU_CUH
#define ROPE_KERNEL_CU_CUH
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CUDA RoPE 旋转位置编码内核
 *
 * 对 query 和 key 向量应用旋转位置编码（原地修改）。
 *
 * @param dim       query 张量的总维度
 * @param kv_dim    key/value 张量的总维度
 * @param head_size 每个头的维度
 * @param input_q   输入 query 张量（GPU 显存，原地修改）
 * @param input_k   输入 key 张量（GPU 显存，原地修改）
 * @param input_pos 当前位置张量（包含一个 int32 位置值）
 * @param sin_cache 正弦缓存表（GPU 显存）
 * @param cos_cache 余弦缓存表（GPU 显存）
 * @param stream    CUDA 流（异步执行时使用）
 */
void rope_kernel_cu(int32_t dim, int32_t kv_dim, int32_t head_size, const tensor::Tensor& input_q,
                    const tensor::Tensor& input_k, const tensor::Tensor& input_pos,
                    const tensor::Tensor& sin_cache, const tensor::Tensor& cos_cache, void* stream);

/**
 * @brief CUDA 预计算 RoPE 的 sin/cos 缓存表
 *
 * @param head_size    每个注意力头的维度
 * @param max_seq_len  最大序列长度
 * @param sin_cache    输出正弦缓存表张量（GPU 显存）
 * @param cos_cache    输出余弦缓存表张量（GPU 显存）
 * @param stream       CUDA 流
 */
void sin_cos_cache_calc_cu(int head_size, int max_seq_len, const tensor::Tensor& sin_cache,
                           const tensor::Tensor& cos_cache, cudaStream_t stream);

}  // namespace kernel

#endif  // ROPE_KERNEL_CU_CUH
