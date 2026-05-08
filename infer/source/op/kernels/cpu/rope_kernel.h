#ifndef LLAMA_INFER_ROPE_KERNEL_H
#define LLAMA_INFER_ROPE_KERNEL_H
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU 预计算 RoPE 的 sin/cos 缓存表
 *
 * 对每个位置 pos 和每个 head_dim，按频率公式计算 sin 和 cos 值：
 *   freq = 1.0 / base^(head_dim / head_size)
 *   val = pos * freq
 *
 * @param head_size    每个注意力头的维度
 * @param max_seq_len  最大序列长度
 * @param sin_cache    输出正弦缓存表 [max_seq_len, head_size]
 * @param cos_cache    输出余弦缓存表 [max_seq_len, head_size]
 */
void sin_cos_cache_calc_cpu(int head_size, int max_seq_len, float* sin_cache, float* cos_cache);

/**
 * @brief CPU RoPE（旋转位置编码）内核
 *
 * 对 query 和 key 向量应用旋转位置编码：
 *   [v0, v1] × [cos, -sin]  = [v0*cos - v1*sin, v0*sin + v1*cos]
 *              [sin,  cos]
 *
 * @param dim       query 张量的总维度
 * @param kv_dim    key/value 张量的总维度
 * @param head_size 每个头的维度
 * @param input_q   输入 query 张量（原地修改）
 * @param input_k   输入 key 张量（原地修改）
 * @param input_pos 当前位置张量（包含一个 int32 位置值）
 * @param sin_cache 正弦缓存表
 * @param cos_cache 余弦缓存表
 * @param stream    CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void rope_kernel_cpu(int32_t dim, int32_t kv_dim, int32_t head_size,
                     const tensor::Tensor& input_q, const tensor::Tensor& input_k,
                     const tensor::Tensor& input_pos, const tensor::Tensor& sin_cache,
                     const tensor::Tensor& cos_cache, void* stream);

}  // namespace kernel

#endif  // LLAMA_INFER_ROPE_KERNEL_H
