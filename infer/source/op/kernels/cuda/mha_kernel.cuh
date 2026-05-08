#ifndef MHA_KERNEL_H
#define MHA_KERNEL_H

namespace kernel {

/**
 * @brief CUDA 多头注意力（MHA）内核
 *
 * 对 query 与 key_cache 计算注意力分数，softmax 后与 value_cache 加权求和，
 * 结果写入 mha_out。
 *
 * @param pos               当前位置（决定 attention 的可见范围 [0, pos]）
 * @param head_num          注意力头数量
 * @param layer_index       当前层索引（用于 KV Cache 层偏移计算）
 * @param seq_len           最大序列长度
 * @param kv_dim            KV 缓存维度
 * @param kv_mul            GQA 中 query head 与 kv head 的倍数
 * @param head_size         每个头的维度
 * @param mha_out           MHA 输出张量（GPU 显存）
 * @param query_tensor      查询张量（GPU 显存）
 * @param score_tensor      注意力分数临时存储 [head_num, seq_len]（GPU 显存）
 * @param key_cache_tensor  Key 缓存张量 [layer_num, seq_len, kv_dim]（GPU 显存）
 * @param value_cache_tensor Value 缓存张量 [layer_num, seq_len, kv_dim]（GPU 显存）
 * @param device_type       计算设备类型
 * @param config            CUDA 配置（含 stream）
 */
void mha_kernel_cu(int32_t pos, int32_t head_num, int32_t layer_index, int32_t seq_len,
                   int32_t kv_dim, int32_t kv_mul, int32_t head_size, const tensor::Tensor& mha_out,
                   const tensor::Tensor& query_tensor, const tensor::Tensor& score_tensor,
                   const tensor::Tensor& key_cache_tensor, const tensor::Tensor& value_cache_tensor,
                   base::DeviceType device_type, CudaConfig* config);

}  // namespace kernel

#endif  // MHA_KERNEL_H
