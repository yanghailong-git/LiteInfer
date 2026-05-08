/**
 * @brief 多头注意力（Multi-Head Attention）算子层实现
 *
 * MultiHeadAttention 封装了 MHA 的计算流程。输入包括 query 张量、score 缓冲区、
 * key_cache 和 value_cache；输出为注意力结果。支持 MHA 和 GQA（通过 kv_mul）。
 * 实际计算通过工厂函数分发给 CPU 或 CUDA 的 mha kernel。
 */
#include "op/mha.h"
#include "kernels/cpu/mha_kernel.h"
#include "kernels/kernels_interface.h"
namespace op {

/**
 * @brief 构造函数
 * @param device_type  运行设备类型
 * @param layer_index  当前层索引（用于 KV cache 偏移计算）
 * @param kv_mul       GQA 比例（query head 数 / KV head 数）
 * @param kv_dim       KV cache 每步的向量维度
 * @param seq_len      最大序列长度
 * @param head_num     注意力头总数
 * @param head_size    每个头的维度
 */
MultiHeadAttention::MultiHeadAttention(base::DeviceType device_type, int32_t layer_index,
                                       int32_t kv_mul, int32_t kv_dim, int32_t seq_len,
                                       int32_t head_num, int32_t head_size)
    : Layer(device_type, LayerType::kLayerMHA, "MultiHead"),
      layer_index_(layer_index),
      kv_mul_(kv_mul),
      kv_dim_(kv_dim),
      seq_len_(seq_len),
      head_num_(head_num),
      head_size_(head_size) {
  reset_input_size(5);   // query, score, key_cache, value_cache, (pos 等)
  reset_output_size(1);  // mha 输出
}

/**
 * @brief 前向传播：执行多头注意力计算
 * @return 成功返回 Success
 */
base::Status MultiHeadAttention::forward() {
  auto status = check();
  if (!status) {
    return status;
  }
  const tensor::Tensor& mha_out = this->get_output(0);
  const tensor::Tensor& query_tensor = this->get_input(0);
  const tensor::Tensor& score_tensor = this->get_input(1);
  const tensor::Tensor& key_cache_tensor = this->get_input(2);
  const tensor::Tensor& value_cache_tensor = this->get_input(3);

  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);
  }
  kernel::get_mha_kernel(device_type_)(pos_, head_num_, layer_index_, seq_len_, kv_dim_, kv_mul_,
                                       head_size_, mha_out, query_tensor, score_tensor,
                                       key_cache_tensor, value_cache_tensor, device_type_,
                                       cuda_config_ ? cuda_config_.get() : nullptr);
  return base::error::Success();
}

void MultiHeadAttention::set_pos(int32_t pos) { this->pos_ = pos; }

void MultiHeadAttention::set_layer_idx(int32_t layer_idx) { this->layer_index_ = layer_idx; }

base::Status MultiHeadAttention::check() const {
  base::Status status;
  const int32_t input_tensor_num = 4;
  for (int32_t i = 0; i < input_tensor_num; ++i) {
    // mha score tensor
    status = check_tensor(get_input(i), device_type_, data_type_);
    if (!status) {
      LOG(ERROR) << "The input tensor " << std::to_string(i) << " error in the matmul layer.";
      return status;
    }
  }
  return check_tensor(get_output(0), device_type_, data_type_);
}

}  // namespace op