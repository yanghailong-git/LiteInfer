/**
 * @brief 旋转位置编码（RoPE, Rotary Position Embedding）层实现
 *
 * RoPELayer 对 Query 和 Key 张量应用旋转位置编码，利用预计算的 sin/cos 缓存表，
 * 将位置信息注入到注意力计算中。输入包括 Q、K、当前位置 pos，以及 sin/cos 缓存。
 */
#include "op/rope.h"
#include <cmath>
#include "kernels/cpu/rope_kernel.h"
#include "kernels/kernels_interface.h"
namespace op {

/**
 * @brief 构造函数
 * @param device_type 运行设备类型
 * @param dim         Query 的总维度（head_num * head_size）
 * @param kv_dim      Key/Value 的总维度
 * @param head_size   每个注意力头的维度
 */
RoPELayer::RoPELayer(base::DeviceType device_type, int32_t dim, int32_t kv_dim, int32_t head_size)
    : Layer(device_type, LayerType::kLayerRoPe, "RoPe"),
      dim_(dim),
      kv_dim_(kv_dim),
      head_size_(head_size) {
  reset_input_size(5);   // input_q, input_k, input_pos, sin_cache, cos_cache
  reset_output_size(1);  // 原地修改后的 Q/K（通常与输入共享内存）
}

/**
 * @brief 前向传播：对 Q 和 K 应用 RoPE
 * @return 成功返回 Success
 */
base::Status RoPELayer::forward() {
  base::Status status = check();
  if (!status) {
    return status;
  }

  tensor::Tensor input_q = this->get_input(0);
  tensor::Tensor input_k = this->get_input(1);
  tensor::Tensor input_pos = this->get_input(2);

  tensor::Tensor sin_cache = this->get_input(3);
  tensor::Tensor cos_cache = this->get_input(4);

  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);
  }
  kernel::get_rope_kernel(device_type_)(dim_, kv_dim_, head_size_, input_q, input_k, input_pos,
                                        sin_cache, cos_cache,
                                        cuda_config_ ? cuda_config_->stream : nullptr);
  return base::error::Success();
}

base::Status RoPELayer::check() const {
  // pos tensor
  auto status = check_tensor_with_dim(get_input(2), base::DeviceType::kDeviceCPU,
                                      base::DataType::kDataTypeInt32, 1);
  if (!status) {
    LOG(ERROR) << "The input tensor 2 error in the add layer.";
    return status;
  }

  status = check_tensor_with_dim(get_input(1), device_type_, data_type_, kv_dim_);
  if (!status) {
    LOG(ERROR) << "The input tensor 1 error in the add layer.";
    return status;
  }

  status = check_tensor_with_dim(get_input(0), device_type_, data_type_, dim_);
  if (!status) {
    LOG(ERROR) << "The input tensor 0 error in the add layer.";
    return status;
  }
  return base::error::Success();
}

}  // namespace op