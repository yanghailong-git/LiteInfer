/**
 * @brief RMSNorm 归一化层实现
 *
 * RmsNormLayer 对输入张量执行 Root Mean Square Layer Normalization：
 *   output = input / RMS(input) * weight
 * 其中 RMS = sqrt(mean(x^2) + eps)。
 *
 * 支持两种模式：
 *   - 输入为 1D：使用标准 RMSNorm kernel（用于 input norm / post-attention norm）
 *   - 输入为多行：使用指定维度的 RMSNorm kernel（用于 Qwen3 的 Q/K per-head norm）
 */
#include "op/rmsnorm.h"
#include <cuda_runtime_api.h>
#include <armadillo>
#include "kernels/cpu/rmsnorm_kernel.h"
#include "kernels/kernels_interface.h"
namespace op {

/**
 * @brief 构造函数
 * @param device_type 运行设备类型
 * @param dim         归一化维度（每行/每向量参与计算的元素个数）
 */
RmsNormLayer::RmsNormLayer(base::DeviceType device_type, int32_t dim)
    : LayerParam(device_type, LayerType::kLayerRMSNorm, false, "RMSNorm"), dim_(dim) {
  reset_input_size(1);
  reset_output_size(1);
  reset_weight_size(1);  // 可学习的缩放权重 gamma
}

/**
 * @brief 前向传播：根据输入维度选择对应 RMSNorm kernel
 * @return 成功返回 Success
 */
base::Status RmsNormLayer::forward() {
  auto status = check();
  if (!status) {
    return status;
  }
  auto input = this->get_input(0);
  auto weight = this->get_weight(0);
  auto output = this->get_output(0);
  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);
  }
  if (input.dims_size() == 1) {
    kernel::get_rmsnorm_kernel(device_type_)(input, weight, output,
                                             cuda_config_ ? cuda_config_->stream : nullptr);
  } else {
    kernel::get_rmsnorm_dim_kernel(device_type_)(input, weight, output, dim_,
                                                 cuda_config_ ? cuda_config_->stream : nullptr);
  }

  return base::error::Success();
}

base::Status RmsNormLayer::check() const {
  int32_t dim_size = get_input(0).dims_size();
  if (dim_size > 1) {
    int dim_head_size = get_input(0).get_dim(dim_size - 1);
    if (dim_head_size == dim_) {
      return base::error::Success();
    } else {
      return base::error::InvalidArgument("The tensor has a wrong dim in dim -1");
    }
  } else {
    auto status = check_tensor_with_dim(get_input(0), device_type_, data_type_, dim_);
    if (!status) {
      LOG(ERROR) << "The input tensor error in the rmsnorm layer.";
      return status;
    }

    status = check_tensor_with_dim(get_weight(0), device_type_, data_type_, dim_);
    if (!status) {
      LOG(ERROR) << "The weight tensor error in the rmsnorm layer.";
      return status;
    }

    status = check_tensor_with_dim(get_output(0), device_type_, data_type_, dim_);
    if (!status) {
      LOG(ERROR) << "The output tensor error in the rmsnorm layer.";
      return status;
    }
    return base::error::Success();
  }
}

}  // namespace op