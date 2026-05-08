/**
 * @brief 逐元素加法算子层实现
 *
 * VecAddLayer 将两个同维度的输入张量逐元素相加，结果写入输出张量。
 * 内部通过工厂函数 get_add_kernel() 获取对应设备（CPU/CUDA）的加法 kernel。
 */
#include "op/add.h"
#include "kernels/kernels_interface.h"
namespace op {

/**
 * @brief 构造函数
 * @param device_type 运行设备类型（CPU 或 CUDA）
 */
VecAddLayer::VecAddLayer(base::DeviceType device_type)
    : Layer(device_type, LayerType::kLayerAdd, "Add") {
  reset_input_size(2);   // 两个输入张量
  reset_output_size(1);  // 一个输出张量
}

/**
 * @brief 检查输入输出张量的合法性
 *
 * 验证两个输入张量与输出张量的设备类型、数据类型和元素个数是否一致。
 * @return 成功返回 Success，否则返回对应的错误状态
 */
base::Status VecAddLayer::check() const {
  tensor::Tensor input1 = this->get_input(0);
  tensor::Tensor input2 = this->get_input(1);
  int32_t size = input1.size();
  base::Status status;
  status = check_tensor_with_dim(input1, device_type_, data_type_, size);
  if (!status) {
    LOG(ERROR) << "The input tensor 1 error in the add layer.";
    return status;
  }

  status = check_tensor_with_dim(input2, device_type_, data_type_, size);
  if (!status) {
    LOG(ERROR) << "The input tensor 2 error in the add layer.";
    return status;
  }

  status = check_tensor_with_dim(get_output(0), device_type_, data_type_, size);
  if (!status) {
    LOG(ERROR) << "The output tensor error in the add layer.";
    return status;
  }
  return base::error::Success();
}

base::Status VecAddLayer::forward() {
  auto status = this->check();
  if (!status) {
    return status;
  }
  auto input1 = this->get_input(0);
  auto input2 = this->get_input(1);
  auto output = this->get_output(0);
  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);
  }
  kernel::get_add_kernel(device_type_)(input1, input2, output,
                                       cuda_config_ ? cuda_config_->stream : nullptr);
  return base::error::Success();
}

}  // namespace op