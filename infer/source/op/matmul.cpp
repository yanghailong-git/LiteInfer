/**
 * @brief 矩阵乘法（Matmul）算子层实现
 *
 * MatmulLayer 执行矩阵乘法 y = x · W^T (+ bias)。支持两种模式：
 *   - FP32：标准浮点矩阵乘法
 *   - INT8 量化：权重以 INT8 存储，通过 per-group scale 在计算时动态反量化
 *
 * 当 has_bias_ 为 true 时，乘法结果还会与 bias 做逐元素加法。
 */
#include "op/matmul.h"
#include "kernels/cpu/matmul_kernel.h"
#include "kernels/kernels_interface.h"
namespace op {

/**
 * @brief 构造函数
 * @param device_type    运行设备类型
 * @param dim0           输出维度（weight 的行数）
 * @param dim1           输入维度（weight 的列数）
 * @param is_quant_layer 是否使用 INT8 量化权重
 * @param has_bias       是否包含偏置项
 */
MatmulLayer::MatmulLayer(base::DeviceType device_type, int32_t dim0, int32_t dim1,
                         bool is_quant_layer, bool has_bias)
    : LayerParam(device_type, LayerType::kLayerMatmul, is_quant_layer, "Matmul"),
      dim0_(dim0),
      dim1_(dim1),
      has_bias_(has_bias) {
  reset_input_size(1);   // 输入向量 x
  reset_output_size(1);  // 输出向量 y
  reset_weight_size(1);  // 权重矩阵 W
  if (has_bias_) {
    bias_.resize(1);     // 偏置向量 b
  }
}

base::Status MatmulLayer::check() const {
  auto status = check_tensor_with_dim(get_input(0), device_type_, data_type_, dim1_);
  if (!status) {
    LOG(ERROR) << "The input tensor error in the matmul layer.";
    return status;
  }

  if (!is_quant_layer_) {
    status = check_tensor_with_dim(get_weight(0), device_type_, data_type_, dim0_, dim1_);
    if (!status) {
      LOG(ERROR) << "The weight tensor error in the matmul layer.";
      return status;
    }
  } else {
    status = check_tensor_with_dim(get_weight(0), device_type_, base::DataType::kDataTypeInt8,
                                   dim0_, dim1_);
    if (!status) {
      LOG(ERROR) << "The weight tensor error in the matmul layer.";
      return status;
    }
  }

  if (is_quant_layer_) {
    status = check_tensor_with_dim(scales_, device_type_, base::DataType::kDataTypeFp32, scales_.size());
    if (!status) {
      LOG(ERROR) << "The scale tensor error in the matmul layer.";
      return status;
    }
  }

  status = check_tensor_with_dim(get_output(0), device_type_, data_type_, dim0_);
  if (!status) {
    LOG(ERROR) << "The output tensor error in the matmul layer.";
    return status;
  }
  return base::error::Success();
}

/**
 * @brief 前向传播：执行矩阵乘法（可选量化）和偏置加法
 * @return 成功返回 Success
 *
 * 流程：
 *   1) 量化模式 → 调用 INT8 matmul kernel（带 group-wise scales）
 *   2) 普通模式 → 调用 FP32 matmul kernel
 *   3) 若有 bias → 调用 add kernel 将 bias 加到输出上
 */
base::Status MatmulLayer::forward() {
  auto status = check();
  if (!status) {
    return status;
  }
  if (device_type_ == base::DeviceType::kDeviceCUDA) {
    CHECK(cuda_config_ != nullptr);
  }
  if (is_quant_layer_) {
    kernel::get_matmul_kernel_quant8(device_type_)(get_input(0), get_weight(0), get_output(0),
                                                   group_size_, scales_,
                                                   cuda_config_ ? cuda_config_.get() : nullptr);
  } else {
    kernel::get_matmul_kernel(device_type_)(get_input(0), get_weight(0), get_output(0), 1.f,
                                            cuda_config_ ? cuda_config_.get() : nullptr);
  }

  if (has_bias_) {
    kernel::get_add_kernel(device_type_)(get_output(0), get_bias(0), get_output(0),
                                            cuda_config_ ? cuda_config_->stream : nullptr);
  }

  return base::error::Success();
}

/**
 * @brief 设置偏置向量
 * @param idx          偏置索引（目前仅支持 0）
 * @param dim          偏置向量长度
 * @param bias_ptr     偏置数据指针
 * @param device_type  偏置数据所在设备类型
 * @return 成功返回 Success
 *
 * 量化模式下，偏置也以 INT8 存储，并伴随 per-group scales。
 */
base::Status MatmulLayer::set_bias(int32_t idx, int32_t& dim, const void* bias_ptr,
                                   base::DeviceType device_type) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, bias_.size());
  CHECK_NE(bias_ptr, nullptr);

  size_t size = dim * sizeof(float);
  std::shared_ptr<base::Buffer> buffer =
      std::make_shared<base::Buffer>(size, nullptr, const_cast<void*>(bias_ptr), true);
  if (device_type != base::DeviceType::kDeviceUnknown) {
    buffer->set_device_type(device_type);
  }

  if (!is_quant_layer_) {
    tensor::Tensor bias(base::DataType::kDataTypeFp32, dim);
    bias.set_device_type(device_type);
    CHECK(bias.assign(buffer));
    // LOG(INFO) << "bias:" << bias.index<float>(0);
    bias_.at(idx) = bias;
  } else {
    // is quant layer
    tensor::Tensor bias(base::DataType::kDataTypeInt8, dim);
    bias.set_device_type(device_type);
    CHECK(bias.assign(buffer));
    bias_.at(idx) = bias;

    const int32_t bias_size = static_cast<int32_t>(bias.size());
    CHECK(bias_size % group_size_ == 0);

    int32_t scale_nums = bias_size / group_size_;
    scales_ = tensor::Tensor{base::DataType::kDataTypeFp32, scale_nums, false, nullptr,
                             reinterpret_cast<float*>((int8_t*)bias_ptr + bias_size)};
    scales_.set_device_type(device_type);
  }

  return base::error::Success();
}

/**
 * @brief 获取可变的偏置张量
 * @param idx 偏置索引
 * @return 偏置张量引用
 */
tensor::Tensor& MatmulLayer::get_bias(int32_t idx) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, bias_.size());
  return bias_.at(idx);
}

/**
 * @brief 获取只读的偏置张量
 * @param idx 偏置索引
 * @return 偏置张量常量引用
 */
const tensor::Tensor& MatmulLayer::get_bias(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, bias_.size());
  return bias_.at(idx);
}

/**
 * @brief 将层内的张量（weight 和 bias）迁移到 CUDA 设备
 */
void MatmulLayer::to_cuda() {
  LayerParam::to_cuda();  // 迁移 weight 和 scales
  if (has_bias_) {        // 迁移 bias
    for (auto& bias : bias_) {
      bias.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
    }
  }
}

}  // namespace op