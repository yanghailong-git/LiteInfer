/**
 * @brief Layer 基类与 LayerParam 实现
 *
 * 本文件定义了 LiteInfer 中所有算子层的公共基类：
 *   - BaseLayer：最基础的层抽象，包含设备类型、层类型、数据类型、层名称
 *   - Layer：继承 BaseLayer，添加了输入/输出张量管理、张量校验、CUDA 配置、
 *            多输入 forward 重载等通用功能
 *   - LayerParam：继承 Layer，添加了权重（weight）和量化参数（scales、group_size）管理，
 *                 用于需要学习参数或量化参数的层（如 Matmul、RMSNorm、Embedding）
 */
#include "op/layer.h"
#include <base/cuda_config.h>
#include <glog/logging.h>
#include <cstdarg>
#include <numeric>
#include <utility>

namespace op {

// ==================== BaseLayer ====================

BaseLayer::BaseLayer(base::DeviceType device_type, LayerType layer_type, base::DataType data_type,
                     std::string layer_name)
    : device_type_(device_type),
      layer_type_(layer_type),
      data_type_(data_type),
      layer_name_(std::move(layer_name)) {}

base::DataType BaseLayer::data_type() const { return data_type_; }

LayerType BaseLayer::layer_type() const { return layer_type_; }

/** @brief 基类默认实现：不支持直接设置权重，子类可覆盖 */
base::Status BaseLayer::set_weight(int32_t idx, const tensor::Tensor& weight) {
  return base::error::FunctionNotImplement();
}

/** @brief 基类默认实现：不支持从原始指针设置权重，子类可覆盖 */
base::Status BaseLayer::set_weight(int32_t idx, const std::vector<int32_t>& dims,
                                   const void* weight_ptr, base::DeviceType device_type) {
  return base::error::FunctionNotImplement();
}

const std::string& BaseLayer::get_layer_name() const { return layer_name_; }

void BaseLayer::set_layer_name(const std::string& layer_name) { layer_name_ = layer_name; }
base::DeviceType BaseLayer::device_type() const { return device_type_; }

void BaseLayer::set_device_type(base::DeviceType device_type) { device_type_ = device_type; }

// ==================== Layer ====================

Layer::Layer(base::DeviceType device_type, LayerType layer_type, std::string layer_name)
    : BaseLayer(device_type, layer_type, base::DataType::kDataTypeFp32, std::move(layer_name)) {}

base::Status Layer::init() { return base::error::Success(); }

base::Status Layer::forward() { return base::error::FunctionNotImplement(""); }

/**
 * @brief 基础张量校验：检查张量是否非空、设备类型和数据类型是否匹配
 * @param tensor      待检查张量
 * @param device_type 期望的设备类型
 * @param data_type   期望的数据类型
 * @return 校验通过返回 Success，否则返回 InvalidArgument
 */
base::Status Layer::check_tensor(const tensor::Tensor& tensor, base::DeviceType device_type,
                                 base::DataType data_type) const {
  if (tensor.is_empty()) {
    return base::error::InvalidArgument("The tensor parameter is empty.");
  }
  if (tensor.device_type() != device_type) {
    return base::error::InvalidArgument("The tensor has a wrong device type.");
  }
  if (tensor.data_type() != data_type) {
    return base::error::InvalidArgument("The tensor has a wrong data type.");
  }
  return base::error::Success();
}

/**
 * @brief 带维度校验的张量检查（变参函数）
 * @param tensor      待检查张量
 * @param device_type 期望的设备类型
 * @param data_type   期望的数据类型
 * @param ...         期望的各维度大小（int32_t），按顺序匹配 tensor 的每一维
 * @return 校验通过返回 Success，否则返回 InvalidArgument
 */
base::Status Layer::check_tensor_with_dim(const tensor::Tensor& tensor,
                                          base::DeviceType device_type, base::DataType data_type,
                                          ...) const {
  std::va_list args;
  if (tensor.is_empty()) {
    return base::error::InvalidArgument("The tensor parameter is empty.");
  }
  if (tensor.device_type() != device_type) {
    return base::error::InvalidArgument("The tensor has a wrong device type.");
  }
  if (tensor.data_type() != data_type) {
    return base::error::InvalidArgument("The tensor has a wrong data type.");
  }

  va_start(args, data_type);
  int32_t dims = tensor.dims_size();
  for (int32_t i = 0; i < dims; ++i) {
    int32_t dim = va_arg(args, int32_t);
    if (dim != tensor.get_dim(i)) {
      return base::error::InvalidArgument("The tensor has a wrong dim in dim" + std::to_string(i));
    }
  }
  va_end(args);
  return base::error::Success();
}

/** @brief 设置指定索引的输入张量 */
void Layer::set_input(int32_t idx, const tensor::Tensor& input) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, inputs_.size());
  this->inputs_.at(idx) = input;
}

/** @brief 设置指定索引的输出张量 */
void Layer::set_output(int32_t idx, const tensor::Tensor& output) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, outputs_.size());
  this->outputs_.at(idx) = output;
}

/** @brief 获取指定索引的只读输入张量 */
const tensor::Tensor& Layer::get_input(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, inputs_.size());
  return inputs_.at(idx);
}

/** @brief 获取指定索引的可写输入张量 */
tensor::Tensor& Layer::get_input(int32_t idx) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, inputs_.size());
  return inputs_.at(idx);
}

/** @brief 获取指定索引的可写输出张量 */
tensor::Tensor& Layer::get_output(int32_t idx) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, outputs_.size());
  return outputs_.at(idx);
}

/** @brief 层的输入输出校验（基类默认未实现，子类覆盖） */
base::Status Layer::check() const {
  return base::error::FunctionNotImplement("The check function is not implement yet");
}

/** @brief 获取指定索引的只读输出张量 */
const tensor::Tensor& Layer::get_output(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, outputs_.size());
  return outputs_.at(idx);
}

/** @brief 重置输入张量槽位数量 */
void Layer::reset_input_size(size_t size) { inputs_.resize(size); }

/** @brief 重置输出张量槽位数量 */
void Layer::reset_output_size(size_t size) { outputs_.resize(size); }

/**
 * @brief 将层内所有输入和输出张量迁移到 CUDA 设备
 *
 * 使用 cuda_config_->stream 执行异步内存拷贝；若 cuda_config_ 为空则使用默认流。
 */
void Layer::to_cuda() {
  for (auto& input : inputs_) {
    if (!input.is_empty()) {
      input.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
    }
  }
  for (auto& output : outputs_) {
    if (!output.is_empty()) {
      output.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
    }
  }
}

/** @brief 设置 CUDA 配置（stream、handle 等） */
void Layer::set_cuda_config(std::shared_ptr<kernel::CudaConfig> config) {
  if (!config) {
    return;
  }
  this->cuda_config_ = config;
}

/** @brief 获取当前 CUDA 配置 */
std::shared_ptr<kernel::CudaConfig> Layer::cuda_config() const { return cuda_config_; }

size_t Layer::input_size() const { return inputs_.size(); }

size_t Layer::output_size() const { return outputs_.size(); }

// ==================== LayerParam ====================

LayerParam::LayerParam(base::DeviceType device_type, LayerType layer_type, bool is_quant_layer,
                       std::string layer_name)
    : Layer(device_type, layer_type, std::move(layer_name)), is_quant_layer_(is_quant_layer) {}

/**
 * @brief 直接设置权重张量（外部已构造好的 Tensor）
 * @param idx    权重索引
 * @param weight 权重张量
 * @return 成功返回 Success
 */
base::Status LayerParam::set_weight(int32_t idx, const tensor::Tensor& weight) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  CHECK(weight.data_type() == base::DataType::kDataTypeFp32);
  if (!weight.is_empty()) {
    CHECK(weight.device_type() == device_type_);
  }
  weights_.at(idx) = weight;
  return base::error::Success();
}

/** @brief 获取指定索引的只读权重张量 */
const tensor::Tensor& LayerParam::get_weight(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  return weights_.at(idx);
}

/**
 * @brief 将层内张量（输入、输出、权重、scales）全部迁移到 CUDA
 */
void LayerParam::to_cuda() {
  Layer::to_cuda();  // 迁移输入和输出
  for (auto& weight : weights_) {  // 迁移权重
    weight.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
  }
  if (!scales_.is_empty()) {
    scales_.to_cuda(cuda_config_ ? cuda_config_->stream : nullptr);
  }
}

/**
 * @brief 从原始内存指针构造权重张量
 * @param idx          权重索引
 * @param dims         权重张量的维度列表
 * @param weight_ptr   原始权重数据指针（指向模型文件 mmap 后的内存）
 * @param device_type  权重数据所在设备类型
 * @return 成功返回 Success
 *
 * 非量化模式：直接构造 FP32 Tensor
 * 量化模式：构造 INT8 Tensor，并从 weight_ptr + weight_size 处读取 per-group scales
 */
base::Status LayerParam::set_weight(int32_t idx, const std::vector<int32_t>& dims,
                                    const void* weight_ptr, base::DeviceType device_type) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  CHECK_NE(weight_ptr, nullptr);

  size_t size = std::accumulate(dims.begin(), dims.end(), sizeof(float), std::multiplies<>());
  std::shared_ptr<base::Buffer> buffer =
      std::make_shared<base::Buffer>(size, nullptr, const_cast<void*>(weight_ptr), true);
  if (device_type != base::DeviceType::kDeviceUnknown) {
    buffer->set_device_type(device_type);
  }

  if (!is_quant_layer_) {
    tensor::Tensor weight(base::DataType::kDataTypeFp32, dims);
    weight.set_device_type(device_type);
    CHECK(weight.assign(buffer));
    weights_.at(idx) = weight;
  } else {
    // is quant layer
    tensor::Tensor weight(base::DataType::kDataTypeInt8, dims);
    weight.set_device_type(device_type);
    CHECK(weight.assign(buffer));
    weights_.at(idx) = weight;

    const int32_t weight_size = static_cast<int32_t>(weight.size());
    CHECK(weight_size % group_size_ == 0);

    int32_t scale_nums = weight_size / group_size_;
    scales_ = tensor::Tensor{base::DataType::kDataTypeFp32, scale_nums, false, nullptr,
                             reinterpret_cast<float*>((int8_t*)weight_ptr + weight_size)};
    scales_.set_device_type(device_type);
  }

  return base::error::Success();
}

/** @brief 设置量化 scales 张量 */
void LayerParam::set_scales(const tensor::Tensor& scales) {
  CHECK(!scales.is_empty());
  this->scales_ = scales;
}

/** @brief 设置量化 group_size（每组 INT8 元素对应的 scale 粒度） */
void LayerParam::set_group_size(int32_t group_size) { this->group_size_ = group_size; }

/** @brief 获取 scale 的数量（用于校验量化参数） */
int32_t LayerParam::get_scale_num() const {
  CHECK(!scales_.is_empty());
  return static_cast<int32_t>(scales_.size());
}

/** @brief 重置权重张量槽位数量 */
void LayerParam::reset_weight_size(size_t size) { weights_.resize(size); }

size_t LayerParam::weight_size() const { return weights_.size(); }

// ==================== Layer::forward 重载 ====================

/**
 * @brief 单输入单输出 forward 便捷接口
 * @param input1  输入张量
 * @param output1 输出张量
 * @return forward 执行结果
 */
base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_output(0, output1);
  return this->forward();
}

/**
 * @brief 双输入单输出 forward 便捷接口
 */
base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);

  this->set_output(0, output1);
  return this->forward();
}

/**
 * @brief 三输入单输出 forward 便捷接口
 */
base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& input3, const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);
  this->set_input(2, input3);

  this->set_output(0, output1);
  return this->forward();
}

/**
 * @brief 四输入单输出 forward 便捷接口
 */
base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& input3, const tensor::Tensor& input4,
                            const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);
  this->set_input(2, input3);
  this->set_input(3, input4);

  this->set_output(0, output1);
  return this->forward();
}

/**
 * @brief 五输入单输出 forward 便捷接口
 */
base::Status Layer::forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                            const tensor::Tensor& input3, const tensor::Tensor& input4,
                            const tensor::Tensor& input5, const tensor::Tensor& output1) {
  this->set_input(0, input1);
  this->set_input(1, input2);
  this->set_input(2, input3);
  this->set_input(3, input4);
  this->set_input(4, input5);

  this->set_output(0, output1);
  return this->forward();
}

/** @brief 获取指定索引的可写权重张量 */
tensor::Tensor& LayerParam::get_weight(int32_t idx) {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, weights_.size());
  return weights_.at(idx);
}

}  // namespace op