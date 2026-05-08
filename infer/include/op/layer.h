/**
 * @brief 算子层基类体系声明
 *
 * 定义了三层继承结构：
 *   - BaseLayer：最基础抽象，包含设备类型、层类型、数据类型、层名称
 *   - Layer：继承 BaseLayer，添加输入/输出张量管理、张量校验、CUDA 配置、forward 重载
 *   - LayerParam：继承 Layer，添加权重（weight）和量化参数（scales、group_size）管理
 *
 * 所有具体算子（Add、Matmul、MHA 等）都继承自 Layer 或 LayerParam。
 */
#ifndef INFER_INCLUDE_OP_LAYER_H_
#define INFER_INCLUDE_OP_LAYER_H_
#include <base/cuda_config.h>
#include <string>
#include <vector>
#include "base/base.h"
#include "tensor/tensor.h"

namespace op {

class Layer;

/** @brief 算子层类型枚举 */
enum class LayerType : uint8_t {
  kLayerUnknown = 0,
  kLayerLinear = 1,
  kLayerEncode = 2,
  kLayerEmbedding = 3,
  kLayerRMSNorm = 4,
  kLayerMatmul = 5,
  kLayerRoPe = 6,
  kLayerMHA = 7,
  kLayerSoftmax = 8,
  kLayerAdd = 9,
  kLayerSwiGLU = 10,
};

/** @brief 算子层最基础抽象：设备类型、层类型、数据类型、名称 */
class BaseLayer {
 public:
  explicit BaseLayer(base::DeviceType device_type, LayerType layer_type, base::DataType data_type,
                     std::string layer_name = "");

  base::DataType data_type() const;

  LayerType layer_type() const;

  virtual base::Status init() = 0;     // 层初始化（分配内存等）

  virtual base::Status forward() = 0;  // 前向传播（子类实现具体计算）

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& input3, const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& input3, const tensor::Tensor& input4,
                               const tensor::Tensor& output1) = 0;

  virtual base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                               const tensor::Tensor& input3, const tensor::Tensor& input4,
                               const tensor::Tensor& input5, const tensor::Tensor& output1) = 0;

  virtual void set_input(int32_t idx, const tensor::Tensor& input) = 0;

  virtual void set_output(int32_t idx, const tensor::Tensor& output) = 0;

  virtual size_t input_size() const = 0;

  virtual size_t output_size() const = 0;

  virtual base::Status check() const = 0;

  virtual tensor::Tensor& get_input(int32_t idx) = 0;

  virtual tensor::Tensor& get_output(int32_t idx) = 0;

  virtual const tensor::Tensor& get_input(int32_t idx) const = 0;

  virtual const tensor::Tensor& get_output(int32_t idx) const = 0;

  virtual base::Status set_weight(int32_t idx, const tensor::Tensor& weight);

  virtual base::Status set_weight(int32_t idx, const std::vector<int32_t>& dims,
                                  const void* weight_ptr,
                                  base::DeviceType device_type = base::DeviceType::kDeviceUnknown);

  /** @brief 获取层名称 */
  const std::string& get_layer_name() const;

  void set_layer_name(const std::string& layer_name);

  base::DeviceType device_type() const;

  void set_device_type(base::DeviceType device_type);

 protected:
  std::string layer_name_;                          // 层名称
  LayerType layer_type_ = LayerType::kLayerUnknown; // 层类型
  base::DataType data_type_ = base::DataType::kDataTypeUnknown;  // 数据类型
  base::DeviceType device_type_ = base::DeviceType::kDeviceUnknown;  // 设备类型
};

/** @brief 通用算子层：添加输入/输出张量管理、校验和 CUDA 配置 */
class Layer : public BaseLayer {
 public:
  explicit Layer(base::DeviceType device_type, LayerType layer_type, std::string layer_name = "");

  base::Status init() override;

  /**
   * @brief 基础张量校验：检查非空、设备类型、数据类型
   */
  base::Status check_tensor(const tensor::Tensor& tensor, base::DeviceType device_type,
                            base::DataType data_type) const;

  /**
   * @brief 带维度校验的张量检查（变参：期望的各维度大小）
   */
  base::Status check_tensor_with_dim(const tensor::Tensor& tensor, base::DeviceType device_type,
                                     base::DataType data_type, ...) const;

  base::Status check() const override;

  base::Status forward() override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& input3, const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& input3, const tensor::Tensor& input4,
                       const tensor::Tensor& output1) override;

  base::Status forward(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& input3, const tensor::Tensor& input4,
                       const tensor::Tensor& input5, const tensor::Tensor& output1) override;

  void set_input(int32_t idx, const tensor::Tensor& input) override;

  void set_output(int32_t idx, const tensor::Tensor& output) override;

  const tensor::Tensor& get_input(int32_t idx) const override;

  const tensor::Tensor& get_output(int32_t idx) const override;

  tensor::Tensor& get_input(int32_t idx) override;

  tensor::Tensor& get_output(int32_t idx) override;

  size_t input_size() const override;

  size_t output_size() const override;

  void reset_input_size(size_t size);

  void reset_output_size(size_t size);

  /** @brief 将输入/输出张量迁移到 CUDA 设备 */
  virtual void to_cuda();

  /** @brief 设置 CUDA 配置（stream 等） */
  void set_cuda_config(std::shared_ptr<kernel::CudaConfig> config);

  std::shared_ptr<kernel::CudaConfig> cuda_config() const;

 protected:
  std::vector<tensor::Tensor> inputs_;    // 输入张量列表
  std::vector<tensor::Tensor> outputs_;   // 输出张量列表
  std::shared_ptr<kernel::CudaConfig> cuda_config_;  // CUDA 配置
};

/** @brief 带参数的算子层：添加权重和量化参数管理（Matmul、RMSNorm、Embedding） */
class LayerParam : public Layer {
 public:
  explicit LayerParam(base::DeviceType device_type, LayerType layer_type,
                      bool is_quant_layer = false, std::string layer_name = "");

  size_t weight_size() const;

  void reset_weight_size(size_t size);

  tensor::Tensor& get_weight(int32_t idx);

  const tensor::Tensor& get_weight(int32_t idx) const;

  void to_cuda() override;

  base::Status set_weight(int32_t idx, const tensor::Tensor& weight) override;

  base::Status set_weight(int32_t idx, const std::vector<int32_t>& dims, const void* weight_ptr,
                          base::DeviceType device_type = base::DeviceType::kDeviceUnknown) override;

  /** @brief 设置量化 scales 张量 */
  void set_scales(const tensor::Tensor& scales);

  /** @brief 设置量化 group_size（每组 INT8 对应的 scale 粒度） */
  void set_group_size(int32_t group_size);

  int32_t get_scale_num() const;

 protected:
  int32_t group_size_ = 0;          // INT8 量化的 group 大小
  bool is_quant_layer_ = false;     // 是否使用 INT8 量化权重
  tensor::Tensor scales_;           // 量化 scales（per-group 浮点缩放因子）
  std::vector<tensor::Tensor> weights_;  // 权重张量列表
};
}  // namespace op
#endif  // INFER_INCLUDE_OP_LAYER_H_
