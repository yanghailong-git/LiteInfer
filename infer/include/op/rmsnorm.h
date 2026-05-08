/**
 * @brief RMSNorm 归一化算子层声明
 *
 * 执行 Root Mean Square Layer Normalization：output = input / RMS(input) * weight。
 * 支持标准版（1D 输入）和指定维度版（多行输入，用于 Qwen3 的 Q/K norm）。
 */
#ifndef INFER_INCLUDE_OP_RMSNORM_H_
#define INFER_INCLUDE_OP_RMSNORM_H_
#include "layer.h"
namespace op {

class RmsNormLayer : public LayerParam {
 public:
  explicit RmsNormLayer(base::DeviceType device_type, int32_t dim);

  base::Status check() const override;

  base::Status forward() override;

 private:
  int32_t dim_ = 0;
};
}  // namespace op
#endif  // INFER_INCLUDE_OP_RMSNORM_H_
