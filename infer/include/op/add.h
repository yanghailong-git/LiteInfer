/**
 * @brief 逐元素加法算子层声明
 *
 * 将两个同维度的输入张量逐元素相加，结果写入输出张量。
 */
#ifndef INFER_INCLUDE_OP_ADD_H
#define INFER_INCLUDE_OP_ADD_H
#include "base/base.h"
#include "layer.h"
namespace op {

class VecAddLayer : public Layer {
 public:
  explicit VecAddLayer(base::DeviceType device_type);

  base::Status check() const override;

  base::Status forward() override;
};
}  // namespace op
#endif  // INFER_INCLUDE_OP_ADD_H