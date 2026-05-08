/**
 * @brief SwiGLU 激活算子层声明
 *
 * SwiGLU = Swish(input1) ⊙ input2，在 Transformer FFN 中作为门控激活函数。
 */
#ifndef LLAMA_INFER_INCLUDE_OP_SWIGLU_H_
#define LLAMA_INFER_INCLUDE_OP_SWIGLU_H_
#include "layer.h"
namespace op {

class SwiGLULayer : public op::Layer {
 public:
  explicit SwiGLULayer(base::DeviceType device_type, int32_t hidden_dim);

  base::Status check() const override;

  base::Status forward() override;

 private:
  int32_t hidden_dim_ = 0;
};
}  // namespace op
#endif  // LLAMA_INFER_INCLUDE_OP_SWIGLU_H_
