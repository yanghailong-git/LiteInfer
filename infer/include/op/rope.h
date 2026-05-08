/**
 * @brief 旋转位置编码（RoPE）算子层声明
 *
 * 对 Query 和 Key 张量应用旋转位置编码，利用预计算的 sin/cos 缓存表注入位置信息。
 */
#ifndef INFER_INCLUDE_OP_ROPE_H_
#define INFER_INCLUDE_OP_ROPE_H_
#include "layer.h"
namespace op {

class RoPELayer : public Layer {
 public:
  explicit RoPELayer(base::DeviceType device_type, int32_t dim, int32_t kv_dim, int32_t head_size);

  base::Status check() const override;

  base::Status forward() override;

 private:
  int32_t dim_ = 0;
  int32_t kv_dim_ = 0;
  int32_t head_size_ = 0;
};
}  // namespace op
#endif  // INFER_INCLUDE_OP_ROPE_H_
