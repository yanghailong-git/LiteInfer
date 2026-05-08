#include "emb_kernel.h"

namespace kernel {

/**
 * @brief CPU 词嵌入查找内核实现
 *
 * 对 input 中的每个 token ID，从 weight 嵌入矩阵中查找对应行，
 * 通过 CPU 内存拷贝将嵌入向量复制到 output 的对应位置。
 *
 * weight 布局：[vocab_size, dim]，每行对应一个 token 的嵌入向量。
 */
void emb_kernel_normal(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, int32_t vocab_size, void* stream) {
  CHECK(!input.is_empty());
  CHECK(!weight.is_empty());
  const int32_t input_num = static_cast<int32_t>(input.size());
  const int32_t weight_dim = weight.get_dim(1);
  CHECK(weight.device_type() == output.device_type());
  CHECK(input.device_type() == base::DeviceType::kDeviceCPU);

  const auto allocator = base::CPUDeviceAllocatorFactory::get_instance();
  for (int32_t i = 0; i < input_num; ++i) {
    int32_t token = *input.ptr<int32_t>(i);
    if (token > vocab_size) {
      LOG(FATAL) << "Token index is greater than vocab size.";
    } else {
      // 目标地址：output 中第 i 个 token 对应的嵌入向量位置
      float* dest_ptr = const_cast<float*>(output.ptr<float>(i * weight_dim));
      // 源地址：weight 中第 token 行对应的嵌入向量位置
      float* src_ptr = const_cast<float*>(weight.ptr<float>(token * weight_dim));
      if (weight.device_type() == base::DeviceType::kDeviceCPU) {
        allocator->memcpy(src_ptr, dest_ptr, weight_dim * sizeof(float),
                          base::MemcpyKind::kMemcpyCPU2CPU);
      } else {
        LOG(FATAL) << "Unknown device type of weight tensor in the embedding layer.";
      }
    }
  }
}

}  // namespace kernel
