#include "swiglu_kernel.h"

namespace kernel {

/**
 * @brief CPU SwiGLU 激活内核实现
 *
 * 计算流程：
 * 1. input1 = input1 × sigmoid(input1)    （Swish 门控）
 * 2. output = input1 ⊙ input2             （逐元素乘法门控输出）
 *
 * 其中 sigmoid(x) = 1 / (1 + exp(-x))
 */
void swiglu_kernel_cpu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                       const tensor::Tensor& output, void* stream) {
  UNUSED(stream);
  CHECK_EQ(input1.is_empty(), false);
  CHECK_EQ(input2.is_empty(), false);
  CHECK_EQ(output.is_empty(), false);

  CHECK(input1.device_type() == base::DeviceType::kDeviceCPU);
  CHECK(input2.device_type() == base::DeviceType::kDeviceCPU);
  CHECK(output.device_type() == base::DeviceType::kDeviceCPU);

  // 创建零拷贝向量视图
  arma::fvec input1_vec(const_cast<float*>(input1.ptr<float>()), input1.size(), false, true);
  arma::fvec input2_vec(const_cast<float*>(input2.ptr<float>()), input2.size(), false, true);
  arma::fvec output_vec(const_cast<float*>(output.ptr<float>()), output.size(), false, true);

  // Step 1: Swish 激活：input1 = input1 * sigmoid(input1)
  input1_vec %= (1.0f / (1.0f + arma::exp(-input1_vec)));
  // Step 2: 逐元素乘法：output = input1 * input2
  output_vec = input1_vec % input2_vec;
}

}  // namespace kernel
