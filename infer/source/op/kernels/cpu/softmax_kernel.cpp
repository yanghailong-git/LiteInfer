#include "softmax_kernel.h"
#include "../kernels_interface.h"

namespace kernel {

/**
 * @brief CPU Softmax 原地计算实现
 *
 * 数值稳定版本的 softmax：
 * 1. 先求最大值 max_value
 * 2. 每个元素减 max_value 后取 exp（防止指数溢出）
 * 3. 除以总和归一化
 */
void softmax_inplace_cpu(const tensor::Tensor& input, void* stream) {
  int32_t size = static_cast<int32_t>(input.size());
  const float* input_ptr = input.ptr<float>();

  // Step 1: 找最大值（数值稳定性）
  float max_value = *std::max_element(input_ptr, input_ptr + size);

  // Step 2: exp(x - max)
  arma::fvec input_mat(const_cast<float*>(input_ptr), size, false, true);
  input_mat = arma::exp(input_mat - max_value);

  // Step 3: 除以总和归一化
  float sum_value = arma::sum(input_mat);
  input_mat = input_mat / sum_value;
}

/**
 * @brief CPU Softmax 计算（原始指针版本）
 *
 * 将原始 float 指针包装为 Tensor 后调用原地 softmax。
 */
void softmax_inplace_cpu(const float* input_ptr, size_t size) {
  tensor::Tensor input(base::DataType::kDataTypeFp32, size);
  std::shared_ptr<base::Buffer> buffer = std::make_shared<base::Buffer>(
      size * sizeof(float), nullptr, (void*)input_ptr, true);
  input.assign(buffer);
  return softmax_inplace_cpu(input);
}

}  // namespace kernel
