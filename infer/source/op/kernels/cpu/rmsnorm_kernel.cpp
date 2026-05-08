#include "rmsnorm_kernel.h"

namespace kernel {

/**
 * @brief CPU RMSNorm 内核实现
 *
 * 计算公式：output = weight × (input / sqrt(mean(input^2) + eps))
 *
 * 其中 eps 根据编译选项区分：
 * - Qwen2/Qwen3: 1e-6
 * - 其他（LLaMA2/LLaMA3）: 1e-5
 *
 * 使用 Armadillo 的 fvec 进行高效向量化计算。
 */
void rmsnorm_kernel_cpu(const tensor::Tensor& input, const tensor::Tensor& weight,
                        const tensor::Tensor& output, void* stream) {
  UNUSED(stream);
  CHECK(!input.is_empty());
  CHECK(!weight.is_empty());
  CHECK(!output.is_empty());

  CHECK(input.device_type() == base::DeviceType::kDeviceCPU &&
        weight.device_type() == base::DeviceType::kDeviceCPU &&
        output.device_type() == base::DeviceType::kDeviceCPU);

  const float* in_ptr = input.ptr<float>();
  const float* wei_ptr = weight.ptr<float>();
  const float* out_ptr = output.ptr<float>();
  const int32_t dim = static_cast<int32_t>(input.size());

  // 创建零拷贝向量视图
  arma::fvec in_tensor(const_cast<float*>(in_ptr), dim, false, true);
  arma::fvec out_tensor(const_cast<float*>(out_ptr), dim, false, true);
  arma::fvec wei_tensor(const_cast<float*>(wei_ptr), dim, false, true);

#if defined(QWEN2_SUPPORT) || defined(QWEN3_SUPPORT)
  const float eps = 1e-6f;
#else
  const float eps = 1e-5f;
#endif

  // RMS = sqrt(mean(x^2) + eps)
  const float mean = arma::as_scalar(arma::mean(arma::pow(in_tensor, 2))) + eps;
  const float rsqrt = 1.f / std::sqrt(mean);
  // 逐元素乘法：output = weight * (input / RMS)
  out_tensor = wei_tensor % (rsqrt * in_tensor);
}

}  // namespace kernel
