#include "scale_kernel.h"

namespace kernel {

/**
 * @brief CPU 原地缩放内核实现
 *
 * 使用 Armadillo 的 fvec 将张量包装为向量视图，
 * 执行 tensor = tensor * scale 的逐元素缩放（结果原地写回）。
 */
void scale_inplace_cpu(float scale, const tensor::Tensor& tensor, void* stream) {
  UNUSED(stream);
  CHECK(tensor.is_empty() == false);
  // 创建零拷贝向量视图，直接修改底层数据
  arma::fvec tensor_mat(const_cast<float*>(tensor.ptr<float>()), tensor.size(), false, true);
  tensor_mat = tensor_mat * scale;
}

}  // namespace kernel
