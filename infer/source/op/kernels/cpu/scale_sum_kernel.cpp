#include "scale_sum_kernel.h"
#include <armadillo>
#include "base/base.h"

namespace kernel {

/**
 * @brief CPU 加权求和内核实现
 *
 * 计算 output += sum_{i=0}^{pos} scale[i] * value[i * stride]
 * 用于 MHA 中对 value_cache 按 attention score 加权求和。
 *
 * @param value  值向量张量（通常指向 value_cache 的某个 head）
 * @param scale  权重系数张量（即 softmax 后的 attention score）
 * @param output 累加输出张量
 * @param pos    最大累加索引（包含，对应当前已生成的 token 数）
 * @param size   每个向量的长度（通常为 head_size）
 * @param stride value 中相邻向量之间的步长（通常为 kv_dim）
 * @param stream CUDA 流（CPU 实现中不使用）
 */
void scale_sum_kernel_cpu(const tensor::Tensor& value, const tensor::Tensor& scale,
                          const tensor::Tensor& output, int pos, int size, int stride,
                          void* stream) {
  UNUSED(stream);
  CHECK_EQ(value.is_empty(), false);
  CHECK_EQ(scale.is_empty(), false);
  CHECK_EQ(output.is_empty(), false);
  CHECK_EQ(size, value.size());
  CHECK_EQ(size, output.size());

  arma::fvec scale_vec(const_cast<float*>(scale.ptr<float>()), scale.size(), false, true);
  arma::fvec output_vec(const_cast<float*>(output.ptr<float>()), output.size(), false, true);

  // 遍历每个时间步 t，将 scale[t] * value[t] 累加到 output
  for (int i = 0; i <= pos; ++i) {
    arma::fvec value_vec(const_cast<float*>(value.ptr<float>()) + i * stride, value.size(), false,
                         true);
    output_vec += scale_vec[i] * value_vec;
  }
}

}  // namespace kernel
