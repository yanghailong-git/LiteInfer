#include "matmul_kernel.h"
#include "../kernels_interface.h"
#include "base/base.h"

namespace kernel {

/**
 * @brief CPU 矩阵乘法内核实现
 *
 * 使用 Armadillo 的 fmat 将张量包装为矩阵视图，执行：
 *   output = input × weight^T × scale
 *
 * 注意 Armadillo 是列主序（column-major），所以维度参数需要转置理解：
 * - input_mat  视为 [in_dim1, in_dim0]（列主序）
 * - weight_mat 视为 [wei_dim1, wei_dim0]（列主序）
 * - output_mat 视为 [in_dim1, wei_dim0]（列主序）
 */
void matmul_kernel_cpu(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, float scale, const CudaConfig* config) {
  UNUSED(config);
  CHECK(input.is_empty() == false);
  CHECK(weight.is_empty() == false);
  CHECK(output.is_empty() == false);
  CHECK(input.device_type() == base::DeviceType::kDeviceCPU);
  CHECK(weight.device_type() == base::DeviceType::kDeviceCPU);
  CHECK(output.device_type() == base::DeviceType::kDeviceCPU);

  const float* input_ptr = input.ptr<float>();
  const float* weight_ptr = weight.ptr<float>();
  const float* output_ptr = output.ptr<float>();

  // 解析 input 维度：支持 1D（向量）或 2D（矩阵）
  int32_t in_dim1 = 1;
  int32_t in_dim0 = 1;
  if (input.dims_size() == 2) {
    in_dim0 = input.get_dim(0);
    in_dim1 = input.get_dim(1);
  } else if (input.dims_size() == 1) {
    in_dim0 = input.get_dim(0);
  } else {
    LOG(FATAL) << "The input tensor has a wrong dim size.";
  }

  CHECK_EQ(weight.dims_size(), 2);
  const int32_t wei_dim0 = weight.get_dim(0);
  const int32_t wei_dim1 = weight.get_dim(1);
  CHECK_EQ(in_dim0, wei_dim1);  // 内维匹配：input 的行数 = weight 的列数

  CHECK_EQ(output.size(), wei_dim0 * in_dim1);

  // Armadillo fmat(data, n_cols, n_rows, copy_mem, strict) —— 列主序
  arma::fmat input_mat(const_cast<float*>(input_ptr), in_dim1, in_dim0, false, true);
  arma::fmat weight_mat(const_cast<float*>(weight_ptr), wei_dim1, wei_dim0, false, true);
  arma::fmat output_mat(const_cast<float*>(output_ptr), in_dim1, wei_dim0, false, true);
  output_mat = ((input_mat * weight_mat)) * scale;
}

}  // namespace kernel
