#ifndef SCALE_SUM_KERNEL_H
#define SCALE_SUM_KERNEL_H
#include <tensor/tensor.h>

namespace kernel {

/**
 * @brief CPU 加权求和内核
 *
 * 对 value 张量按 scale 系数加权后累加到 output：
 *   output += sum_{i=0}^{pos} scale[i] * value[i * stride]
 *
 * @param value  待加权的值张量
 * @param scale  权重系数张量
 * @param output 累加输出张量
 * @param pos    累加的最大索引（包含）
 * @param size   每个向量的长度
 * @param stride value 中相邻向量之间的步长
 * @param stream CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void scale_sum_kernel_cpu(const tensor::Tensor& value, const tensor::Tensor& scale,
                          const tensor::Tensor& output, int pos, int size, int stride,
                          void* stream = nullptr);

}  // namespace kernel

#endif  // SCALE_SUM_KERNEL_H
