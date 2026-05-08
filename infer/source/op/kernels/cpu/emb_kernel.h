#ifndef INFER_EMB_KERNEL_H
#define INFER_EMB_KERNEL_H
#include "base/base.h"
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CPU 词嵌入查找内核
 *
 * 根据 input 中的 token ID，从 weight（嵌入矩阵）中查找对应的嵌入向量，
 * 写入 output。每个 token 对应 weight 中的一行。
 *
 * @param input      输入 token ID 张量（Int32）
 * @param weight     嵌入权重矩阵 [vocab_size, dim]
 * @param output     输出嵌入张量 [token_num, dim]
 * @param vocab_size 词表大小（用于越界检查）
 * @param stream     CUDA 流（CPU 实现中不使用，为统一接口保留）
 */
void emb_kernel_normal(const tensor::Tensor& input, const tensor::Tensor& weight,
                       const tensor::Tensor& output, int32_t vocab_size,
                       void* stream = nullptr);

}  // namespace kernel

#endif  // INFER_EMB_KERNEL_H
