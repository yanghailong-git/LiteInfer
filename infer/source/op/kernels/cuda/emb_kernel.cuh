#ifndef EMB_KERNEL_H
#define EMB_KERNEL_H
#include "tensor/tensor.h"

namespace kernel {

/**
 * @brief CUDA 词嵌入查找内核
 *
 * 根据 input 中的 token ID，从 weight（嵌入矩阵）中查找对应的嵌入向量，
 * 写入 output。每个 token 对应 weight 中的一行。
 *
 * @param input      输入 token ID 张量（Int32，CPU 或 GPU）
 * @param weight     嵌入权重矩阵 [vocab_size, dim]（GPU 显存）
 * @param output     输出嵌入张量 [token_num, dim]（GPU 显存）
 * @param vocab_size 词表大小（用于越界检查）
 * @param stream     CUDA 流（异步执行时使用）
 */
void emb_kernel_cu(const tensor::Tensor& input, const tensor::Tensor& weight,
                   const tensor::Tensor& output, int32_t vocab_size, void* stream = nullptr);

}  // namespace kernel

#endif  // EMB_KERNEL_H
