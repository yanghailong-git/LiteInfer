#ifndef ARGMAX_KERNEL_CUH
#define ARGMAX_KERNEL_CUH

namespace kernel {

/**
 * @brief CUDA Argmax 内核
 *
 * 在输入数组中查找最大值的索引位置。
 *
 * @param input_ptr 输入数据指针（GPU 显存）
 * @param size      数组元素个数
 * @param stream    CUDA 流（异步执行时使用）
 * @return 最大值对应的索引
 */
size_t argmax_kernel_cu(const float* input_ptr, size_t size, void* stream);

}  // namespace kernel

#endif  // ARGMAX_KERNEL_CUH
