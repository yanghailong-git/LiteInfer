#include "model/raw_model_data.h"
#include <sys/mman.h>
#include <unistd.h>

namespace model {

/**
 * @brief RawModelData 析构函数
 *
 * 释放通过 mmap 映射的模型文件内存，并关闭文件描述符。
 * - 若 data 有效且映射成功（非 MAP_FAILED），调用 munmap 解除内存映射
 * - 若 fd 有效（非 -1），调用 close 关闭文件
 */
RawModelData::~RawModelData() {
  if (data != nullptr && data != MAP_FAILED) {
    munmap(data, file_size);
    data = nullptr;
  }
  if (fd != -1) {
    close(fd);
    fd = -1;
  }
}

/**
 * @brief 获取 FP32 模型权重在指定偏移处的指针
 * @param offset 权重数组中的元素偏移量（以 float 为单位）
 * @return 偏移后的权重数据指针
 */
const void* RawModelDataFp32::weight(size_t offset) const {
  return static_cast<float*>(weight_data) + offset;
}

/**
 * @brief 获取 INT8 量化模型权重在指定偏移处的指针
 * @param offset 权重数组中的元素偏移量（以 int8_t 为单位）
 * @return 偏移后的权重数据指针
 */
const void* RawModelDataInt8::weight(size_t offset) const {
  return static_cast<int8_t*>(weight_data) + offset;
}

}  // namespace model
