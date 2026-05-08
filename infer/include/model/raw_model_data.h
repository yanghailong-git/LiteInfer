/**
 * @brief 原始模型数据的抽象基类及派生实现
 *
 * 通过 mmap 将模型权重文件映射到内存后，RawModelData 封装了文件描述符、
 * 内存指针和按偏移量读取权重的接口。支持 FP32 和 INT8 两种格式。
 */
#ifndef RAW_MODEL_DATA_H
#define RAW_MODEL_DATA_H
#include <cstddef>
#include <cstdint>
namespace model {

/** @brief 模型权重 mmap 数据的抽象基类 */
struct RawModelData {
  ~RawModelData();
  int32_t fd = -1;           // 模型文件描述符
  size_t file_size = 0;      // 文件总大小
  void* data = nullptr;      // mmap 起始地址（包含配置头）
  void* weight_data = nullptr;  // 权重数据的起始地址（跳过配置头）

  /** @brief 按字节偏移量获取权重数据指针 */
  virtual const void* weight(size_t offset) const = 0;
};

/** @brief FP32 格式的原始模型数据 */
struct RawModelDataFp32 : RawModelData {
  const void* weight(size_t offset) const override;
};

/** @brief INT8 量化格式的原始模型数据 */
struct RawModelDataInt8 : RawModelData {
  const void* weight(size_t offset) const override;
};

}  // namespace model
#endif  // RAW_MODEL_DATA_H
