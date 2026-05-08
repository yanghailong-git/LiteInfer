/**
 * @brief 内存缓冲区（Buffer）类声明
 *
 * Buffer 是 LiteInfer 的底层内存管理单元，封装了一块设备内存（CPU 或 CUDA）：
 *   - 支持通过 DeviceAllocator 自动分配/释放内存
 *   - 支持引用外部内存（use_external=true 时不负责释放）
 *   - 支持内存拷贝（CPU↔CPU、CPU↔CUDA、CUDA↔CUDA）
 *   - 继承 std::enable_shared_from_this，可与 Tensor 共享生命周期
 */
#ifndef INFER_INCLUDE_BASE_BUFFER_H_
#define INFER_INCLUDE_BASE_BUFFER_H_
#include <memory>
#include "base/alloc.h"
namespace base {

class Buffer : public NoCopyable, std::enable_shared_from_this<Buffer> {
 private:
  size_t byte_size_ = 0;                       // 缓冲区总字节数
  void* ptr_ = nullptr;                        // 内存首地址
  bool use_external_ = false;                  // 是否使用外部内存（不由本对象释放）
  DeviceType device_type_ = DeviceType::kDeviceUnknown;  // 内存所在设备类型
  std::shared_ptr<DeviceAllocator> allocator_; // 内存分配器（用于 allocate/release）

 public:
  explicit Buffer() = default;

  /**
   * @brief 构造函数
   * @param byte_size      所需内存字节数
   * @param allocator      内存分配器（CPU 或 CUDA）
   * @param ptr            外部内存指针（use_external=true 时直接绑定，不分配新内存）
   * @param use_external   是否使用外部内存
   */
  explicit Buffer(size_t byte_size, std::shared_ptr<DeviceAllocator> allocator = nullptr,
                  void* ptr = nullptr, bool use_external = false);

  virtual ~Buffer();

  /** @brief 通过 allocator_ 分配 byte_size_ 字节的内存 */
  bool allocate();

  /** @brief 从另一个 Buffer 拷贝数据（自动处理跨设备拷贝） */
  void copy_from(const Buffer& buffer) const;

  /** @brief 从 Buffer 指针拷贝数据 */
  void copy_from(const Buffer* buffer) const;

  void* ptr();
  const void* ptr() const;

  size_t byte_size() const;

  /** @return 内存分配器智能指针 */
  std::shared_ptr<DeviceAllocator> allocator() const;

  DeviceType device_type() const;

  void set_device_type(DeviceType device_type);

  /** @brief 获取指向自身的 shared_ptr（用于与其他对象共享所有权） */
  std::shared_ptr<Buffer> get_shared_from_this();

  /** @return 是否为外部内存（不由 Buffer 释放） */
  bool is_external() const;
};
}  // namespace base

#endif