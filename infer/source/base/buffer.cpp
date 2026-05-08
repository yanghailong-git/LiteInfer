#include "base/buffer.h"
#include <glog/logging.h>

namespace base {

/**
 * @brief Buffer 构造函数
 *
 * 构造时的内存分配策略：
 * - 若 ptr 为 nullptr 且 allocator 有效：自动通过 allocator 分配 byte_size 大小的内存，
 *   并设置 device_type_ 为 allocator 对应的设备类型；此时 use_external_ 强制设为 false
 * - 若 ptr 非 nullptr：使用外部传入的内存指针，不会自动分配；use_external_ 保持传入值
 *
 * @param byte_size     请求的内存字节大小
 * @param allocator     设备内存分配器（CPU 或 CUDA）
 * @param ptr           外部内存指针；nullptr 表示由 Buffer 自行分配
 * @param use_external  ptr 是否为外部内存（不由 Buffer 负责释放）
 */
Buffer::Buffer(size_t byte_size, std::shared_ptr<DeviceAllocator> allocator, void* ptr,
               bool use_external)
    : byte_size_(byte_size),
      allocator_(allocator),
      ptr_(ptr),
      use_external_(use_external) {
  if (!ptr_ && allocator_) {
    device_type_ = allocator_->device_type();
    use_external_ = false;
    ptr_ = allocator_->allocate(byte_size);
  }
}

/**
 * @brief Buffer 析构函数
 *
 * 释放策略：
 * - 若 use_external_ 为 true：指针来自外部，Buffer 不负责释放
 * - 若 use_external_ 为 false：通过 allocator_->release(ptr_) 释放内存，并将 ptr_ 置空
 */
Buffer::~Buffer() {
  if (!use_external_) {
    if (ptr_ && allocator_) {
      allocator_->release(ptr_);
      ptr_ = nullptr;
    }
  }
}

void* Buffer::ptr() {
  return ptr_;
}

const void* Buffer::ptr() const {
  return ptr_;
}

size_t Buffer::byte_size() const {
  return byte_size_;
}

/**
 * @brief 手动触发内存分配
 *
 * 若 allocator 有效且 byte_size_ 非 0，则通过 allocator 分配内存。
 * 分配成功返回 true，失败返回 false。
 * 调用时会将 use_external_ 设为 false，表示该内存由 Buffer 管理。
 */
bool Buffer::allocate() {
  if (allocator_ && byte_size_ != 0) {
    use_external_ = false;
    ptr_ = allocator_->allocate(byte_size_);
    if (!ptr_) {
      return false;
    } else {
      return true;
    }
  } else {
    return false;
  }
}

std::shared_ptr<DeviceAllocator> Buffer::allocator() const {
  return allocator_;
}

/**
 * @brief 从另一个 Buffer 拷贝数据（引用版本）
 *
 * 自动根据源 Buffer 和目标 Buffer 的设备类型，选择正确的 MemcpyKind：
 * - CPU -> CPU：kMemcpyCPU2CPU
 * - CUDA -> CPU：kMemcpyCUDA2CPU
 * - CPU -> CUDA：kMemcpyCPU2CUDA
 * - CUDA -> CUDA：kMemcpyCUDA2CUDA
 *
 * 拷贝大小取两者 byte_size_ 的较小值。
 */
void Buffer::copy_from(const Buffer& buffer) const {
  CHECK(allocator_ != nullptr);
  CHECK(buffer.ptr_ != nullptr);

  size_t byte_size = byte_size_ < buffer.byte_size_ ? byte_size_ : buffer.byte_size_;
  const DeviceType& buffer_device = buffer.device_type();
  const DeviceType& current_device = this->device_type();
  CHECK(buffer_device != DeviceType::kDeviceUnknown &&
        current_device != DeviceType::kDeviceUnknown);

  if (buffer_device == DeviceType::kDeviceCPU &&
      current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size);
  } else if (buffer_device == DeviceType::kDeviceCUDA &&
             current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CPU);
  } else if (buffer_device == DeviceType::kDeviceCPU &&
             current_device == DeviceType::kDeviceCUDA) {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCPU2CUDA);
  } else {
    return allocator_->memcpy(buffer.ptr(), this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CUDA);
  }
}

/**
 * @brief 从另一个 Buffer 拷贝数据（指针版本）
 *
 * 逻辑与引用版本一致：自动判断设备类型，选择正确的 MemcpyKind，
 * 拷贝大小取源和目标 byte_size_ 的较小值。
 */
void Buffer::copy_from(const Buffer* buffer) const {
  CHECK(allocator_ != nullptr);
  CHECK(buffer != nullptr || buffer->ptr_ != nullptr);

  size_t dest_size = byte_size_;
  size_t src_size = buffer->byte_size_;
  size_t byte_size = src_size < dest_size ? src_size : dest_size;

  const DeviceType& buffer_device = buffer->device_type();
  const DeviceType& current_device = this->device_type();
  CHECK(buffer_device != DeviceType::kDeviceUnknown &&
        current_device != DeviceType::kDeviceUnknown);

  if (buffer_device == DeviceType::kDeviceCPU &&
      current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size);
  } else if (buffer_device == DeviceType::kDeviceCUDA &&
             current_device == DeviceType::kDeviceCPU) {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CPU);
  } else if (buffer_device == DeviceType::kDeviceCPU &&
             current_device == DeviceType::kDeviceCUDA) {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCPU2CUDA);
  } else {
    return allocator_->memcpy(buffer->ptr_, this->ptr_, byte_size,
                              MemcpyKind::kMemcpyCUDA2CUDA);
  }
}

DeviceType Buffer::device_type() const {
  return device_type_;
}

void Buffer::set_device_type(DeviceType device_type) {
  device_type_ = device_type;
}

/**
 * @brief 获取当前 Buffer 对象的 shared_ptr
 * 继承自 std::enable_shared_from_this，用于需要传递 shared_ptr 自身的场景
 */
std::shared_ptr<Buffer> Buffer::get_shared_from_this() {
  return shared_from_this();
}

/**
 * @brief 判断当前 Buffer 是否使用外部内存
 * 返回 true 表示内存由外部管理，Buffer 析构时不会释放
 */
bool Buffer::is_external() const {
  return this->use_external_;
}

}  // namespace base
