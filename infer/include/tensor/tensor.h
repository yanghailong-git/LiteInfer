/**
 * @brief Tensor 类声明头文件
 *
 * Tensor 是 LiteInfer 的核心数据结构，封装了多维张量的形状（dims）、数据类型（data_type）、
 * 元素总数（size）和底层内存缓冲区（Buffer）。支持 1D~4D 及任意维度的构造，提供内存分配、
 * 设备迁移（CPU ↔ CUDA）、形状变换（reshape）、深拷贝（clone）、按索引访问等功能。
 */
#ifndef INFER_INCLUDE_TENSOR_TENSOR_H_
#define INFER_INCLUDE_TENSOR_TENSOR_H_
#include <driver_types.h>
#include <glog/logging.h>
#include <armadillo>
#include <memory>
#include <vector>
#include "base/base.h"
#include "base/buffer.h"
namespace tensor {

/** @brief 多维张量类：封装形状、数据类型和底层 Buffer */
class Tensor {
 public:
  explicit Tensor() = default;

  /** @brief 1D 张量构造函数 */
  explicit Tensor(base::DataType data_type, int32_t dim0, bool need_alloc = false,
                  std::shared_ptr<base::DeviceAllocator> alloc = nullptr, void* ptr = nullptr);

  /** @brief 2D 张量构造函数 */
  explicit Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, bool need_alloc = false,
                  std::shared_ptr<base::DeviceAllocator> alloc = nullptr, void* ptr = nullptr);

  /** @brief 3D 张量构造函数 */
  explicit Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2,
                  bool need_alloc = false, std::shared_ptr<base::DeviceAllocator> alloc = nullptr,
                  void* ptr = nullptr);

  /** @brief 4D 张量构造函数 */
  explicit Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2, int32_t dim3,
                  bool need_alloc = false, std::shared_ptr<base::DeviceAllocator> alloc = nullptr,
                  void* ptr = nullptr);

  /** @brief 任意维度张量构造函数 */
  explicit Tensor(base::DataType data_type, std::vector<int32_t> dims, bool need_alloc = false,
                  std::shared_ptr<base::DeviceAllocator> alloc = nullptr, void* ptr = nullptr);

  /** @brief 将张量从 CUDA 迁移回 CPU（同步拷贝） */
  void to_cpu();

  /** @brief 将张量从 CPU 迁移到 CUDA（异步拷贝，使用指定 stream） */
  void to_cuda(cudaStream_t stream = nullptr);

  /** @brief 判断张量是否为空（元素数为 0、buffer 为空或指针为 null） */
  bool is_empty() const;

  /** @brief 内部辅助：初始化底层 Buffer（包装外部指针或通过分配器申请内存） */
  void init_buffer(std::shared_ptr<base::DeviceAllocator> alloc, base::DataType data_type,
                   bool need_alloc, void* ptr);

  /** @brief 获取底层数据指针（类型转换版） */
  template <typename T>
  T* ptr();

  /** @brief 获取只读的底层数据指针（类型转换版） */
  template <typename T>
  const T* ptr() const;

  /** @brief 改变张量形状，必要时重新分配内存并拷贝旧数据 */
  void reshape(const std::vector<int32_t>& dims);

  /** @brief 获取底层 Buffer 的智能指针 */
  std::shared_ptr<base::Buffer> get_buffer() const;

  /** @return 元素总数（各维度乘积） */
  size_t size() const;

  /** @return 总字节数（元素个数 × 数据类型大小） */
  size_t byte_size() const;

  /** @return 维度数（秩） */
  int32_t dims_size() const;

  /** @return 数据类型 */
  base::DataType data_type() const;

  /** @brief 获取指定维度的大小 */
  int32_t get_dim(int32_t idx) const;

  /** @return 维度列表常量引用 */
  const std::vector<int32_t>& dims() const;

  /** @brief 计算各维度的步长（stride） */
  std::vector<size_t> strides() const;

  /** @brief 将外部 Buffer 绑定到当前张量（共享内存，不拷贝数据） */
  bool assign(std::shared_ptr<base::Buffer> buffer);

  /** @brief 重置张量元信息（数据类型、维度），并释放当前 buffer */
  void reset(base::DataType data_type, const std::vector<int32_t>& dims);

  /** @brief 设置张量的设备类型（修改底层 Buffer 的设备标记） */
  void set_device_type(base::DeviceType device_type) const;

  /** @brief 获取张量当前所在的设备类型 */
  base::DeviceType device_type() const;

  /**
   * @brief 为张量分配内存
   * @param allocator     内存分配器
   * @param need_realloc  是否强制重新分配（即使已有足够大的 buffer）
   * @return 分配成功返回 true
   */
  bool allocate(std::shared_ptr<base::DeviceAllocator> allocator, bool need_realloc = false);

  /** @brief 获取指定偏移位置的数据指针 */
  template <typename T>
  T* ptr(int64_t index);

  /** @brief 获取指定偏移位置的只读数据指针 */
  template <typename T>
  const T* ptr(int64_t index) const;

  /** @brief 按元素偏移访问张量中的值（带边界检查） */
  template <typename T>
  T& index(int64_t offset);

  /** @brief 按元素偏移只读访问张量中的值（带边界检查） */
  template <typename T>
  const T& index(int64_t offset) const;

  /** @brief 深拷贝张量（拷贝元信息和数据到新内存） */
  tensor::Tensor clone() const;

 private:
  size_t size_ = 0;                              // 元素总数
  std::vector<int32_t> dims_;                    // 维度列表
  std::shared_ptr<base::Buffer> buffer_;         // 底层内存缓冲区
  base::DataType data_type_ = base::DataType::kDataTypeUnknown;  // 数据类型
};

/** @brief 按元素偏移访问张量值（可写，带边界检查） */
template <typename T>
T& Tensor::index(int64_t offset) {
  CHECK_GE(offset, 0);
  CHECK_LT(offset, this->size());
  T& val = *(reinterpret_cast<T*>(buffer_->ptr()) + offset);
  return val;
}

/** @brief 按元素偏移只读访问张量值（带边界检查） */
template <typename T>
const T& Tensor::index(int64_t offset) const {
  CHECK_GE(offset, 0);
  CHECK_LT(offset, this->size());
  const T& val = *(reinterpret_cast<T*>(buffer_->ptr()) + offset);
  return val;
}

/** @brief 获取类型转换后的只读数据指针 */
template <typename T>
const T* Tensor::ptr() const {
  if (!buffer_) {
    return nullptr;
  }
  return const_cast<const T*>(reinterpret_cast<T*>(buffer_->ptr()));
}

/** @brief 获取类型转换后的可写数据指针 */
template <typename T>
T* Tensor::ptr() {
  if (!buffer_) {
    return nullptr;
  }
  return reinterpret_cast<T*>(buffer_->ptr());
}

/** @brief 获取指定偏移位置的类型转换后可写指针 */
template <typename T>
T* Tensor::ptr(int64_t index) {
  CHECK(buffer_ != nullptr && buffer_->ptr() != nullptr)
      << "The data area buffer of this tensor is empty or it points to a null pointer.";
  return const_cast<T*>(reinterpret_cast<const T*>(buffer_->ptr())) + index;
}

/** @brief 获取指定偏移位置的类型转换后只读指针 */
template <typename T>
const T* Tensor::ptr(int64_t index) const {
  CHECK(buffer_ != nullptr && buffer_->ptr() != nullptr)
      << "The data area buffer of this tensor is empty or it points to a null pointer.";
  return reinterpret_cast<const T*>(buffer_->ptr()) + index;
}
}  // namespace tensor
#endif  // INFER_INCLUDE_TENSOR_TENSOR_H_
