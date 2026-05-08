#ifndef INFER_INCLUDE_BASE_ALLOC_H_
#define INFER_INCLUDE_BASE_ALLOC_H_
#include <map>
#include <memory>
#include "base.h"

namespace base {

/**
 * @brief 内存拷贝方向枚举
 * 用于指定 memcpy 操作中源地址和目标地址所在的设备类型
 */
enum class MemcpyKind {
  kMemcpyCPU2CPU = 0,    // CPU -> CPU（主机内存间拷贝）
  kMemcpyCPU2CUDA = 1,   // CPU -> CUDA（主机内存拷贝到显存）
  kMemcpyCUDA2CPU = 2,   // CUDA -> CPU（显存拷贝到主机内存）
  kMemcpyCUDA2CUDA = 3,  // CUDA -> CUDA（显存间拷贝）
};

/**
 * @brief 设备内存分配器抽象基类
 * 定义了统一内存分配/释放/拷贝/清零的接口，支持 CPU 和 CUDA 设备
 */
class DeviceAllocator {
 public:
  explicit DeviceAllocator(DeviceType device_type) : device_type_(device_type) {}

  // 获取当前分配器对应的设备类型
  virtual DeviceType device_type() const { return device_type_; }

  // 释放指定指针指向的内存
  virtual void release(void* ptr) const = 0;

  // 分配指定字节大小的内存，返回内存首地址
  virtual void* allocate(size_t byte_size) const = 0;

  // 内存拷贝操作：从 src_ptr 拷贝 byte_size 字节到 dest_ptr
  // memcpy_kind：拷贝方向；stream：CUDA 流（异步拷贝时使用）；need_sync：是否需要同步
  virtual void memcpy(const void* src_ptr, void* dest_ptr, size_t byte_size,
                      MemcpyKind memcpy_kind = MemcpyKind::kMemcpyCPU2CPU, void* stream = nullptr,
                      bool need_sync = false) const;

  // 将指定内存区域清零
  // stream：CUDA 流；need_sync：是否需要同步等待完成
  virtual void memset_zero(void* ptr, size_t byte_size, void* stream, bool need_sync = false);

 private:
  DeviceType device_type_ = DeviceType::kDeviceUnknown;  // 当前分配器绑定的设备类型
};

/**
 * @brief CPU 内存分配器实现
 * 基于标准库 malloc/free 实现主机内存的分配与释放
 */
class CPUDeviceAllocator : public DeviceAllocator {
 public:
  explicit CPUDeviceAllocator();

  // 分配 CPU 内存
  void* allocate(size_t byte_size) const override;

  // 释放 CPU 内存
  void release(void* ptr) const override;
};

/**
 * @brief CUDA 内存缓冲区描述结构
 * 用于 CUDA 内存池中管理每一块已分配的显存
 */
struct CudaMemoryBuffer {
  void* data;        // 显存首地址
  size_t byte_size;  // 显存块大小（字节）
  bool busy;         // 是否正在被使用（true=占用中，false=空闲）

  CudaMemoryBuffer() = default;

  CudaMemoryBuffer(void* data, size_t byte_size, bool busy)
      : data(data), byte_size(byte_size), busy(busy) {}
};

/**
 * @brief CUDA 显存分配器实现（带内存池）
 * 为了减少频繁的 cudaMalloc/cudaFree 开销，内部维护了两个内存池：
 * - cuda_buffers_map_：普通大小的显存块池
 * - big_buffers_map_：大块显存池
 * 分配时优先复用池中空闲块，释放时标记为空闲而非立即归还给 OS
 */
class CUDADeviceAllocator : public DeviceAllocator {
 public:
  explicit CUDADeviceAllocator();

  // 从内存池中分配显存（优先复用空闲块，不足时再 cudaMalloc）
  void* allocate(size_t byte_size) const override;

  // 将显存归还内存池（标记为空闲，供后续复用）
  void release(void* ptr) const override;

 private:
  // 记录每个 bucket（按大小分桶）中空闲块的数量，用于快速判断是否有可用内存
  mutable std::map<int, size_t> no_busy_cnt_;
  // 大块显存池：key 为 bucket 索引，value 为该 bucket 下的显存块列表
  mutable std::map<int, std::vector<CudaMemoryBuffer>> big_buffers_map_;
  // 普通显存池：key 为 bucket 索引，value 为该 bucket 下的显存块列表
  mutable std::map<int, std::vector<CudaMemoryBuffer>> cuda_buffers_map_;
};

/**
 * @brief CPU 设备分配器工厂（单例模式）
 * 全局只维护一个 CPUDeviceAllocator 实例，供多处共享使用
 */
class CPUDeviceAllocatorFactory {
 public:
  static std::shared_ptr<CPUDeviceAllocator> get_instance() {
    if (instance == nullptr) {
      instance = std::make_shared<CPUDeviceAllocator>();
    }
    return instance;
  }

 private:
  static std::shared_ptr<CPUDeviceAllocator> instance;  // 单例实例
};

/**
 * @brief CUDA 设备分配器工厂（单例模式）
 * 全局只维护一个 CUDADeviceAllocator 实例，供多处共享使用
 */
class CUDADeviceAllocatorFactory {
 public:
  static std::shared_ptr<CUDADeviceAllocator> get_instance() {
    if (instance == nullptr) {
      instance = std::make_shared<CUDADeviceAllocator>();
    }
    return instance;
  }

 private:
  static std::shared_ptr<CUDADeviceAllocator> instance;  // 单例实例
};

}  // namespace base

#endif  // INFER_INCLUDE_BASE_ALLOC_H_
