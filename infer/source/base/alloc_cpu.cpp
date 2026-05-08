#include <glog/logging.h>
#include <cstdlib>
#include "base/alloc.h"

/**
 * @brief 检测系统是否支持 posix_memalign 接口
 * _POSIX_ADVISORY_INFO 宏在 POSIX.1-2001 及以后的标准中定义，
 * 若满足条件则启用对齐内存分配，以获得更好的 SIMD/缓存对齐性能
 */
#if (defined(_POSIX_ADVISORY_INFO) && (_POSIX_ADVISORY_INFO >= 200112L))
#define INFER_HAVE_POSIX_MEMALIGN
#endif

namespace base {

CPUDeviceAllocator::CPUDeviceAllocator() : DeviceAllocator(DeviceType::kDeviceCPU) {}

/**
 * @brief 分配 CPU 主机内存
 *
 * 分配策略：
 * - 若系统支持 posix_memalign：按请求大小自动选择对齐粒度（>=1024 字节用 32 字节对齐，
 *   否则用 16 字节对齐），满足 SIMD（如 AVX2/NEON）指令的对齐要求
 * - 若不支持 posix_memalign：回退到标准 malloc
 *
 * @param byte_size 要分配的字节数
 * @return 分配成功的内存首地址；分配失败或 byte_size 为 0 时返回 nullptr
 */
void* CPUDeviceAllocator::allocate(size_t byte_size) const {
  if (!byte_size) {
    return nullptr;
  }

#ifdef INFER_HAVE_POSIX_MEMALIGN
  void* data = nullptr;
  // 对齐粒度：大块内存（>= 1024 字节）使用 32 字节对齐（适配 AVX2 等 SIMD），
  // 小块使用 16 字节对齐（适配 SSE/NEON）
  const size_t alignment = (byte_size >= size_t(1024)) ? size_t(32) : size_t(16);
  // posix_memalign 要求对齐值必须 >= sizeof(void*)
  int status = posix_memalign((void**)&data,
                              ((alignment >= sizeof(void*)) ? alignment : sizeof(void*)),
                              byte_size);
  if (status != 0) {
    return nullptr;
  }
  return data;
#else
  // 系统不支持 posix_memalign，回退到标准 malloc（无对齐保证）
  void* data = malloc(byte_size);
  return data;
#endif
}

/**
 * @brief 释放 CPU 主机内存
 * @param ptr 待释放的内存指针；为 nullptr 时安全空操作
 */
void CPUDeviceAllocator::release(void* ptr) const {
  if (ptr) {
    free(ptr);
  }
}

// CPU 设备分配器工厂单例实例的静态定义
std::shared_ptr<CPUDeviceAllocator> CPUDeviceAllocatorFactory::instance = nullptr;

}  // namespace base
