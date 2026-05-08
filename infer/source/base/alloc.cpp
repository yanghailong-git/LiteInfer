#include "base/alloc.h"
#include <cuda_runtime_api.h>

namespace base {

/**
 * @brief 通用内存拷贝接口的实现
 *
 * 根据 MemcpyKind 指定的方向，在 CPU 和 CUDA 设备之间执行内存拷贝。
 * 支持同步和异步两种模式：
 * - 若 stream 为 nullptr，使用同步拷贝（cudaMemcpy / std::memcpy）
 * - 若 stream 非空，使用异步拷贝（cudaMemcpyAsync），拷贝操作加入指定 CUDA 流
 *
 * @param src_ptr       源内存地址
 * @param dest_ptr      目标内存地址
 * @param byte_size     拷贝的字节数；为 0 时直接返回（空操作）
 * @param memcpy_kind   拷贝方向（CPU2CPU / CPU2CUDA / CUDA2CPU / CUDA2CUDA）
 * @param stream        CUDA 流指针；nullptr 表示同步拷贝
 * @param need_sync     拷贝完成后是否需要调用 cudaDeviceSynchronize() 同步等待
 */
void DeviceAllocator::memcpy(const void* src_ptr, void* dest_ptr, size_t byte_size,
                             MemcpyKind memcpy_kind, void* stream, bool need_sync) const {
  CHECK_NE(src_ptr, nullptr);
  CHECK_NE(dest_ptr, nullptr);
  if (!byte_size) {
    return;
  }

  // 将通用 void* 转换为 CUDA 流类型；若 stream 为 nullptr 则保持同步模式
  cudaStream_t stream_ = nullptr;
  if (stream) {
    stream_ = static_cast<CUstream_st*>(stream);
  }

  if (memcpy_kind == MemcpyKind::kMemcpyCPU2CPU) {
    // 主机内存间拷贝：使用标准库 memcpy
    std::memcpy(dest_ptr, src_ptr, byte_size);
  } else if (memcpy_kind == MemcpyKind::kMemcpyCPU2CUDA) {
    // 主机内存 -> 显存
    if (!stream_) {
      cudaMemcpy(dest_ptr, src_ptr, byte_size, cudaMemcpyHostToDevice);
    } else {
      cudaMemcpyAsync(dest_ptr, src_ptr, byte_size, cudaMemcpyHostToDevice, stream_);
    }
  } else if (memcpy_kind == MemcpyKind::kMemcpyCUDA2CPU) {
    // 显存 -> 主机内存
    if (!stream_) {
      cudaMemcpy(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToHost);
    } else {
      cudaMemcpyAsync(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToHost, stream_);
    }
  } else if (memcpy_kind == MemcpyKind::kMemcpyCUDA2CUDA) {
    // 显存间拷贝（同一设备或 P2P 设备间）
    if (!stream_) {
      cudaMemcpy(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToDevice);
    } else {
      cudaMemcpyAsync(dest_ptr, src_ptr, byte_size, cudaMemcpyDeviceToDevice, stream_);
    }
  } else {
    LOG(FATAL) << "Unknown memcpy kind: " << int(memcpy_kind);
  }

  // 若调用方要求同步，则阻塞直到所有 CUDA 操作完成
  if (need_sync) {
    cudaDeviceSynchronize();
  }
}

/**
 * @brief 通用内存清零接口的实现
 *
 * 根据当前分配器的设备类型，选择对应的清零方式：
 * - CPU 设备：使用 std::memset 将内存置 0
 * - CUDA 设备：使用 cudaMemset / cudaMemsetAsync 将显存置 0
 *
 * 同样支持同步和异步两种模式（通过 stream 参数控制），
 * 并在 need_sync 为 true 时调用 cudaDeviceSynchronize()。
 *
 * @param ptr        待清零的内存/显存首地址
 * @param byte_size  清零的字节数
 * @param stream     CUDA 流指针；nullptr 表示同步清零
 * @param need_sync  清零完成后是否需要同步等待
 */
void DeviceAllocator::memset_zero(void* ptr, size_t byte_size, void* stream,
                                  bool need_sync) {
  CHECK(device_type_ != base::DeviceType::kDeviceUnknown);

  if (device_type_ == base::DeviceType::kDeviceCPU) {
    // CPU 内存清零：使用标准库 memset
    std::memset(ptr, 0, byte_size);
  } else {
    // CUDA 显存清零
    if (stream) {
      cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
      cudaMemsetAsync(ptr, 0, byte_size, stream_);
    } else {
      cudaMemset(ptr, 0, byte_size);
    }
    if (need_sync) {
      cudaDeviceSynchronize();
    }
  }
}

}  // namespace base
