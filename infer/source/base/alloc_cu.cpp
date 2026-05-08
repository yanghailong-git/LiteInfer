#include <cuda_runtime_api.h>
#include "base/alloc.h"

namespace base {

CUDADeviceAllocator::CUDADeviceAllocator() : DeviceAllocator(DeviceType::kDeviceCUDA) {}

/**
 * @brief 从 CUDA 内存池中分配显存
 *
 * 为了减少 cudaMalloc/cudaFree 的系统调用开销，内部维护了两个内存池。
 * 分配时优先复用池中已分配但当前空闲的显存块，池中无可用块时再调用 cudaMalloc。
 *
 * 分池阈值：1MB（1024 * 1024 字节）
 * - > 1MB：走 big_buffers_map_ 大块池，采用 best-fit 策略
 * - <= 1MB：走 cuda_buffers_map_ 普通池，采用 first-fit 策略
 *
 * @param byte_size 请求分配的显存字节数
 * @return 分配成功的显存首地址；失败时返回 nullptr
 */
void* CUDADeviceAllocator::allocate(size_t byte_size) const {
  int id = -1;
  // 获取当前活跃的 CUDA 设备 ID，后续所有池操作都针对该设备
  cudaError_t state = cudaGetDevice(&id);
  CHECK(state == cudaSuccess);

  // ============ 路径 A：大块分配（> 1MB）============
  if (byte_size > 1024 * 1024) {
    auto& big_buffers = big_buffers_map_[id];
    int sel_id = -1;

    // best-fit 查找：遍历该设备的大块池，找满足以下条件且最小的块
    // 1) 大小 >= byte_size（能装下）
    // 2) !busy（当前空闲）
    // 3) 浪费不超过 1MB（byte_size - byte_size < 1MB，即差值）
    for (int i = 0; i < big_buffers.size(); i++) {
      if (big_buffers[i].byte_size >= byte_size && !big_buffers[i].busy &&
          big_buffers[i].byte_size - byte_size < 1 * 1024 * 1024) {
        // 在满足条件的块中选最小的一块，减少显存浪费
        if (sel_id == -1 || big_buffers[sel_id].byte_size > big_buffers[i].byte_size) {
          sel_id = i;
        }
      }
    }

    // 找到了合适的空闲块，直接复用
    if (sel_id != -1) {
      big_buffers[sel_id].busy = true;
      return big_buffers[sel_id].data;
    }

    // 池中没有可用块，调用 cudaMalloc 分配新显存
    void* ptr = nullptr;
    state = cudaMalloc(&ptr, byte_size);
    if (cudaSuccess != state) {
      char buf[256];
      snprintf(buf, 256,
               "Error: CUDA error when allocating %lu MB memory! maybe there's no enough memory "
               "left on  device.",
               byte_size >> 20);
      LOG(ERROR) << buf;
      return nullptr;
    }
    // 新分配的块加入大块池，标记为占用
    big_buffers.emplace_back(ptr, byte_size, true);
    return ptr;
  }

  // ============ 路径 B：普通块分配（<= 1MB）============
  auto& cuda_buffers = cuda_buffers_map_[id];

  // first-fit 查找：遍历该设备的普通池，找第一个满足大小且空闲的块
  for (int i = 0; i < cuda_buffers.size(); i++) {
    if (cuda_buffers[i].byte_size >= byte_size && !cuda_buffers[i].busy) {
      cuda_buffers[i].busy = true;
      // 将该块大小从累计空闲计数中扣除（该计数用于 release 时的批量清理判断）
      no_busy_cnt_[id] -= cuda_buffers[i].byte_size;
      return cuda_buffers[i].data;
    }
  }

  // 池中没有可用块，调用 cudaMalloc 分配新显存
  void* ptr = nullptr;
  state = cudaMalloc(&ptr, byte_size);
  if (cudaSuccess != state) {
    char buf[256];
    snprintf(buf, 256,
             "Error: CUDA error when allocating %lu MB memory! maybe there's no enough memory "
             "left on  device.",
             byte_size >> 20);
    LOG(ERROR) << buf;
    return nullptr;
  }
  // 新分配的块加入普通池，标记为占用
  cuda_buffers.emplace_back(ptr, byte_size, true);
  return ptr;
}

/**
 * @brief 将显存归还内存池（延迟释放策略）
 *
 * 释放时不会立即调用 cudaFree，而是将对应显存块标记为空闲（busy = false），
 * 供后续 allocate 复用，从而减少 cudaMalloc/cudaFree 的系统调用开销。
 *
 * 批量清理机制：
 * 当某设备的累计空闲显存超过 1GB 时，会触发一次该设备普通池（cuda_buffers_map_）的
 * 批量清理——将所有空闲块真正 cudaFree 掉，并清空对应的池列表。
 * 注意：大块池（big_buffers_map_）不参与此批量清理，仅通过 busy 标记管理。
 *
 * 兜底：若传入的指针不在任何池中，则直接 cudaFree。
 *
 * @param ptr 待释放的显存指针；为 nullptr 时安全空操作
 */
void CUDADeviceAllocator::release(void* ptr) const {
  if (!ptr) {
    return;
  }
  if (cuda_buffers_map_.empty()) {
    return;
  }

  cudaError_t state = cudaSuccess;

  // ============ 步骤 1：检查是否需要批量清理 ============
  // 遍历所有设备，若某设备的累计空闲大小超过 1GB，则清理该设备的普通池
  for (auto& it : cuda_buffers_map_) {
    if (no_busy_cnt_[it.first] > 1024 * 1024 * 1024) {
      auto& cuda_buffers = it.second;
      std::vector<CudaMemoryBuffer> temp;
      for (int i = 0; i < cuda_buffers.size(); i++) {
        if (!cuda_buffers[i].busy) {
          // 真正释放该空闲块到操作系统
          state = cudaSetDevice(it.first);
          state = cudaFree(cuda_buffers[i].data);
          CHECK(state == cudaSuccess)
              << "Error: CUDA error when release memory on device " << it.first;
        } else {
          // 保留仍被占用的块
          temp.push_back(cuda_buffers[i]);
        }
      }
      cuda_buffers.clear();
      it.second = temp;
      // 清理后重置该设备的累计空闲计数
      no_busy_cnt_[it.first] = 0;
    }
  }

  // ============ 步骤 2：将当前指针归还内存池 ============
  // 先在普通池中查找
  for (auto& it : cuda_buffers_map_) {
    auto& cuda_buffers = it.second;
    for (int i = 0; i < cuda_buffers.size(); i++) {
      if (cuda_buffers[i].data == ptr) {
        // 将该块标记为空闲，并累加到设备的空闲计数中
        no_busy_cnt_[it.first] += cuda_buffers[i].byte_size;
        cuda_buffers[i].busy = false;
        return;
      }
    }
    // 再在对应设备的大块池中查找
    auto& big_buffers = big_buffers_map_[it.first];
    for (int i = 0; i < big_buffers.size(); i++) {
      if (big_buffers[i].data == ptr) {
        big_buffers[i].busy = false;
        return;
      }
    }
  }

  // ============ 步骤 3：兜底——指针不在任何池中，直接 cudaFree ============
  state = cudaFree(ptr);
  CHECK(state == cudaSuccess) << "Error: CUDA error when release memory on device";
}

// CUDA 设备分配器工厂单例实例的静态定义
std::shared_ptr<CUDADeviceAllocator> CUDADeviceAllocatorFactory::instance = nullptr;

}  // namespace base
