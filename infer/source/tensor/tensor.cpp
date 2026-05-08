/**
 * @brief Tensor 类实现
 *
 * Tensor 是 LiteInfer 的核心数据结构，封装了多维张量的形状（dims）、数据类型（data_type）、
 * 元素总数（size）和底层内存缓冲区（Buffer）。支持 1D~4D 及任意维度的构造，提供内存分配、
 * 设备迁移（CPU ↔ CUDA）、形状变换（reshape）、深拷贝（clone）等功能。
 */
#include "tensor/tensor.h"
#include <cuda_device_runtime_api.h>
#include <cuda_runtime.h>
#include <glog/logging.h>
#include <numeric>

namespace tensor {

/**
 * @brief 辅助函数：计算一组维度的乘积（即总元素个数）
 * @tparam T   迭代器类型
 * @tparam Tp  初始值类型
 * @param begin 维度起始迭代器
 * @param end   维度结束迭代器
 * @param init  累乘初始值
 * @return 维度乘积；若 begin >= end 则返回 0
 */
template <typename T, typename Tp>
static size_t reduce_dimension(T begin, T end, Tp init) {
  if (begin >= end) {
    return 0;
  }
  size_t size = std::accumulate(begin, end, init, std::multiplies<>());
  return size;
}

/**
 * @brief 辅助函数：获取数据类型的字节大小
 * @param data_type 数据类型枚举
 * @return 该类型占用的字节数（FP32/Int32=4, Int8=1）
 */
static size_t data_type_size(base::DataType data_type) {
  switch (data_type) {
    case base::DataType::kDataTypeFp32: {
      return 4;
    }
    case base::DataType::kDataTypeInt8: {
      return 1;
    }
    case base::DataType::kDataTypeInt32: {
      return 4;
    }
    default: {
      LOG(FATAL) << "Unknown data type size for " << int(data_type);
      return 0;
    }
  }
}

/**
 * @brief 1D 张量构造函数
 * @param data_type  数据类型
 * @param dim0       第一维大小
 * @param need_alloc 是否需要立即分配内存
 * @param alloc      内存分配器
 * @param ptr        外部内存指针（need_alloc=false 时使用）
 */
Tensor::Tensor(base::DataType data_type, int32_t dim0, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : data_type_(data_type) {
  dims_.push_back(dim0);
  size_ = dim0;
  if (need_alloc && alloc) {
    allocate(alloc);  // 通过分配器申请新内存
  } else {
    if (ptr != nullptr) {
      // need_alloc 与外部 ptr 互斥：若 need_alloc 为 true 则不应传入外部指针
      CHECK(need_alloc == false)
          << "The need_alloc is is true when ptr parameter is not a null pointer.";
      init_buffer(alloc, data_type_, need_alloc, ptr);  // 包装外部指针为 Buffer
    }
  }
}

/**
 * @brief 2D 张量构造函数
 * @param data_type  数据类型
 * @param dim0       第一维大小
 * @param dim1       第二维大小
 * @param need_alloc 是否需要立即分配内存
 * @param alloc      内存分配器
 * @param ptr        外部内存指针
 */
Tensor::Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : data_type_(data_type) {
  dims_.push_back(dim0);
  dims_.push_back(dim1);
  size_ = dim0 * dim1;
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

/**
 * @brief 3D 张量构造函数
 * @param data_type  数据类型
 * @param dim0       第一维大小
 * @param dim1       第二维大小
 * @param dim2       第三维大小
 * @param need_alloc 是否需要立即分配内存
 * @param alloc      内存分配器
 * @param ptr        外部内存指针
 */
Tensor::Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : data_type_(data_type) {
  dims_.push_back(dim0);
  dims_.push_back(dim1);
  dims_.push_back(dim2);
  size_ = dim0 * dim1 * dim2;
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

/**
 * @brief 4D 张量构造函数
 * @param data_type  数据类型
 * @param dim0~dim3  各维度大小
 * @param need_alloc 是否需要立即分配内存
 * @param alloc      内存分配器
 * @param ptr        外部内存指针
 */
Tensor::Tensor(base::DataType data_type, int32_t dim0, int32_t dim1, int32_t dim2, int32_t dim3,
               bool need_alloc, std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : data_type_(data_type) {
  dims_.push_back(dim0);
  dims_.push_back(dim1);
  dims_.push_back(dim2);
  dims_.push_back(dim3);
  size_ = dim0 * dim1 * dim2 * dim3;
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

/**
 * @brief 任意维度张量构造函数
 * @param data_type  数据类型
 * @param dims       维度列表
 * @param need_alloc 是否需要立即分配内存
 * @param alloc      内存分配器
 * @param ptr        外部内存指针
 */
Tensor::Tensor(base::DataType data_type, std::vector<int32_t> dims, bool need_alloc,
               std::shared_ptr<base::DeviceAllocator> alloc, void* ptr)
    : dims_(std::move(dims)), data_type_(data_type) {
  size_ = reduce_dimension(dims_.begin(), dims_.end(), 1);
  if (need_alloc && alloc) {
    allocate(alloc);
  } else {
    init_buffer(alloc, data_type_, need_alloc, ptr);
  }
}

/**
 * @brief 将张量从 CPU 迁移到 CUDA 设备
 * @param stream CUDA 流指针（用于异步拷贝）
 *
 * 若张量已在 CUDA 上则不做操作；若设备类型未知则报错。
 * 迁移后会创建新的 GPU Buffer，原 CPU Buffer 不受影响（由引用计数自动释放）。
 */
void Tensor::to_cuda(cudaStream_t stream) {
  CHECK_NE(buffer_, nullptr);
  const base::DeviceType device_type = this->device_type();
  if (device_type == base::DeviceType::kDeviceUnknown) {
    LOG(ERROR) << "The device type of the tensor is unknown.";
  } else if (device_type == base::DeviceType::kDeviceCPU) {
    size_t byte_size = this->byte_size();
    // 申请 GPU 内存并通过异步拷贝将数据从主机搬到设备
    auto cu_alloc = base::CUDADeviceAllocatorFactory::get_instance();
    auto cu_buffer = std::make_shared<base::Buffer>(byte_size, cu_alloc);
    cu_alloc->memcpy(buffer_->ptr(), cu_buffer->ptr(), byte_size, base::MemcpyKind::kMemcpyCPU2CUDA,
                     stream);
    this->buffer_ = cu_buffer;  // 替换为新的 GPU Buffer
  } else {
    LOG(INFO) << "The device type of the tensor is already cuda.";
  }
}

/**
 * @brief 将张量从 CUDA 迁移回 CPU
 *
 * 若张量已在 CPU 上则不做操作；若设备类型未知则报错。
 * 使用同步拷贝（stream = nullptr）。
 */
void Tensor::to_cpu() {
  CHECK_NE(buffer_, nullptr);
  const base::DeviceType device_type = this->device_type();

  if (device_type == base::DeviceType::kDeviceUnknown) {
    LOG(ERROR) << "The device type of the tensor is unknown.";
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    size_t byte_size = this->byte_size();
    // 申请 CPU 内存并同步拷贝数据从设备到主机
    auto cpu_alloc = base::CPUDeviceAllocatorFactory::get_instance();
    auto cpu_buffer = std::make_shared<base::Buffer>(byte_size, cpu_alloc);
    cpu_alloc->memcpy(buffer_->ptr(), cpu_buffer->ptr(), byte_size,
                      base::MemcpyKind::kMemcpyCUDA2CPU);
    this->buffer_ = cpu_buffer;  // 替换为新的 CPU Buffer
  } else {
    LOG(INFO) << "The device type of the tensor is already cpu.";
  }
}

/** @return 张量的元素总数（各维度乘积） */
size_t Tensor::size() const { return this->size_; }

/**
 * @brief 获取指定维度的长度
 * @param idx 维度索引（0-based）
 * @return 该维度的大小
 */
int32_t Tensor::get_dim(int32_t idx) const {
  CHECK_GE(idx, 0);
  CHECK_LT(idx, this->dims_.size());
  return this->dims_.at(idx);
}

/**
 * @brief 获取张量当前所在的设备类型
 * @return 设备类型枚举；若 buffer 为空则返回 kDeviceUnknown
 */
base::DeviceType Tensor::device_type() const {
  if (!buffer_) {
    return base::DeviceType::kDeviceUnknown;
  }
  return buffer_->device_type();
}

/**
 * @brief 将外部 Buffer 绑定到当前张量（共享内存，不拷贝数据）
 * @param buffer 外部 Buffer 智能指针
 * @return 绑定成功返回 true
 *
 * 要求：buffer 不能为空，且其字节大小必须 >= 张量的 byte_size()。
 * 设备类型不一致时会打印警告，但不会阻止绑定。
 */
bool Tensor::assign(std::shared_ptr<base::Buffer> buffer) {
  if (!buffer) {
    LOG(ERROR) << "The buffer parameter in the assign function is null pointer!";
    return false;
  }
  if (buffer_) {
    if (buffer_->device_type() != buffer->device_type()) {
      LOG(ERROR) << "The device type of the new buffer is different from the original one.";
    }
  }

  size_t byte_size = this->byte_size();
  if (byte_size > buffer->byte_size()) {
    LOG(ERROR) << "The size of buffer is too small for the tensor!";
    return false;
  }
  buffer_ = buffer;  // 共享外部 Buffer，引用计数 +1
  return true;
}

/**
 * @brief 为张量分配内存
 * @param allocator     内存分配器（CPU 或 CUDA）
 * @param need_realloc  若已有足够大的 buffer，是否仍强制重新分配
 * @return 分配成功返回 true
 *
 * 优化：若已有 buffer 且容量 >= 所需 byte_size，且 need_realloc 为 false，
 *      则直接复用现有 buffer，避免重复申请。
 */
bool Tensor::allocate(std::shared_ptr<base::DeviceAllocator> allocator, bool need_realloc) {
  if (!allocator) {
    LOG(ERROR) << "The allocator parameter in the allocate function is null "
                  "pointer!";
    return false;
  }

  size_t byte_size = this->byte_size();
  if (!byte_size) {
    LOG(ERROR) << "The byte_size parameter in the allocate function is equal to zero!";
    return false;
  }

  // 若已有足够大的 buffer 且不需要强制重分配，则直接复用
  if (buffer_ && byte_size <= buffer_->byte_size()) {
    if (!need_realloc) {
      return true;
    }
  }

  buffer_ = std::make_shared<base::Buffer>(byte_size, allocator, nullptr);
  if (!buffer_->ptr()) {
    LOG(ERROR) << "The memory allocated is a null pointer!";
    return false;
  }
  return true;
}

/** @return 张量的维度列表常量引用 */
const std::vector<int32_t>& Tensor::dims() const { return this->dims_; }

/**
 * @brief 设置张量的设备类型（修改底层 Buffer 的设备标记）
 * @param device_type 目标设备类型
 */
void Tensor::set_device_type(base::DeviceType device_type) const {
  if (buffer_) {
    buffer_->set_device_type(device_type);
  }
}

/**
 * @brief 重置张量的元信息（数据类型、维度、大小），并释放当前 buffer
 * @param data_type 新的数据类型
 * @param dims      新的维度列表
 */
void Tensor::reset(base::DataType data_type, const std::vector<int32_t>& dims) {
  this->data_type_ = data_type;
  this->dims_ = dims;
  this->size_ = reduce_dimension(dims.begin(), dims.end(), 1);
  this->buffer_ = nullptr;  // 释放原有内存（引用计数减 1）
}

/** @return 张量的维度数（秩） */
int32_t Tensor::dims_size() const { return static_cast<int32_t>(dims_.size()); }

/** @return 张量的数据类型 */
base::DataType Tensor::data_type() const { return data_type_; }

/**
 * @brief 改变张量形状（reshape），必要时重新分配内存
 * @param dims 新的维度列表
 *
 * 规则：
 *   - 若当前无 buffer，仅更新元信息
 *   - 若新形状总元素数 <= 原总元素数，复用现有 buffer（不释放多余内存）
 *   - 若新形状总元素数 > 原总元素数，申请新的更大 buffer 并拷贝旧数据
 */
void Tensor::reshape(const std::vector<int32_t>& dims) {
  size_t size = reduce_dimension(dims.begin(), dims.end(), 1);
  if (!buffer_) {
    // 尚无内存，仅更新形状元信息
    this->dims_ = dims;
    this->size_ = size;
    return;
  }

  if (size > size_) {
    // 需要更大的内存：申请新 buffer 并拷贝旧数据
    auto new_buffer = std::make_shared<base::Buffer>(size * base::DataTypeSize(this->data_type_),
                                                     buffer_->allocator());
    CHECK(new_buffer->allocate());
    new_buffer->copy_from(buffer_.get());
    this->buffer_ = new_buffer;
  }
  this->dims_ = dims;
  this->size_ = size;
}

/** @return 底层 Buffer 的智能指针 */
std::shared_ptr<base::Buffer> Tensor::get_buffer() const { return buffer_; }

/**
 * @brief 深拷贝张量（拷贝元信息和数据）
 * @return 新的独立 Tensor，其 Buffer 与原 Tensor 不共享内存
 */
Tensor Tensor::clone() const {
  Tensor new_tensor = *this;  // 拷贝 dims、size、data_type 等标量成员
  size_t byte_size = this->byte_size();

  // 申请新的独立内存并拷贝数据
  auto allocator = buffer_->allocator();
  new_tensor.buffer_ = std::make_shared<base::Buffer>(byte_size, allocator);
  new_tensor.buffer_->copy_from(buffer_.get());
  return new_tensor;
}

/** @return 张量占用的总字节数（元素个数 × 数据类型大小） */
size_t Tensor::byte_size() const { return this->size() * DataTypeSize(data_type_); }

/**
 * @brief 计算张量在各维度上的步长（stride）
 * @return 步长列表，长度等于维度数
 *
 * 对于 N 维张量，第 i 维的 stride = dim[i+1] × dim[i+2] × ... × dim[N-1]，
 * 最后一维的 stride 恒为 1。
 */
std::vector<size_t> Tensor::strides() const {
  std::vector<size_t> strides;
  if (!dims_.empty()) {
    for (int32_t i = 0; i < dims_.size() - 1; ++i) {
      size_t stride = reduce_dimension(dims_.begin() + i + 1, dims_.end(), 1);
      strides.push_back(stride);
    }
    strides.push_back(1);  // 最后一维步长为 1
  }
  return strides;
}

/**
 * @brief 判断张量是否为空（无有效数据）
 * @return 元素数为 0、buffer 为空、或 buffer 指针为 null 时返回 true
 */
bool Tensor::is_empty() const {
  return size_ == 0 || buffer_ == nullptr || buffer_->ptr() == nullptr;
}

/**
 * @brief 内部辅助函数：初始化底层 Buffer
 * @param alloc      内存分配器
 * @param data_type  数据类型
 * @param need_alloc 是否需要分配新内存
 * @param ptr        外部内存指针
 *
 * 若 alloc 为空且 need_alloc 为 false，则将外部 ptr 包装为 Buffer（不管理生命周期）。
 * 否则通过 allocate() 申请新内存。
 */
void Tensor::init_buffer(std::shared_ptr<base::DeviceAllocator> alloc, base::DataType data_type,
                         bool need_alloc, void* ptr) {
  if (!alloc && !need_alloc) {
    // 无分配器且不申请新内存：将外部指针包装为 Buffer（仅做视图，不拥有内存）
    std::shared_ptr<base::Buffer> buffer =
        std::make_shared<base::Buffer>(data_type_size(data_type) * size_, nullptr, ptr, true);
    this->buffer_ = buffer;
  } else {
    allocate(alloc, true);  // 通过分配器申请新内存
  }
}
}  // namespace tensor