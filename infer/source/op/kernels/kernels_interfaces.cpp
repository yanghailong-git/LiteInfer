/**
 * @brief Kernel 工厂函数实现：根据 device_type 分发到 CPU / CUDA 后端
 *
 * 本文件实现了 kernels_interface.h 中声明的所有 get_*_kernel() 工厂函数。
 * 每个函数根据传入的 device_type 返回对应后端的实际 kernel 函数指针：
 *   - kDeviceCPU → 返回 *_cpu 或 *_normal 后缀的实现
 *   - kDeviceCUDA → 返回 *_cu 后缀的 CUDA kernel 实现
 *
 * 注意：部分 kernel 目前仅在单一后端实现（如 quant8、rmsnorm_dim 仅 CUDA；
 *       scale、softmax、scale_sum 仅 CPU），传入不支持的后端会触发 FATAL。
 */
#include <base/base.h>
#include "cpu/add_kernel.h"
#include "cpu/emb_kernel.h"
#include "cpu/matmul_kernel.h"
#include "cpu/mha_kernel.h"
#include "cpu/rmsnorm_kernel.h"
#include "cpu/rope_kernel.h"
#include "cpu/scale_kernel.h"
#include "cpu/scale_sum_kernel.h"
#include "cpu/softmax_kernel.h"
#include "cpu/swiglu_kernel.h"
#include "cuda/add_kernel.cuh"
#include "cuda/emb_kernel.cuh"
#include "cuda/matmul_kernel.cuh"
#include "cuda/mha_kernel.cuh"
#include "cuda/rmsnorm_kernel.cuh"
#include "cuda/rope_kernel.cuh"
#include "cuda/swiglu_kernel.cuh"
#include "kernels_interface.h"
namespace kernel {

/**
 * @brief 获取逐元素加法 kernel
 * @param device_type CPU 或 CUDA
 * @return 对应后端的 AddKernel 函数指针
 */
AddKernel get_add_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return add_kernel_cpu;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return add_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get a add kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取词嵌入查找 kernel
 * @param device_type CPU 或 CUDA
 * @return 对应后端的 EmbeddingKernel 函数指针
 */
EmbeddingKernel get_emb_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return emb_kernel_normal;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return emb_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get an embedding kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取 FP32 矩阵乘法 kernel
 * @param device_type CPU 或 CUDA
 * @return 对应后端的 MatmulKernel 函数指针
 */
MatmulKernel get_matmul_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return matmul_kernel_cpu;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return matmul_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get an matmul kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取 INT8 量化矩阵乘法 kernel（仅 CUDA 支持）
 * @param device_type 必须为 CUDA，否则触发 FATAL
 * @return CUDA 端的 MatmulKernelQuant 函数指针
 */
MatmulKernelQuant get_matmul_kernel_quant8(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCUDA) {
    return matmul_kernel_cu_qint8;
  } else {
    LOG(FATAL) << "Unknown device type for get an matmul kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取 Multi-Head Attention kernel
 * @param device_type CPU 或 CUDA
 * @return 对应后端的 MHAKernel 函数指针
 */
MHAKernel get_mha_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return mha_kernel;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return mha_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get an mha kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取 RoPE（旋转位置编码）kernel
 * @param device_type CPU 或 CUDA
 * @return 对应后端的 RoPEKernel 函数指针
 */
RoPEKernel get_rope_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return rope_kernel_cpu;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return rope_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get a rope kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取原地缩放 kernel（仅 CPU 支持）
 * @param device_type 必须为 CPU，否则触发 FATAL
 * @return CPU 端的 ScaleKernel 函数指针
 */
ScaleKernel get_scale_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return scale_inplace_cpu;
  } else {
    LOG(FATAL) << "Unknown device type for get a rope kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取原地 Softmax kernel（仅 CPU 支持）
 * @param device_type 必须为 CPU，否则触发 FATAL
 * @return CPU 端的 SoftmaxInplaceKernel 函数指针
 */
SoftmaxInplaceKernel get_softmax_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return softmax_inplace_cpu;
  } else {
    LOG(FATAL) << "Unknown device type for get an softmax kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取 SwiGLU 激活 kernel
 * @param device_type CPU 或 CUDA
 * @param stream      CUDA 流指针（CPU 实现中忽略）
 * @return 对应后端的 SwigluKernel 函数指针
 */
SwigluKernel get_swiglu_kernel(base::DeviceType device_type, void* stream) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return swiglu_kernel_cpu;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return swiglu_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get a swiglu kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取 RMSNorm kernel
 * @param device_type CPU 或 CUDA
 * @return 对应后端的 RMSNormKernel 函数指针
 */
RMSNormKernel get_rmsnorm_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return rmsnorm_kernel_cpu;
  } else if (device_type == base::DeviceType::kDeviceCUDA) {
    return rmsnorm_kernel_cu;
  } else {
    LOG(FATAL) << "Unknown device type for get a rmsnorm kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取指定维度的 RMSNorm kernel（仅 CUDA 支持，用于 Qwen3 的 Q/K norm）
 * @param device_type 必须为 CUDA，否则触发 FATAL
 * @return CUDA 端的 RMSNormKernelDim 函数指针
 */
RMSNormKernelDim get_rmsnorm_dim_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCUDA) {
    return rmsnorm_kernel_cu_dim;
  } else {
    LOG(FATAL) << "Unknown device type for get a rmsnorm dim kernel.";
    return nullptr;
  }
}

/**
 * @brief 获取缩放求和 kernel（仅 CPU 支持）
 * @param device_type 必须为 CPU，否则触发 FATAL
 * @return CPU 端的 ScaleSumKernel 函数指针
 */
ScaleSumKernel get_scale_sum_kernel(base::DeviceType device_type) {
  if (device_type == base::DeviceType::kDeviceCPU) {
    return scale_sum_kernel_cpu;
  } else {
    LOG(FATAL) << "Unknown device type for get a scale and reduce kernel.";
    return nullptr;
  }
}

}  // namespace kernel
