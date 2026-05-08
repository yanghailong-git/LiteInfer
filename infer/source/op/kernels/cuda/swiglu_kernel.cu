#include <tensor/tensor.h>
#include "swiglu_kernel.cuh"

namespace kernel {

/**
 * @brief CUDA SwiGLU 激活核函数（FP32）
 *
 * 每个 block 将对应位置的 input1 和 input2 加载到共享内存，
 * 然后计算：
 *   gate = input1 * sigmoid(input1)   // Swish 门控
 *   out  = gate * input2              // 逐元素乘法门控输出
 *
 * 共享内存分配：2 * blockDim.x * sizeof(float)
 *   - 前一半存储 input1
 *   - 后一半存储 input2
 */
__global__ void swiglu_kernel_cu_fp32(int size, const float* in1, const float* in2, float* out) {
  int tid = threadIdx.x;
  int idx = threadIdx.x + blockDim.x * blockIdx.x;
  if (idx >= size) {
    return;
  }
  extern __shared__ float shared_mem[];
  float* smem1 = shared_mem;
  float* smem2 = shared_mem + blockDim.x;

  // 协作加载到共享内存
  smem1[tid] = in1[idx];
  smem2[tid] = in2[idx];
  __syncthreads();

  // Swish 激活：x * sigmoid(x)
  float value = 1.0f / (1.0f + exp(-smem1[tid]));
  smem1[tid] = smem1[tid] * value;

  // 门控输出
  out[idx] = smem1[tid] * smem2[tid];
}

/**
 * @brief CUDA SwiGLU 主机端封装
 */
void swiglu_kernel_cu(const tensor::Tensor& input1, const tensor::Tensor& input2,
                      const tensor::Tensor& output, void* stream) {
  CHECK_EQ(input1.is_empty(), false);
  CHECK(input1.device_type() == base::DeviceType::kDeviceCUDA);

  CHECK_EQ(input2.is_empty(), false);
  CHECK(input2.device_type() == base::DeviceType::kDeviceCUDA);

  CHECK_EQ(output.is_empty(), false);
  CHECK(output.device_type() == base::DeviceType::kDeviceCUDA);

  int size = static_cast<int32_t>(input1.size());
  int threads = 128;
  int blocks = (size + threads - 1) / threads;
  const size_t shmem = threads * sizeof(float) * 2;  // 共享内存：input1 + input2
  if (!stream) {
    swiglu_kernel_cu_fp32<<<blocks, threads, shmem>>>(
        size, input1.ptr<float>(), input2.ptr<float>(), const_cast<float*>(output.ptr<float>()));
  } else {
    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    swiglu_kernel_cu_fp32<<<blocks, threads, shmem, stream_>>>(
        size, input1.ptr<float>(), input2.ptr<float>(), const_cast<float*>(output.ptr<float>()));
  }
}

}  // namespace kernel
