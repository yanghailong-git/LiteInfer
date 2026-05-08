#include "../cpu/mha_kernel.h"
#include <cuda_runtime_api.h>
#include "../kernels_interface.h"

namespace kernel {

/**
 * @brief CPU 多头注意力（MHA）内核实现
 *
 * 对每个注意力头执行以下操作：
 * 1. 计算 query 与所有历史 key 的点积（含缩放 1/sqrt(head_size)）
 * 2. 对 score 做 softmax
 * 3. 用 softmax 后的 score 对 value 做加权求和
 * 4. 结果写入 mha_out
 *
 * KV Cache 布局：[layer_num, seq_len, kv_dim]
 * 通过 layer_offset 定位到当前层的缓存起始位置。
 */
void mha_kernel(int32_t pos, int32_t head_num, int32_t layer_index, int32_t seq_len,
                int32_t kv_dim, int32_t kv_mul, int32_t head_size, const tensor::Tensor& mha_out,
                const tensor::Tensor& query_tensor, const tensor::Tensor& score_tensor,
                const tensor::Tensor& key_cache_tensor, const tensor::Tensor& value_cache_tensor,
                base::DeviceType device_type, CudaConfig* config) {
  // 当前层在 KV Cache 中的起始偏移
  int32_t layer_offset = layer_index * seq_len * kv_dim;
  float scale = 1.f / std::sqrt(static_cast<float>(head_size));

  std::shared_ptr<base::DeviceAllocator> allocator;
  if (device_type == base::DeviceType::kDeviceCPU) {
    allocator = base::CPUDeviceAllocatorFactory::get_instance();
  } else {
    allocator = base::CUDADeviceAllocatorFactory::get_instance();
  }

  for (int32_t h = 0; h < head_num; ++h) {
    // 当前 head 的 score 和 query 地址
    float* score_head_addr = const_cast<float*>(score_tensor.ptr<float>() + h * seq_len);
    float* query_head_addr = const_cast<float*>(query_tensor.ptr<float>() + h * head_size);

    tensor::Tensor query_mat(base::DataType::kDataTypeFp32, head_size, false, nullptr,
                             query_head_addr);
    query_mat.set_device_type(device_type);

    // Step 1: 计算 query 与每个历史位置 t 的 key 的点积
    for (int32_t t = 0; t <= pos; t++) {
      // 当前 head 对应的 key 在 KV Cache 中的偏移
      // h / kv_mul: GQA 中多个 query head 共享同一个 kv head
      int32_t cache_offset = t * kv_dim + (h / kv_mul) * head_size;
      const float* key_head_addr = key_cache_tensor.ptr<float>() + layer_offset + cache_offset;
      tensor::Tensor key_mat(base::DataType::kDataTypeFp32, 1, head_size, false, nullptr,
                             const_cast<float*>(key_head_addr));

      tensor::Tensor score_mat(base::DataType::kDataTypeFp32, 1, false, nullptr,
                               score_head_addr + t);
      key_mat.set_device_type(device_type);
      score_mat.set_device_type(device_type);
      get_matmul_kernel(device_type)(query_mat, key_mat, score_mat, scale, config);
    }

    // Step 2: 对 score 做 softmax（只处理 [0, pos] 范围内的有效分数）
    tensor::Tensor score_head_tensor(base::DataType::kDataTypeFp32, pos + 1, false, nullptr,
                                     score_head_addr);
    score_head_tensor.set_device_type(device_type);
    get_softmax_kernel(device_type)(score_head_tensor, config ? config->stream : nullptr);

    // Step 3: 用 softmax 后的 score 对 value 加权求和
    float* output_head_ptr = const_cast<float*>(mha_out.ptr<float>()) + h * head_size;
    allocator->memset_zero(output_head_ptr, sizeof(float) * head_size,
                           config ? config->stream : nullptr, false);
    tensor::Tensor output_tensor(base::DataType::kDataTypeFp32, head_size, false, nullptr,
                                 output_head_ptr);
    output_tensor.set_device_type(device_type);

    int32_t cache_offset = (h / kv_mul) * head_size;
    float* value_head_addr =
        const_cast<float*>(value_cache_tensor.ptr<float>()) + layer_offset + cache_offset;
    tensor::Tensor value_tensor(base::DataType::kDataTypeFp32, head_size, false, nullptr,
                                value_head_addr);
    get_scale_sum_kernel(device_type)(value_tensor, score_head_tensor, output_tensor, pos,
                                      head_size, kv_dim, config ? config->stream : nullptr);
  }
}

}  // namespace kernel
