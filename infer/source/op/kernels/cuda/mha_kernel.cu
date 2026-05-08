/**
 * @brief CUDA Multi-Head Attention (MHA) 内核实现
 *
 * 包含一个 block-level softmax 设备函数，以及一个 fused MHA kernel。
 * MHA kernel 的设计：每个 block 负责一个注意力头，所有 thread 协作完成：
 *   1) 将当前 query 向量加载到共享内存
 *   2) 并行计算 Q·K^T 注意力分数（支持 GQA，通过 kv_mul 映射 head→KV head）
 *   3) 对分数序列执行 block-level softmax（数值稳定）
 *   4) 用 softmax 后的分数对 Value 做加权求和，得到输出
 *
 * 启动配置：<<<head_num, 256, head_size * sizeof(float), stream>>>
 *   - gridDim.x = head_num（每个 head 一个 block）
 *   - blockDim.x = 256
 *   - 动态共享内存 = head_size * sizeof(float)（用于缓存当前 query 向量）
 */
#include <base/cuda_config.h>
#include <tensor/tensor.h>
#include <cfloat>
#include <cub/cub.cuh>
#include "mha_kernel.cuh"
#include <base/tick.h>
#include <cuda/std/functional>
namespace kernel {
constexpr static int thread_num = 256;

/**
 * @brief 设备级 softmax，对长度为 size 的一维数组 x 做原地归一化
 *
 * 采用两步法保证数值稳定性：
 *   1) 先用 cub::BlockReduce 求全局最大值 max_val
 *   2) 每个元素减去 max_val 后求 exp，再用 BlockReduce 求和
 *   3) 每个元素除以总和
 *
 * 注意：初始化 max_val 时用 -FLT_MAX（而非 0），否则当 head_dim 较小、
 *       部分线程不参与数据时会导致数值错误甚至 NaN。
 *
 * @param x     输入/输出数组（位于共享内存或全局内存），原地改写
 * @param size  数组长度，通常为 pos + 1（当前序列长度）
 */
__device__ void softmax_gpu(float* __restrict__ x, int size) {
  int tid = threadIdx.x;
  int step = blockDim.x;

  // find max value (for numerical stability)
  // this should be FLT_MAX, not 0 !!!!
  // otherwise, the softmax may be occur nan when head_dim < 128 threads
  float max_val = tid < size ? x[tid] : -FLT_MAX;
  for (int i = tid + step; i < size; i += step) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }
  using BlockReduce = cub::BlockReduce<float, thread_num>;
  __shared__ BlockReduce::TempStorage temp;
  __shared__ float shared_val;
  // max_val = BlockReduce(temp).Reduce(max_val, cub::Max());
  max_val = BlockReduce(temp).Reduce(max_val, cuda::maximum<float>{});
  if (threadIdx.x == 0) {
    shared_val = max_val;
  }
  __syncthreads();
  max_val = shared_val;

  float sum = 0.0f;
  for (int i = tid; i < size; i += step) {
    x[i] = expf(x[i] - max_val);
    sum += x[i];
  }
  sum = BlockReduce(temp).Sum(sum);
  if (threadIdx.x == 0) {
    shared_val = sum;
  }
  __syncthreads();
  sum = shared_val;

  for (int i = tid; i < size; i += step) {
    x[i] /= sum;
  }
}


/**
 * @brief Multi-Head Attention CUDA Kernel（每个 block 处理一个 head）
 *
 * @param pos           当前生成位置（0-based，包含本次要计算的 token）
 * @param seq_len       最大序列长度（用于分配 score 和 KV cache 的 stride）
 * @param query         [head_num, head_size] 当前 token 在所有头上的 query 向量
 * @param score_ptr     [head_num, seq_len] 临时缓冲区，存储每个头的注意力分数
 * @param output        [head_num, head_size] 输出，每个头的加权 value 结果
 * @param key_cache     [layer_num, seq_len, kv_dim] 当前层所有历史 token 的 key
 * @param value_cache   [layer_num, seq_len, kv_dim] 当前层所有历史 token 的 value
 * @param kv_dim        KV cache 每步的向量维度；MHA 时为 head_size * head_num，
 *                      GQA 时为 head_size * (head_num / kv_mul)
 * @param kv_mul        GQA 中 query head 与 KV head 的比例；MHA 时 kv_mul = 1
 * @param head_num      注意力头总数
 * @param head_size     每个头的维度
 * @param layer_offset  当前层在 KV cache 中的字节偏移（layer_index * seq_len * kv_dim）
 */
__global__ void multi_head_attention_kernel(int32_t pos, int32_t seq_len, float* query,
                                            float* score_ptr, float* output, float* key_cache,
                                            float* value_cache, int32_t kv_dim, int32_t kv_mul,
                                            int32_t head_num, int32_t head_size,
                                            int32_t layer_offset) {
  int head = blockIdx.x;
  if (head >= head_num) {
    return;
  }

  extern __shared__ float s_query_head[];
  float scale = 1.f / sqrtf(float(head_size));
  float* query_head = query + head * head_size;

  // 预加载query到共享内存
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    s_query_head[i] = query_head[i];
  }
  __syncthreads();

  float* score_head = score_ptr + head * seq_len;
  // head当前的注意力头索引，kv_mul用于gqa，head_size表示一个自注意力头的维度
  // kv_dim = head_size * head_num，多头自注意力情况下的key,value 维度
  // kv_dim = head_size * head_num / kv_num，GQA情况下的key,value 维度
  int head_offset = (head / kv_mul) * head_size;
  // 计算自注意力分数
  for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
    float* key_head = key_cache + layer_offset + t * kv_dim + head_offset;

    float score = 0.0f;
    for (int i = 0; i < head_size; i += 4) {
      float4 key_val = *reinterpret_cast<float4*>(key_head + i);
      float4 query_val = *reinterpret_cast<float4*>(s_query_head + i);

      score += key_val.x * query_val.x + key_val.y * query_val.y + key_val.z * query_val.z +
               key_val.w * query_val.w;
    }

    score *= scale;
    score_head[t] = score;
  }
  __syncthreads();

  softmax_gpu(score_head, pos + 1);
  __syncthreads();

  float* output_head = output + head * head_size;
  // 使用自注意力分数对value矩阵加权
  for (int i = threadIdx.x; i < head_size; i += blockDim.x) {
    float value = 0.0f;
    for (int t = 0; t <= pos; t++) {
      float* value_head = value_cache + layer_offset + t * kv_dim + head_offset;
      float score = score_head[t];
      value += score * value_head[i];
    }
    output_head[i] = value;
  }
}

/**
 * @brief MHA CUDA 包装函数，负责计算 layer_offset 并启动 kernel
 *
 * @param pos                当前生成位置
 * @param head_num           注意力头总数
 * @param layer_index        当前 Transformer 层索引（用于计算 KV cache 偏移）
 * @param seq_len            最大序列长度
 * @param kv_dim             KV cache 每步维度
 * @param kv_mul             GQA 比例（MHA 时为 1）
 * @param head_size          每个头的维度
 * @param mha_out            输出 Tensor [head_num, head_size]
 * @param query_tensor       输入 Query Tensor [head_num, head_size]
 * @param score_tensor       临时分数缓冲区 Tensor [head_num, seq_len]
 * @param key_cache_tensor   KV Cache Key Tensor [layer_num, seq_len, kv_dim]
 * @param value_cache_tensor KV Cache Value Tensor [layer_num, seq_len, kv_dim]
 * @param device_type        设备类型（此处忽略，已由 config->stream 决定）
 * @param config             CUDA 配置（stream、handle 等）
 */
void mha_kernel_cu(int32_t pos, int32_t head_num, int32_t layer_index, int32_t seq_len,
                   int32_t kv_dim, int32_t kv_mul, int32_t head_size, const tensor::Tensor& mha_out,
                   const tensor::Tensor& query_tensor, const tensor::Tensor& score_tensor,
                   const tensor::Tensor& key_cache_tensor, const tensor::Tensor& value_cache_tensor,
                   base::DeviceType device_type, CudaConfig* config) {
  UNUSED(device_type);
  // 计算当前层在 KV cache 中的起始偏移量
  int32_t layer_offset = layer_index * seq_len * kv_dim;
  float* query = const_cast<float*>(query_tensor.ptr<float>());
  float* score = const_cast<float*>(score_tensor.ptr<float>());
  float* output = const_cast<float*>(mha_out.ptr<float>());

  float* key_cache = const_cast<float*>(key_cache_tensor.ptr<float>());
  float* value_cache = const_cast<float*>(value_cache_tensor.ptr<float>());

  // 启动 kernel：每个 head 一个 block，256 threads/block，动态 shared mem 缓存 query
  cudaStream_t stream = config->stream;
  multi_head_attention_kernel<<<head_num, thread_num, head_size * sizeof(float), stream>>>(
      pos, seq_len, query, score, output, key_cache, value_cache, kv_dim, kv_mul, head_num,
      head_size, layer_offset);
}

}  // namespace kernel