#include "rope_kernel.h"

namespace kernel {

#if defined(LLAMA3_SUPPORT)

/**
 * @brief LLaMA3 的 RoPE sin/cos 缓存预计算
 *
 * 使用 base = 500000 的频率公式：
 *   freq = 1.0 / 500000^(head_dim / head_size)
 */
void sin_cos_cache_calc_cpu(int head_size, int max_seq_len, float* sin_cache, float* cos_cache) {
  for (int pos = 0; pos < max_seq_len; ++pos) {
    for (int head_dim = 0; head_dim < head_size; ++head_dim) {
      float freq =
          1.0f / std::pow(500000.0f, static_cast<float>(head_dim) / static_cast<float>(head_size));
      float val = static_cast<float>(pos) * freq;
      float fcr = cosf(val);
      float fci = sinf(val);
      *(sin_cache + pos * head_size + head_dim) = fci;
      *(cos_cache + pos * head_size + head_dim) = fcr;
    }
  }
}

/**
 * @brief LLaMA3/Qwen2/Qwen3 的 RoPE 应用内核（Neox 风格，按对旋转）
 *
 * 对 query/key 向量中每对相邻元素应用 2D 旋转：
 *   [v0, v1] @ [cos, -sin] = [v0*cos - v1*sin, v0*sin + v1*cos]
 *              [sin,  cos]
 *
 * 每两个 head_dim 共享同一组 sin/cos（head_dim * 2 索引）。
 */
void rope_kernel_cpu(int32_t dim, int32_t kv_dim, int32_t head_size, const tensor::Tensor& input_q,
                     const tensor::Tensor& input_k, const tensor::Tensor& input_pos,
                     const tensor::Tensor& sin_cache, const tensor::Tensor& cos_cache,
                     void* stream) {
  UNUSED(stream);
  const int32_t pos = *input_pos.ptr<int32_t>(0);

  for (int32_t i = 0; i < dim; i += head_size) {
    for (int32_t head_dim = i % head_size; head_dim < head_size / 2; head_dim++) {
      // 每对共享一组 sin/cos（head_dim * 2 索引）
      float fci = *(sin_cache.ptr<float>() + pos * head_size + head_dim * 2);
      float fcr = *(cos_cache.ptr<float>() + pos * head_size + head_dim * 2);

      // rotn=2: 同时旋转 query 和 key；rotn=1: 只旋转 query（当 i >= kv_dim 时）
      int32_t rotn = i < kv_dim ? 2 : 1;
      for (int32_t v = 0; v < rotn; v++) {
        float* vec =
            const_cast<float*>(v == 0 ? input_q.ptr<float>() : input_k.ptr<float>());
        float v0 = vec[i + head_dim];
        float v1 = vec[i + head_dim + head_size / 2];
        vec[i + head_dim] = v0 * fcr - v1 * fci;
        vec[i + head_dim + head_size / 2] = v0 * fci + v1 * fcr;
      }
    }
  }
}

#elif defined(QWEN2_SUPPORT) || defined(QWEN3_SUPPORT)

/**
 * @brief Qwen2/Qwen3 的 RoPE sin/cos 缓存预计算
 *
 * 使用 base = 1000000 的频率公式：
 *   freq = 1.0 / 1000000^(head_dim / head_size)
 */
void sin_cos_cache_calc_cpu(int head_size, int max_seq_len, float* sin_cache, float* cos_cache) {
  for (int pos = 0; pos < max_seq_len; ++pos) {
    for (int head_dim = 0; head_dim < head_size; ++head_dim) {
      float freq =
          1.0f / std::pow(1000000.0f, static_cast<float>(head_dim) / static_cast<float>(head_size));
      float val = static_cast<float>(pos) * freq;
      float fcr = cosf(val);
      float fci = sinf(val);
      *(sin_cache + pos * head_size + head_dim) = fci;
      *(cos_cache + pos * head_size + head_dim) = fcr;
    }
  }
}

/**
 * @brief Qwen2/Qwen3 的 RoPE 应用内核（与 LLaMA3 相同的 Neox 风格）
 */
void rope_kernel_cpu(int32_t dim, int32_t kv_dim, int32_t head_size, const tensor::Tensor& input_q,
                     const tensor::Tensor& input_k, const tensor::Tensor& input_pos,
                     const tensor::Tensor& sin_cache, const tensor::Tensor& cos_cache,
                     void* stream) {
  UNUSED(stream);
  const int32_t pos = *input_pos.ptr<int32_t>(0);

  for (int32_t i = 0; i < dim; i += head_size) {
    for (int32_t head_dim = i % head_size; head_dim < head_size / 2; head_dim++) {
      float fci = *(sin_cache.ptr<float>() + pos * head_size + head_dim * 2);
      float fcr = *(cos_cache.ptr<float>() + pos * head_size + head_dim * 2);

      int32_t rotn = i < kv_dim ? 2 : 1;
      for (int32_t v = 0; v < rotn; v++) {
        float* vec =
            const_cast<float*>(v == 0 ? input_q.ptr<float>() : input_k.ptr<float>());
        float v0 = vec[i + head_dim];
        float v1 = vec[i + head_dim + head_size / 2];
        vec[i + head_dim] = v0 * fcr - v1 * fci;
        vec[i + head_dim + head_size / 2] = v0 * fci + v1 * fcr;
      }
    }
  }
}

#else

/**
 * @brief 原始 LLaMA 的 RoPE sin/cos 缓存预计算
 *
 * 使用 base = 10000 的频率公式（原始 LLaMA 风格）：
 *   freq = 1.0 / 10000^(head_dim / head_size)
 */
void sin_cos_cache_calc_cpu(int head_size, int max_seq_len, float* sin_cache, float* cos_cache) {
  for (int pos = 0; pos < max_seq_len; ++pos) {
    for (int head_dim = 0; head_dim < head_size; ++head_dim) {
      float freq =
          1.0f / std::pow(10000.0f, static_cast<float>(head_dim) / static_cast<float>(head_size));
      float val = static_cast<float>(pos) * freq;
      float fcr = cosf(val);
      float fci = sinf(val);
      *(sin_cache + pos * head_size + head_dim) = fci;
      *(cos_cache + pos * head_size + head_dim) = fcr;
    }
  }
}

/**
 * @brief 原始 LLaMA 的 RoPE 应用内核（逐元素旋转，非 Neox 风格）
 *
 * 对 query/key 向量中每对相邻元素应用 2D 旋转，
 * 但按连续的两个元素配对（而非 head_size/2 对半）。
 */
void rope_kernel_cpu(int32_t dim, int32_t kv_dim, int32_t head_size, const tensor::Tensor& input_q,
                     const tensor::Tensor& input_k, const tensor::Tensor& input_pos,
                     const tensor::Tensor& sin_cache, const tensor::Tensor& cos_cache,
                     void* stream) {
  UNUSED(stream);
  const int32_t pos = *input_pos.ptr<int32_t>(0);

  for (int32_t i = 0; i < dim; i += 2) {
    int32_t head_dim = i % head_size;
    float fci = *(sin_cache.ptr<float>() + pos * head_size + head_dim);
    float fcr = *(cos_cache.ptr<float>() + pos * head_size + head_dim);

    int32_t rotn = i < kv_dim ? 2 : 1;
    for (int32_t v = 0; v < rotn; v++) {
      float* vec =
          const_cast<float*>(v == 0 ? input_q.ptr<float>() : input_k.ptr<float>());
      float v0 = vec[i];
      float v1 = vec[i + 1];
      vec[i] = v0 * fcr - v1 * fci;
      vec[i + 1] = v0 * fci + v1 * fcr;
    }
  }
}

#endif

}  // namespace kernel
