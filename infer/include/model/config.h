/**
 * @brief 模型配置结构体
 *
 * ModelConfig：从模型权重文件头部解析的原始超参数（dim、layer_num、head_num 等）。
 * TransformerConfig：推理阶段派生出的计算参数（kv_dim、kv_mul、head_size 等），
 * 在 model init 时由 ModelConfig 转换得到。
 */
#ifndef INFER_INCLUDE_MODEL_LLAMA_CONFIG_H_
#define INFER_INCLUDE_MODEL_LLAMA_CONFIG_H_
namespace model {

/** @brief 模型权重文件中的原始配置（读取自二进制文件头部） */
struct ModelConfig {
  int32_t dim = 0;          // 模型隐藏维度（embedding / attention 维度）
  int32_t hidden_dim = 0;   // FFN 中间层维度
  int32_t layer_num = 0;    // Transformer 层数
  int32_t head_num = 0;     // 注意力头总数
  int32_t kv_head_num = 0;  // KV 头数（GQA 时 < head_num）
  int32_t vocab_size = 0;   // 词表大小
  int32_t seq_len = 0;      // 最大序列长度
#ifdef QWEN3_SUPPORT
  int32_t immediate_dim_ = 0;  // Qwen3 特有：FFN 的 immediate 投影维度
#endif
};

/** @brief 推理阶段派生的 Transformer 计算参数 */
struct TransformerConfig {
  int32_t kv_dim_ = 0;      // KV cache 每步维度 = head_size * kv_head_num
  int32_t kv_mul_ = 0;      // GQA 比例 = head_num / kv_head_num
  int32_t head_size_ = 0;   // 每个头的维度 = dim / head_num
  int32_t vocab_size_ = 0;  // 词表大小

  int32_t dim_ = 0;         // 隐藏维度
  int32_t hidden_dim_ = 0;  // FFN 中间维度
  int32_t layer_num_ = 0;   // 层数
  int32_t head_num_ = 0;    // 注意力头数
  int32_t kv_head_num_ = 0; // KV 头数
  int32_t seq_len_ = 0;     // 最大序列长度
  bool is_shared_weight_ = false;  // 输入/输出 embedding 是否共享权重
#ifdef QWEN3_SUPPORT
  int32_t immediate_dim_ = 0;  // Qwen3 特有
#endif
};
}  // namespace model
#endif  // INFER_INCLUDE_MODEL_LLAMA_CONFIG_H_
