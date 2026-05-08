/**
 * @brief 文本编码/解码层实现
 *
 * 本文件实现了三种 tokenizer 编码器：
 *   1) SpeEncodeLayer：基于 SentencePiece（.model 文件），用于 LLaMA 系列
 *   2) BpeEncodeLayer：基于 BPE/tiktoken（.json 文件），用于 LLaMA3
 *   3) QwenEncodeLayer：继承自 BpeEncodeLayer，但使用 Qwen 特有的 special token，用于 Qwen2/3
 *
 * 每个编码器提供 encode（文本 → token ID 列表）和 decode（token ID → 文本）功能，
 * 并支持可选的 BOS/EOS 标记插入。
 */
#include "op/encode.h"
#include <glog/logging.h>
#include "base/unicode.h"
namespace op {

// EncodeLayer::EncodeLayer(
//     base::DeviceType device_type,std::string token_model_path, bool has_bos, bool has_eos,
//     : Layer(device_type, LayerType::kLayerEncode, "Encode"),
//       has_bos_(has_bos),
//       has_eos_(has_eos),
//       spe(std::move(sentence_piece_processor)) {}

/**
 * @brief 将单个 token ID 解码为字符串
 * @param token_id  token ID
 * @return 对应的文本片段
 */
std::string SpeEncodeLayer::decode(int32_t token_id) const {
  CHECK(spe != nullptr);
  std::vector<int32_t> token_ids{token_id};
  return this->spe->DecodeIds(token_ids);
}

/**
 * @brief 将 token ID 列表解码为完整字符串
 * @param token_ids  token ID 列表
 * @return 解码后的文本
 */
std::string SpeEncodeLayer::decode(const std::vector<int32_t>& token_ids) const {
  CHECK(spe != nullptr);
  return this->spe->DecodeIds(token_ids);
}

/**
 * @brief SentencePiece 编码器构造函数
 * @param token_model_path  SentencePiece 模型文件路径（.model）
 * @param has_bos           是否在编码结果前添加 BOS 标记
 * @param has_eos           是否在编码结果后添加 EOS 标记
 */
SpeEncodeLayer::SpeEncodeLayer(std::string token_model_path, bool has_bos, bool has_eos)
    : EncodeLayerBase(std::move(token_model_path), has_bos, has_eos) {
  using namespace sentencepiece::util;
  spe = std::make_unique<sentencepiece::SentencePieceProcessor>();
  auto rc = spe->Load(token_model_path_);
  if (rc.code() != StatusCode::kOk) {
    LOG(FATAL)
        << "The token model path is not valid, please check the path and type of token model.";
  }
}

/**
 * @brief 使用 SentencePiece 将文本编码为 token ID 列表
 * @param sentence  输入文本
 * @return token ID 列表（可选包含 BOS/EOS）
 */
std::vector<int32_t> SpeEncodeLayer::encode(const std::string& sentence) const {
  CHECK(spe != nullptr);
  // sentencepiece
  std::vector<int32_t> input_ids = spe->EncodeAsIds(sentence);
  if (has_bos_) {
    input_ids.insert(input_ids.begin(), spe->bos_id());
  }
  if (has_eos_) {
    input_ids.push_back(spe->eos_id());
  }
  return input_ids;
}

/**
 * @brief 判断 token 是否为句子结束标记
 * @param token_id  token ID
 * @return 是 EOS 则返回 true
 */
bool SpeEncodeLayer::is_sentence_ending(int32_t token_id) const {
  CHECK(this->spe != nullptr);
  return token_id == this->spe->eos_id();
}

/**
 * @brief 获取词表大小
 * @return 词表中的 token 总数
 */
int32_t SpeEncodeLayer::vocab_size() const {
  CHECK(spe != nullptr);
  return spe->GetPieceSize();
}

/** @brief GPT-2/LLaMA3 分词用的正则表达式模式串 */
#if defined(LLAMA3_SUPPORT) || defined(QWEN2_SUPPORT) || defined(QWEN3_SUPPORT)
static const std::string PAT_STR =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?:$|[^\S])|\s+)";

/**
 * @brief BPE/tiktoken 编码器构造函数（用于 LLaMA3）
 * @param token_model_path  tokenizer JSON 文件路径
 * @param has_bos           是否添加 BOS 标记
 * @param has_eos           是否添加 EOS 标记
 *
 * 加载 JSON 后提取 added_tokens（special tokens）和 vocab（常规词表），
 * 将 vocab key 经过 Unicode 字节映射转换后，构造 tiktoken 分词器。
 */
BpeEncodeLayer::BpeEncodeLayer(std::string token_model_path, bool has_bos, bool has_eos)
    : EncodeLayerBase(std::move(token_model_path), has_bos, has_eos) {
  using json = nlohmann::json;
  std::ifstream f(token_model_path_);
  CHECK(f.is_open())
      << "The token model path is not valid, please check the path and type of token model.";
  json data;
  try {
    data = json::parse(f);
  } catch (json::parse_error&) {
    LOG(FATAL)
        << "The token model path is not valid, please check the path and type of token model.";
  }

  const auto& datas = data["added_tokens"];
  ankerl::unordered_dense::map<std::string, int> special_tokens;
  for (const auto& data1 : datas) {
    int id = data1["id"];
    std::string content = data1["content"];
    special_tokens.insert({content, id});
  }

  ankerl::unordered_dense::map<std::string, int> encoder;
  const auto& vocabs = data["model"]["vocab"];
  const auto& vocab_items = vocabs.items();
  for (const auto& v : vocab_items) {
    const auto cpts = unicode_cpts_from_utf8(v.key());
    std::string key;
    for (const auto cpt : cpts) {
      const auto utf8 = unicode_cpt_to_utf8(cpt);
      key += unicode_utf8_to_byte(utf8);
    }
    const int32_t id = v.value();
    encoder[key] = id;
  }
  bos_id_ = special_tokens["<|begin_of_text|>"];
  eos_id_ = special_tokens["<|end_of_text|>"];
  stop_token1_ = eos_id_;
  stop_token2_ = special_tokens["<|eot_id|>"];

  num_token_ = encoder.size() + special_tokens.size();
  tiktoken_ = std::make_unique<tiktoken::tiktoken>(encoder, special_tokens, PAT_STR);
}

/**
 * @brief 使用 BPE/tiktoken 将文本编码为 token ID 列表
 * @param sentence  输入文本
 * @return token ID 列表（空格先映射为 Ġ，再经 tiktoken 编码，最后可选加 BOS/EOS）
 */
std::vector<int32_t> BpeEncodeLayer::encode(const std::string& sentence) const {
  CHECK(this->tiktoken_ != nullptr);
  std::map<std::string, std::string> replacements;
  replacements[" "] = "Ġ";
  std::string s = absl::StrReplaceAll(sentence, replacements);
  auto input_ids = this->tiktoken_->encode(s);

  if (has_bos_) {
    input_ids.insert(input_ids.begin(), bos_id_);
  }
  if (has_eos_) {
    input_ids.push_back(eos_id_);
  }
  return input_ids;
}

/**
 * @brief 单个 token ID 解码（未实现，返回空串）
 */
std::string BpeEncodeLayer::decode(int32_t token_id) const { return ""; }

/**
 * @brief 将 token ID 列表解码为文本
 * @param token_ids  token ID 列表
 * @return 解码后的文本（Ġ 反向映射为空格）
 */
std::string BpeEncodeLayer::decode(const std::vector<int32_t>& token_ids) const {
  CHECK(this->tiktoken_ != nullptr);
  auto s = tiktoken_->decode(token_ids);
  std::map<std::string, std::string> reverse_replacements;
  reverse_replacements["Ġ"] = " ";
  const std::string& sentence = absl::StrReplaceAll(s, reverse_replacements);
  return sentence;
}

/**
 * @brief 判断 token 是否为句子结束标记
 * @param token_id  token ID
 * @return 是 stop_token1_ 或 stop_token2_ 则返回 true
 */
bool BpeEncodeLayer::is_sentence_ending(int32_t token_id) const {
  if (token_id == stop_token1_ || token_id == stop_token2_) {
    return true;
  } else {
    return false;
  }
}

/**
 * @brief 获取词表大小
 * @return 编码器中实际使用的 token 总数（vocab + special tokens）
 */
int32_t BpeEncodeLayer::vocab_size() const {
  CHECK(this->tiktoken_ != nullptr);
  return num_token_;
}

/**
 * @brief Qwen 编码器构造函数（继承 BpeEncodeLayer，但使用 Qwen 特有的 special token）
 * @param token_model_path  tokenizer JSON 文件路径
 * @param has_bos           是否添加 BOS 标记
 * @param has_eos           是否添加 EOS 标记
 *
 * 与 BpeEncodeLayer 的区别在于 special token 的映射：
 *   - bos_id = <|im_start|>
 *   - eos_id = <|im_end|>
 *   - stop_token2 = <|endoftext|>
 */
QwenEncodeLayer::QwenEncodeLayer(std::string token_model_path, bool has_bos, bool has_eos)
    : BpeEncodeLayer(std::move(token_model_path), has_bos, has_eos) {
  using json = nlohmann::json;
  std::ifstream f(token_model_path_);

  json data = json::parse(f);
  const auto& datas = data["added_tokens"];
  ankerl::unordered_dense::map<std::string, int> special_tokens;
  for (const auto& data1 : datas) {
    int id = data1["id"];
    std::string content = data1["content"];
    special_tokens.insert({content, id});
  }

  ankerl::unordered_dense::map<std::string, int> encoder;
  const auto& vocabs = data["model"]["vocab"];
  const auto& vocab_items = vocabs.items();
  for (const auto& v : vocab_items) {
    const auto cpts = unicode_cpts_from_utf8(v.key());
    std::string key;
    for (const auto cpt : cpts) {
      const auto utf8 = unicode_cpt_to_utf8(cpt);
      key += unicode_utf8_to_byte(utf8);
    }
    const int32_t id = v.value();
    encoder[key] = id;
  }
  bos_id_ = special_tokens["<|im_start|>"];
  eos_id_ = special_tokens["<|im_end|>"];
  stop_token1_ = eos_id_;
  stop_token2_ = special_tokens["<|endoftext|>"];

  num_token_ = encoder.size() + special_tokens.size();
  tiktoken_ = std::make_unique<tiktoken::tiktoken>(encoder, special_tokens, PAT_STR);
}

#endif
}  // namespace op
