/**
 * @brief OpenAI tiktoken 风格 BPE（Byte Pair Encoding）分词器实现
 *
 * 本文件提供了 GPT-2/LLaMA3/Qwen 系列模型使用的 BPE 分词算法的 C++ 实现，核心流程：
 *   1) 正则预拆分：用 regex_ 将文本拆成若干 "piece"（基本文本片段）
 *   2) 查表：若 piece 直接在 encoder_ 词表中，映射为单个 token ID
 *   3) BPE 子词拆分：对不在词表中的 piece，执行贪心字节对合并拆分
 *   4) Special Token 处理：通过 special_regex_ 识别并单独编码特殊标记
 *
 * 与项目关联：BpeEncodeLayer（LLaMA3）和 QwenEncodeLayer 使用本类完成文本→token ID 的编码。
 */
#pragma once

#include <re2/re2.h>
#include "unordered_dense.h"

#include <cassert>
#include <limits>
#include <optional>
#include <regex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tiktoken {

/**
 * @brief BPE 字节对合并的核心算法（贪心策略）
 * @param piece  待拆分的文本片段
 * @param ranks  词表排名映射（字符串 → 优先级数字，越小越优先）
 * @param func   合并完成后，将每个子片段映射为 token ID 的回调函数
 * @return token ID 列表
 *
 * 算法思路：
 *   1. 将 piece 拆成字节/字符级别的切分点数组 parts
 *   2. 初始化每个相邻对的合并优先级 rank
 *   3. 循环：每次找到 rank 最小的相邻对进行合并，直到没有可合并的对
 *   4. 对最终的每个子片段调用 func 得到 token ID
 */
static auto _byte_pair_merge(
	const std::string &piece,
	const ankerl::unordered_dense::map<std::string, int> &ranks,
	std::function<int (int, int)> func
) -> std::vector<int> {
	std::vector<std::pair<int, int>> parts;
	parts.reserve(piece.size() + 1);
	for (auto idx = 0U; idx < piece.size() + 1; ++idx) {
		parts.emplace_back(idx, std::numeric_limits<int>::max());
	}

	auto get_rank = [&piece, &ranks](
		const std::vector<std::pair<int, int>> &parts,
		int start_idx,
		int skip
	) -> std::optional<int> {
		if (start_idx + skip + 2 < parts.size()) {
			auto s = parts[start_idx].first;
			auto e = parts[start_idx + skip + 2].first;
			auto key = piece.substr(s, e - s);
			auto iter = ranks.find(key);
			if (iter != ranks.end()) {
				return iter->second;
			}
		}
		return std::nullopt;
	};

	for (auto i = 0U; i < parts.size() - 2; ++i) {
		auto rank = get_rank(parts, i, 0);
		if (rank) {
			assert(*rank != std::numeric_limits<int>::max());
			parts[i].second = *rank;
		}
	}

	while (true) {
		if (parts.size() == 1) break;

		auto min_rank = std::make_pair<int, int>(std::numeric_limits<int>::max(), 0);
		for (auto i = 0U; i < parts.size() - 1; ++i) {
			auto rank = parts[i].second;
			if (rank < min_rank.first) {
				min_rank = { rank, i };
			}
		}

		if (min_rank.first != std::numeric_limits<int>::max()) {
			auto i = min_rank.second;
			auto rank = get_rank(parts, i, 1);
			if (rank) {
				parts[i].second = *rank;
			} else {
				parts[i].second = std::numeric_limits<int>::max();
			}
			if (i > 0) {
				auto rank = get_rank(parts, i - 1, 1);
				if (rank) {
					parts[i - 1].second = *rank;
				} else {
					parts[i - 1].second = std::numeric_limits<int>::max();
				}
			}

			parts.erase(parts.begin() + (i + 1));
		} else {
			break;
		}
	}
	std::vector<int> out;
	out.reserve(parts.size() - 1);
	for (auto i = 0U; i < parts.size() - 1; ++i) {
		out.push_back(func(parts[i].first, parts[i + 1].first));
	}
	return out;
}

/**
 * @brief 对单个文本片段执行 BPE 编码
 * @param piece  文本片段
 * @param ranks  词表排名映射
 * @return token ID 列表
 *
 * 若 piece 长度为 1，直接查 ranks；否则调用 _byte_pair_merge 进行贪心合并拆分。
 */
static auto byte_pair_encode(
	const std::string &piece,
	const ankerl::unordered_dense::map<std::string, int> &ranks
) -> std::vector<int> {
	if (piece.size() == 1) {
		return {ranks.at(piece)};
	}

	auto func = [&piece, &ranks](int start, int stop) -> int {
		std::string key = piece.substr(start, stop - start);
		return ranks.at(key);
	};

	return _byte_pair_merge(piece, ranks, func);
}

/**
 * @brief tiktoken 分词器主类
 *
 * 封装了 BPE 编码/解码的完整流程，包含普通词表和 special token 词表的双向映射，
 * 以及用于文本预拆分的正则表达式。
 */
class tiktoken {
	public:
    tiktoken() = default;

		/**
		 * @brief 构造函数
		 * @param encoder          普通词表：字符串 → token ID
		 * @param special_encoder  特殊标记词表：如 <|endoftext|> → token ID
		 * @param pattern          普通文本的正则预拆分模式串（如 GPT-2 PAT_STR）
		 */
		tiktoken(
			ankerl::unordered_dense::map<std::string, int> encoder,
			ankerl::unordered_dense::map<std::string, int> special_encoder,
			const std::string &pattern
		) {
			regex_ = std::make_unique<re2::RE2>("(" + pattern + ")");

			std::string special_pattern;
			for (const auto &item : special_encoder) {
				if (!special_pattern.empty()) {
					special_pattern += "|";
				}
				special_pattern += re2::RE2::QuoteMeta(item.first);
			}
			if (special_pattern.empty()) {
				special_regex_ = nullptr;
			} else {
				special_regex_ = std::make_unique<re2::RE2>("(" + special_pattern + ")");
			}

			encoder_ = std::move(encoder);
			special_tokens_encoder = std::move(special_encoder);

			for (const auto &[k, v] : encoder_) {
				decoder_.emplace(v, k);
			}
			// assert(encoder_.size() != decoder_.size() && "Encoder and decoder must be of equal length; maybe you had duplicate token indices in your encoder?");

			for (const auto &[k, v] : special_tokens_encoder) {
				special_tokens_decoder.emplace(v, k);
			}
		}

    /**
     * @brief 普通文本编码（不处理 special token）
     * @param text 输入文本
     * @return token ID 列表
     */
    auto encode_ordinary(const std::string &text) const -> std::vector<int> {
      return _encode_ordinary_native(text);
    }

    /**
     * @brief 完整编码（处理 special token + 普通文本）
     * @param text 输入文本
     * @return token ID 列表
     */
		auto encode(const std::string &text) const -> std::vector<int> {
			return _encode_native(text, special_tokens_encoder).first;
    }

    /**
     * @brief 对单个已匹配片段编码（内部辅助）
     * @param text 输入片段
     * @return token ID 列表
     */
    auto encode_single_piece(const std::string &text) const -> std::vector<int> {
      auto iter = encoder_.find(text);
      if (iter != encoder_.end()) {
        return {iter->second};
      }
      return byte_pair_encode(text, encoder_);
    }

    /**
     * @brief 将 token ID 列表解码为文本
     * @param tokens token ID 列表
     * @return 解码后的字符串
     */
		auto decode(const std::vector<int> &tokens) const -> std::string {
			return _decode_native(tokens);
		}

	private:
		/**
		 * @brief 在输入文本中查找下一个 special token
		 * @param input           输入文本（会被修改，消耗已处理部分）
		 * @param allowed_special 允许编码的 special token 集合
		 * @return pair：若找到则返回 (special_token 字符串, 之前的普通文本片段)，否则返回 (nullopt, 剩余全部文本)
		 */
		auto split_with_allowed_special_token(
			re2::StringPiece &input,
			const ankerl::unordered_dense::map<std::string, int> &allowed_special
		) const -> std::pair<std::optional<std::string>, re2::StringPiece> {
			if (special_regex_ == nullptr) return { std::nullopt, input };

			auto start = input.begin();
			std::string special;
			while (true) {
				if (!re2::RE2::FindAndConsume(&input, *special_regex_, &special)) {
					break;
				}

				if (allowed_special.count(special) == 1) {
					return { std::move(special), re2::StringPiece(start, input.begin() - start - special.size()) };
				}
			}

			return { std::nullopt, input };
		}

    /**
     * @brief 普通编码的内部实现（不含 special token）
     * @param text 输入文本
     * @return token ID 列表
     *
     * 流程：regex_ 拆分 → 查 encoder_ → 未命中则 BPE 拆分
     */
    auto _encode_ordinary_native(const std::string &text) const -> std::vector<int> {
      std::vector<int> ret;
      re2::StringPiece input(text);

      std::string piece;
      while (re2::RE2::FindAndConsume(&input, *regex_, &piece)) {
        auto iter = encoder_.find(piece);
        if (iter != encoder_.end()) {
          ret.push_back(iter->second);
          continue;
        }
        auto tokens = byte_pair_encode(piece, encoder_);
        ret.insert(ret.end(), tokens.begin(), tokens.end());
      }
      return ret;
    }

		/**
		 * @brief 完整编码的内部实现（含 special token）
		 * @param text            输入文本
		 * @param allowed_special 允许编码的 special token 集合
		 * @return pair：token ID 列表 + 最后一个普通 piece 的 token 数量
		 *
		 * 流程：交替处理普通文本片段（regex_ 拆分 + BPE）和 special token。
		 */
		auto _encode_native(
			const std::string &text,
			const ankerl::unordered_dense::map<std::string, int> &allowed_special
		) const -> std::pair<std::vector<int>, int> {
			std::vector<int> ret;
			int last_piece_token_len = 0;
			re2::StringPiece input(text);

			while (true) {
				auto [special, sub_input] = split_with_allowed_special_token(input, allowed_special);
				std::string piece;
				while (re2::RE2::FindAndConsume(&sub_input, *regex_, &piece)) {
					auto iter = encoder_.find(piece);
					if (iter != encoder_.end()) {
						last_piece_token_len = 1;
						ret.push_back(iter->second);
						continue;
					}
					auto tokens = byte_pair_encode(piece, encoder_);
					last_piece_token_len = tokens.size();
					ret.insert(ret.end(), tokens.begin(), tokens.end());
				}

				if (special) {
					int token = special_tokens_encoder.at(*special);
					ret.push_back(token);
					last_piece_token_len = 0;
				} else {
					break;
				}
			}

			return { ret, last_piece_token_len };
		}

		/**
		 * @brief 解码的内部实现
		 * @param tokens token ID 列表
		 * @return 拼接后的原始字符串
		 *
		 * 先查普通 decoder_，再查 special_tokens_decoder，都查不到则抛异常。
		 */
		auto _decode_native(const std::vector<int> &tokens) const -> std::string {
			std::string ret;
			ret.reserve(tokens.size() * 2);
			for (auto token : tokens) {
				std::string token_bytes;
				auto iter = decoder_.find(token);
				if (iter != decoder_.end()) {
					token_bytes = iter->second;
				} else {
					iter = special_tokens_decoder.find(token);
					if (iter != special_tokens_decoder.end()) {
						token_bytes = iter->second;
					} else {
						throw std::runtime_error("unknown token: " + std::to_string(token));
					}
				}
				ret += token_bytes;
			}
			return ret;
		}

		ankerl::unordered_dense::map<std::string, int> encoder_;           // 普通词表：字符串 → token ID
		ankerl::unordered_dense::map<std::string, int> special_tokens_encoder;  // 特殊标记词表
		ankerl::unordered_dense::map<int, std::string> decoder_;           // 反向词表：token ID → 字符串
		ankerl::unordered_dense::map<int, std::string> special_tokens_decoder;  // 特殊标记反向词表
		std::unique_ptr<re2::RE2> regex_;                                  // 普通文本预拆分正则
		std::unique_ptr<re2::RE2> special_regex_;                          // 特殊标记匹配正则
};

} // namespace tiktoken