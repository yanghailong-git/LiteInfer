/**
 * @brief Unicode 处理工具函数声明头文件
 *
 * 提供 UTF-8 编解码、字符属性查询、NFD 规范化、大小写转换、字节↔UTF-8 映射
 * 以及基于正则的文本预拆分等功能。主要用于 tokenizer 的文本预处理阶段。
 *
 * 与 unicode-data.h / unicode-data.cpp 配合：字符属性通过查表获取，
 * unicode_ranges_flags 等数据在初始化时构建为 O(1) 的 flag 数组。
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// TODO: prefix all symbols with "llama_"

/** @brief Unicode 码点属性标志位结构体（位域，紧凑存储） */
struct codepoint_flags {
    enum {
        UNDEFINED       = 0x0001,
        NUMBER          = 0x0002,  // regex: \p{N}
        LETTER          = 0x0004,  // regex: \p{L}
        SEPARATOR       = 0x0008,  // regex: \p{Z}
        ACCENT_MARK     = 0x0010,  // regex: \p{M}
        PUNCTUATION     = 0x0020,  // regex: \p{P}
        SYMBOL          = 0x0040,  // regex: \p{S}
        CONTROL         = 0x0080,  // regex: \p{C}
        MASK_CATEGORIES = 0x00FF,
    };

    // codepoint type
    uint16_t is_undefined   : 1;
    uint16_t is_number      : 1;  // regex: \p{N}
    uint16_t is_letter      : 1;  // regex: \p{L}
    uint16_t is_separator   : 1;  // regex: \p{Z}
    uint16_t is_accent_mark : 1;  // regex: \p{M}
    uint16_t is_punctuation : 1;  // regex: \p{P}
    uint16_t is_symbol      : 1;  // regex: \p{S}
    uint16_t is_control     : 1;  // regex: \p{C}
    // helper flags
    uint16_t is_whitespace  : 1;  // regex: \s
    uint16_t is_lowercase   : 1;
    uint16_t is_uppercase   : 1;
    uint16_t is_nfd         : 1;

    /** @brief 从 uint16_t 解码（位模式直接映射到 bit field） */
    inline codepoint_flags(const uint16_t flags=0) {
        *reinterpret_cast<uint16_t*>(this) = flags;
    }

    /** @brief 将 bit field 编码为 uint16_t */
    inline uint16_t as_uint() const {
        return *reinterpret_cast<const uint16_t*>(this);
    }

    /** @brief 获取类别标志位（低 8 位） */
    inline uint16_t category_flag() const {
        return this->as_uint() & MASK_CATEGORIES;
    }
};

/**
 * @brief 获取 UTF-8 首字节指示的字符长度
 * @param src UTF-8 首字节
 * @return 该字符占用的字节数（1~4），非法首字节返回 0
 */
size_t unicode_len_utf8(char src);

/**
 * @brief 将单个 Unicode 码点编码为 UTF-8 字符串
 * @param cp Unicode 码点
 * @return UTF-8 编码字符串
 */
std::string unicode_cpt_to_utf8(uint32_t cp);

/**
 * @brief 从 UTF-8 字符串中解析下一个码点（带偏移推进）
 * @param utf8   输入 UTF-8 字符串
 * @param offset 当前偏移（会被修改为解析后的新偏移）
 * @return 解析出的 Unicode 码点
 */
uint32_t unicode_cpt_from_utf8(const std::string & utf8, size_t & offset);

/**
 * @brief 将完整 UTF-8 字符串解码为码点列表
 * @param utf8 输入字符串
 * @return Unicode 码点列表
 */
std::vector<uint32_t> unicode_cpts_from_utf8(const std::string & utf8);

/**
 * @brief 对码点列表执行 NFD（Canonical Decomposition）规范化
 * @param cpts 输入码点列表
 * @return 规范化后的码点列表
 */
std::vector<uint32_t> unicode_cpts_normalize_nfd(const std::vector<uint32_t> & cpts);

/**
 * @brief 查询单个码点的属性标志
 * @param cp Unicode 码点
 * @return 该码点的属性标志（字母、数字、空白等）
 */
codepoint_flags unicode_cpt_flags(const uint32_t cp);

/**
 * @brief 查询 UTF-8 字符串首字符的属性标志
 * @param utf8 输入 UTF-8 字符串
 * @return 首字符的属性标志
 */
codepoint_flags unicode_cpt_flags(const std::string & utf8);

/**
 * @brief 将单个字节值编码为对应的 UTF-8 表示（用于 BPE 字节回退映射）
 * @param byte 字节值（0~255）
 * @return 对应的 UTF-8 字符串
 */
std::string unicode_byte_to_utf8(uint8_t byte);

/**
 * @brief 将 UTF-8 字符串解码为单个字节值（BPE 字节回退的逆操作）
 * @param utf8 输入 UTF-8 字符串
 * @return 对应的字节值
 */
uint8_t unicode_utf8_to_byte(const std::string & utf8);

/**
 * @brief 将码点转换为小写形式
 * @param cp 输入码点
 * @return 小写码点（若无对应小写则返回原值）
 */
uint32_t unicode_tolower(uint32_t cp);

/**
 * @brief 使用正则表达式列表对文本进行预拆分（用于 BPE tokenizer）
 * @param text         输入文本
 * @param regex_exprs  正则表达式列表（优先使用 RE2，fallback 到 std::regex）
 * @return 拆分后的子字符串列表
 *
 * 实现支持：
 *   - GPT-2 和 LLaMA3 使用手写状态机实现
 *   - 其他情况使用 std::regex，配合 Unicode 字符分类折叠技巧
 *     （将 Unicode 码点映射到单字节代理后再匹配）
 */
std::vector<std::string> unicode_regex_split(const std::string & text, const std::vector<std::string> & regex_exprs);
