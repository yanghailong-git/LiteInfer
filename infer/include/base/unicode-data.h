/**
 * @brief Unicode 属性数据库的声明头文件
 *
 * 本文件声明了 5 组 Unicode 字符属性的外部常量数据，这些数据在
 * `infer/source/base/unicode-data.cpp` 中定义，用于支持 tokenizer 中的
 * 字符分类、大小写转换和 NFD 规范化。
 *
 * 数据内容：
 *   - unicode_ranges_flags：Unicode 码点范围 → 属性标志位（字母、数字、标点等）
 *   - unicode_set_whitespace：空白字符码点集合
 *   - unicode_map_lowercase：大写 → 小写映射
 *   - unicode_map_uppercase：小写 → 大写映射
 *   - unicode_ranges_nfd：NFD（规范分解）的码点范围映射
 *
 * MAX_CODEPOINTS = 0x110000 是 Unicode 标准定义的最大码点数（含补充平面）。
 */
#pragma once

#include <cstdint>
#include <vector>
#include <unordered_map>
#include <unordered_set>

/** @brief NFD 规范化范围结构体：[first, last] 范围的码点映射到 nfd */
struct range_nfd {
    uint32_t first;  // 范围起始码点
    uint32_t last;   // 范围结束码点
    uint32_t nfd;    // 分解后的基准码点
};

/** @brief Unicode 最大码点数（0x110000 = 1,114,112，覆盖全部 17 个平面） */
static const uint32_t MAX_CODEPOINTS = 0x110000;

/** @brief Unicode 码点范围 → 属性标志位（用于构建 O(1) 查找表） */
extern const std::vector<std::pair<uint32_t, uint16_t>> unicode_ranges_flags;

/** @brief 空白字符码点集合 */
extern const std::unordered_set<uint32_t> unicode_set_whitespace;

/** @brief 大写码点 → 小写码点映射 */
extern const std::unordered_map<uint32_t, uint32_t> unicode_map_lowercase;

/** @brief 小写码点 → 大写码点映射 */
extern const std::unordered_map<uint32_t, uint32_t> unicode_map_uppercase;

/** @brief NFD 规范化码点范围映射表 */
extern const std::vector<range_nfd> unicode_ranges_nfd;
