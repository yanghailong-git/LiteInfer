/**
 * @brief 轻量级代码性能计时宏
 *
 * 提供 TICK/TOCK 一对宏，基于 C++11 std::chrono::steady_clock 实现微秒级计时。
 *
 * 使用方式：
 *   TICK(matmul);          // 在代码段开始处调用，创建 bench_matmul 时间戳
 *   ... 被计时的代码 ...
 *   TOCK(matmul);          // 在代码段结束处调用，打印 "matmul: 0.001234s"
 *
 * 注意：
 *   - TICK 和 TOCK 的宏参数必须相同（宏通过 bench_##name 关联）
 *   - 在 YCM（YouCompleteMe）静态分析环境下，TICK/TOCK 会被展开为空，
 *     避免产生"未使用变量"的警告
 */
#ifndef INFER_INCLUDE_BASE_TICK_HPP_
#define INFER_INCLUDE_BASE_TICK_HPP
#include <chrono>
#include <iostream>

#ifndef __ycm__
/** @brief 开始计时，创建一个名为 bench_x 的时间戳变量 */
#define TICK(x) auto bench_##x = std::chrono::steady_clock::now();
/** @brief 结束计时，打印 x 的耗时（秒） */
#define TOCK(x)                                                     \
  printf("%s: %lfs\n", #x,                                          \
         std::chrono::duration_cast<std::chrono::duration<double>>( \
             std::chrono::steady_clock::now() - bench_##x)          \
             .count());
#else
#define TICK(x)
#define TOCK(x)
#endif
#endif  // INFER_INCLUDE_BASE_TICK_HPP_
