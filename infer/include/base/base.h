#ifndef INFER_INCLUDE_BASE_BASE_H_
#define INFER_INCLUDE_BASE_BASE_H_
#include <glog/logging.h>
#include <cstdint>
#include <string>

/**
 * @brief 用于消除"未使用变量/参数"编译警告的宏
 * 将表达式强制转换为 void，避免编译器产生 -Wunused-parameter 等警告
 */
#define UNUSED(expr) \
  do {               \
    (void)(expr);    \
  } while (0)

namespace model {

/**
 * @brief 模型推理过程中各类缓冲区的类型标识
 * 用于在模型内部区分和管理不同的中间计算结果与缓存
 */
enum class ModelBufferType {
  kInputTokens = 0,      // 输入 token ID 序列
  kInputEmbeddings = 1,  // 输入 token 对应的嵌入向量
  kOutputRMSNorm = 2,    // RMSNorm 层的输出
  kKeyCache = 3,         // Attention 中 Key 的 KV Cache
  kValueCache = 4,       // Attention 中 Value 的 KV Cache
  kQuery = 5,            // Attention 中的 Query 向量
  kInputPos = 6,         // 当前输入位置（用于 RoPE 位置编码）
  kScoreStorage = 7,     // Attention Score 的临时存储区
  kOutputMHA = 8,        // Multi-Head Attention 的输出
  kAttnOutput = 9,       // Attention 层的最终输出
  kW1Output = 10,        // FFN 中门控分支（W1/W3）的输出
  kW2Output = 11,        // FFN 中投影分支（W2）的输出
  kW3Output = 12,        // FFN 中另一门控分支（W3）的输出
  kFFNRMSNorm = 13,      // FFN 前 RMSNorm 的输出
  kForwardOutput = 15,   // 前向传播的最终输出（设备端）
  kForwardOutputCPU = 16,// 前向传播的最终输出（CPU 端，用于读取结果）

  kSinCache = 17,        // RoPE 位置编码的正弦缓存表
  kCosCache = 18,        // RoPE 位置编码的余弦缓存表
};

}  // namespace model

namespace base {

/**
 * @brief 计算设备类型枚举
 */
enum class DeviceType : uint8_t {
  kDeviceUnknown = 0,  // 未知设备
  kDeviceCPU = 1,      // CPU（主机内存）
  kDeviceCUDA = 2,     // NVIDIA GPU（显存）
};

/**
 * @brief 张量数据类型枚举
 */
enum class DataType : uint8_t {
  kDataTypeUnknown = 0,  // 未知类型
  kDataTypeFp32 = 1,     // 32 位浮点数（float）
  kDataTypeInt8 = 2,     // 8 位有符号整数
  kDataTypeInt32 = 3,    // 32 位有符号整数
};

/**
 * @brief 模型架构类型枚举
 */
enum class ModelType : uint8_t {
  kModelTypeUnknown = 0,  // 未知模型
  kModelTypeLLama2 = 1,   // LLaMA2 / LLaMA3 系列模型
};

/**
 * @brief 获取指定数据类型占用的字节数
 * @param data_type 数据类型枚举值
 * @return 该类型单个元素的字节大小，未知类型返回 0
 */
inline size_t DataTypeSize(DataType data_type) {
  if (data_type == DataType::kDataTypeFp32) {
    return sizeof(float);
  } else if (data_type == DataType::kDataTypeInt8) {
    return sizeof(int8_t);
  } else if (data_type == DataType::kDataTypeInt32) {
    return sizeof(int32_t);
  } else {
    return 0;
  }
}

/**
 * @brief 禁止拷贝的基类
 * 继承此类的派生类将自动禁用拷贝构造函数和拷贝赋值运算符
 * 常用于单例、资源管理器等不应被复制的对象
 */
class NoCopyable {
 protected:
  NoCopyable() = default;

  ~NoCopyable() = default;

  NoCopyable(const NoCopyable&) = delete;

  NoCopyable& operator=(const NoCopyable&) = delete;
};

/**
 * @brief 状态码枚举
 * 用于表示函数执行结果的各种状态
 */
enum StatusCode : uint8_t {
  kSuccess = 0,             // 执行成功
  kFunctionUnImplement = 1, // 函数尚未实现
  kPathNotValid = 2,        // 文件路径无效
  kModelParseError = 3,     // 模型解析错误
  kInternalError = 5,       // 内部错误
  kKeyValueHasExist = 6,    // 键值对已存在
  kInvalidArgument = 7,     // 参数无效
};

/**
 * @brief 分词器类型枚举
 */
enum class TokenizerType {
  kEncodeUnknown = -1,  // 未知分词器
  kEncodeSpe = 0,       // SentencePiece 分词（如 LLaMA2）
  kEncodeBpe = 1,       // BPE 分词（如 LLaMA3 / tiktoken）
};

/**
 * @brief 状态封装类
 * 类似 gRPC / TensorFlow 中的 Status，用于封装函数执行结果：
 * - 包含错误码（code_）和错误信息（message_）
 - 支持隐式转换为 bool（成功为 true，失败为 false）
 * - 支持与整数比较、赋值等操作
 */
class Status {
 public:
  Status(int code = StatusCode::kSuccess, std::string err_message = "");

  Status(const Status& other) = default;

  Status& operator=(const Status& other) = default;

  Status& operator=(int code);

  bool operator==(int code) const;

  bool operator!=(int code) const;

  operator int() const;

  operator bool() const;

  int32_t get_err_code() const;

  const std::string& get_err_msg() const;

  void set_err_msg(const std::string& err_msg);

 private:
  int code_ = StatusCode::kSuccess;  // 状态码，默认成功
  std::string message_;              // 状态描述信息
};

namespace error {

/**
 * @brief 状态检查宏
 * 调用指定函数并检查其返回的 Status，如果失败（!status）
 * 则输出包含文件名、行号、错误码和错误信息的 FATAL 日志并终止程序
 */
#define STATUS_CHECK(call)                                                                 \
  do {                                                                                     \
    const base::Status& status = call;                                                     \
    if (!status) {                                                                         \
      const size_t buf_size = 512;                                                         \
      char buf[buf_size];                                                                  \
      snprintf(buf, buf_size - 1,                                                          \
               "Infer error\n File:%s Line:%d\n Error code:%d\n Error msg:%s\n", __FILE__, \
               __LINE__, int(status), status.get_err_msg().c_str());                       \
      LOG(FATAL) << buf;                                                                   \
    }                                                                                      \
  } while (0)

// 以下为各类预设状态码的便捷构造工厂函数

Status Success(const std::string& err_msg = "");

Status FunctionNotImplement(const std::string& err_msg = "");

Status PathNotValid(const std::string& err_msg = "");

Status ModelParseError(const std::string& err_msg = "");

Status InternalError(const std::string& err_msg = "");

Status KeyHasExits(const std::string& err_msg = "");

Status InvalidArgument(const std::string& err_msg = "");

}  // namespace error

// Status 的输出流重载，便于直接打印状态信息
std::ostream& operator<<(std::ostream& os, const Status& x);

}  // namespace base

#endif  // INFER_INCLUDE_BASE_BASE_H_
