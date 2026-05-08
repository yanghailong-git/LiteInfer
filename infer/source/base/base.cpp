#include "base/base.h"

#include <string>

namespace base {

// ==================== Status 类实现 ====================

Status::Status(int code, std::string err_message)
    : code_(code), message_(std::move(err_message)) {}

/**
 * @brief 用整数状态码直接赋值
 * 覆盖当前状态码，错误信息保持不变
 */
Status& Status::operator=(int code) {
  code_ = code;
  return *this;
}

/**
 * @brief 判断当前状态码是否等于指定整数值
 */
bool Status::operator==(int code) const {
  if (code_ == code) {
    return true;
  } else {
    return false;
  }
}

/**
 * @brief 判断当前状态码是否不等于指定整数值
 */
bool Status::operator!=(int code) const {
  if (code_ != code) {
    return true;
  } else {
    return false;
  }
}

/**
 * @brief 隐式转换为整数，返回当前状态码
 */
Status::operator int() const { return code_; }

/**
 * @brief 隐式转换为 bool
 * 状态码为 kSuccess（0）时返回 true，否则返回 false
 * 常用于 if (status) 或 if (!status) 的简洁判断
 */
Status::operator bool() const {
  return code_ == kSuccess;
}

int32_t Status::get_err_code() const {
  return code_;
}

const std::string& Status::get_err_msg() const { return message_; }

void Status::set_err_msg(const std::string& err_msg) { message_ = err_msg; }

// ==================== error 命名空间：状态工厂函数 ====================

namespace error {

/**
 * @brief 构造一个表示成功的 Status
 * @param err_msg 可选的成功描述信息
 */
Status Success(const std::string& err_msg) { return Status{kSuccess, err_msg}; }

/**
 * @brief 构造一个表示"函数未实现"的 Status
 * @param err_msg 可选的错误描述信息
 */
Status FunctionNotImplement(const std::string& err_msg) {
  return Status{kFunctionUnImplement, err_msg};
}

/**
 * @brief 构造一个表示"路径无效"的 Status
 * @param err_msg 可选的错误描述信息
 */
Status PathNotValid(const std::string& err_msg) {
  return Status{kPathNotValid, err_msg};
}

/**
 * @brief 构造一个表示"模型解析错误"的 Status
 * @param err_msg 可选的错误描述信息
 */
Status ModelParseError(const std::string& err_msg) {
  return Status{kModelParseError, err_msg};
}

/**
 * @brief 构造一个表示"内部错误"的 Status
 * @param err_msg 可选的错误描述信息
 */
Status InternalError(const std::string& err_msg) {
  return Status{kInternalError, err_msg};
}

/**
 * @brief 构造一个表示"参数无效"的 Status
 * @param err_msg 可选的错误描述信息
 */
Status InvalidArgument(const std::string& err_msg) {
  return Status{kInvalidArgument, err_msg};
}

/**
 * @brief 构造一个表示"键值对已存在"的 Status
 * @param err_msg 可选的错误描述信息
 */
Status KeyHasExits(const std::string& err_msg) {
  return Status{kKeyValueHasExist, err_msg};
}

}  // namespace error

/**
 * @brief Status 的输出流重载
 * 直接输出状态中的错误描述信息（message_）
 */
std::ostream& operator<<(std::ostream& os, const Status& x) {
  os << x.get_err_msg();
  return os;
}

}  // namespace base
