#include <base/base.h>
#include <base/tick.h>
#include <glog/logging.h>
#include "model/llama3.h"

/**
 * @brief 自回归文本生成函数
 * @param model       已初始化的 LLaMA 模型实例
 * @param sentence    输入的 prompt（提示词），例如 "hello, I"
 * @param total_steps 最大生成 token 数量（包含 prompt 阶段）
 * @param need_output 是否将生成的文本输出到终端
 * @return 实际生成的步数（取生成步数和 total_steps 的较小值）
 */
int32_t generate(const model::LLama2Model& model, const std::string& sentence, int total_steps,
                 bool need_output = false) {
  // 1. 将输入字符串编码为 token ID 序列
  auto tokens = model.encode(sentence);
  int32_t prompt_len = tokens.size();
  LOG_IF(FATAL, tokens.empty()) << "The tokens is empty.";

  int32_t pos = 0;        // 当前位置（全局步数计数器）
  int32_t next = -1;      // 下一个 token 的预测结果（或 prompt 中的 ground truth）
  bool is_prompt = true;  // 当前是否处于 prompt 预填充阶段

  // 获取整个 prompt 的嵌入向量（Embedding），用于 prefill 阶段
  const auto& prompt_embedding = model.embedding(tokens);
  // 获取输入位置张量，用于告诉模型当前处理的是第几个位置
  tensor::Tensor pos_tensor = model.get_buffer(model::ModelBufferType::kInputPos);

  // 存储所有生成出来的 token ID（不包括原始 prompt）
  std::vector<int32_t> words;

  // 2. 自回归生成循环：最多执行 total_steps 步
  while (pos < total_steps) {
    // 设置当前位置到位置张量中
    pos_tensor.index<int32_t>(0) = pos;

    // ==================== Prefill 阶段 ====================
    // 在 prompt 长度范围内，逐个处理输入 token
    // 目的是计算并缓存 KV Cache，不实际生成新内容
    if (pos < prompt_len - 1) {
      // 根据当前位置和 prompt 嵌入，构造模型输入张量
      tensor::Tensor input = model.fill_input(pos_tensor, prompt_embedding, is_prompt);
      // 前向推理：更新 KV Cache，next 在此阶段不会被真正使用（会被覆盖）
      model.predict(input, pos_tensor, is_prompt, next);
    }
    // ==================== 生成阶段 ====================
    // prompt 处理完毕后，开始逐 token 自回归生成
    else {
      is_prompt = false;  // 切换到生成模式
      // 只取上一个预测出的 token 作为当前输入
      tokens = std::vector<int32_t>{next};
      // 获取单个 token 的嵌入向量
      const auto& token_embedding = model.embedding(tokens);
      // 构造模型输入
      tensor::Tensor input = model.fill_input(pos_tensor, token_embedding, is_prompt);
      // 前向推理：预测下一个 token，结果写入 next
      model.predict(input, pos_tensor, is_prompt, next);
    }

    // 如果预测到句尾标记（如 EOS），提前终止生成
    if (model.is_sentence_ending(next)) {
      break;
    }

    // 收集生成的 token：
    // - Prefill 阶段：next 是 prompt 中已知的下一个 token（ground truth）
    // - 生成阶段：next 是模型刚刚预测出的新 token
    if (is_prompt) {
      next = tokens.at(pos + 1);  // prompt 阶段直接取已知 token
      words.push_back(next);
    } else {
      words.push_back(next);      // 生成阶段保存模型预测结果
    }

    pos += 1;  // 步数前进
  }

  // 3. 解码并输出生成的文本
  if (need_output) {
    printf("%s ", model.decode(words).data());
    fflush(stdout);
  }
  return std::min(pos, total_steps);
}


int main(int argc, char* argv[]) {
  // 参数校验：需要模型权重路径和 tokenizer 路径
  if (argc != 3) {
    LOG(INFO) << "Usage: ./demo checkpoint path tokenizer path";
    return -1;
  }
  const char* checkpoint_path = argv[1];  // 模型权重文件，如 out/model.bin
  const char* tokenizer_path = argv[2];   // 分词器文件

  // 根据 tokenizer 文件后缀自动推断分词器类型：
  // - .json 结尾 -> BPE 分词（如 Llama3 使用的 tiktoken 格式）
  // - 其他后缀   -> SentencePiece 分词（如 Llama2 使用的 .model 文件）
  base::TokenizerType tokenizer_type = base::TokenizerType::kEncodeSpe;
  std::string token_path_str(tokenizer_path);
  if (token_path_str.size() >= 5 &&
      token_path_str.substr(token_path_str.size() - 5) == ".json") {
      tokenizer_type = base::TokenizerType::kEncodeBpe;
  }

  // 创建 LLaMA 模型实例
  model::LLama2Model model(tokenizer_type, tokenizer_path, checkpoint_path, false);

//   model::LLama2Model model(base::TokenizerType::kEncodeSpe, tokenizer_path,checkpoint_path, false);
  // model::LLama2Model model(base::TokenizerType::kEncodeBpe, tokenizer_path, checkpoint_path, false);

  // 初始化模型，加载权重到 CUDA 设备（GPU）
  auto init_status = model.init(base::DeviceType::kDeviceCUDA);
  if (!init_status) {
    LOG(FATAL) << "The model init failed, the error code is: " << init_status.get_err_code();
  }

  // 设置输入 prompt
  const std::string& sentence = "hello, I";

  // 记录开始时间，用于计算生成速度
  auto start = std::chrono::steady_clock::now();
  printf("Generating...\n");
  fflush(stdout);

  // 执行生成：最多生成 128 个 token，并输出结果
  int steps = generate(model, sentence, 128, true);

  // 计算并输出耗时和生成速度（steps/s）
  auto end = std::chrono::steady_clock::now();
  auto duration = std::chrono::duration<double>(end - start).count();
  printf("\nsteps/s:%lf\n", static_cast<double>(steps) / duration);
  fflush(stdout);
  return 0;
}
