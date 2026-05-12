在demo 中，**Llama2 和 Llama3 的前向推理（`forward()` 主流程）走的是完全相同的代码**，都复用 `model::LLama2Model` 类。真正的差异体现在以下两部分：

---

## 1. RoPE 旋转位置编码内核（推理计算层面的差异）

这是前向推理中**唯一不同的算子实现**，通过条件编译 `LLAMA3_SUPPORT` 区分：

| | Llama2 | Llama3 |
|---|---|---|
| **源码文件** | `infer/source/op/kernels/cpu/rope_kernel.cpp` | 同一个文件 |
| **条件分支** | `#else`（默认分支） | `#if defined(LLAMA3_SUPPORT)` |
| **频率基数** | `base = 10000` | `base = 500000` |
| **旋转风格** | 传统 LLaMA 风格（逐相邻元素配对） | Neox 风格（按 head 对半旋转） |

**具体代码差异**：

```cpp
// Llama3 分支 (base=500000, Neox 风格)
#if defined(LLAMA3_SUPPORT)
void sin_cos_cache_calc_cpu(...) {
  float freq = 1.0f / std::pow(500000.0f, ...);  // 500000
}
void rope_kernel_cpu(...) {
  for (...) {
    // 按 head_size/2 对半配对旋转
    float v0 = vec[i + head_dim];
    float v1 = vec[i + head_dim + head_size / 2];
    ...
  }
}

// Llama2 分支 (base=10000, 传统风格)
#else
void sin_cos_cache_calc_cpu(...) {
  float freq = 1.0f / std::pow(10000.0f, ...);   // 10000
}
void rope_kernel_cpu(...) {
  for (int32_t i = 0; i < dim; i += 2) {        // 逐相邻元素配对
    float v0 = vec[i];
    float v1 = vec[i + 1];
    ...
  }
}
#endif
```

> 调用链：`LLama2Model::init()` → `sin_cos_cache_calc_cpu/cu()` 预计算缓存；`attention_qkv()` → `RoPELayer::forward()` → `rope_kernel_cpu/cu()` 应用旋转。

---

## 2. Tokenizer 编码/解码层（预处理/后处理差异）

这不是严格意义上的"前向推理"，但属于模型调用链路的一环：

| | Llama2 | Llama3 |
|---|---|---|
| **输入文件后缀** | `.model` | `.json` |
| **Tokenizer 类型** | `kEncodeSpe` | `kEncodeBpe` |
| **实现类** | `SpeEncodeLayer` (SentencePiece) | `BpeEncodeLayer` (tiktoken/BPE) |
| **代码位置** | `model.cpp:200` | `model.cpp:204` |

**调用链差异**：
- `generate()` → `model.encode(sentence)` → `SpeEncodeLayer::encode()` / `BpeEncodeLayer::encode()`
- `generate()` → `model.decode(words)` → `SpeEncodeLayer::decode()` / `BpeEncodeLayer::decode()`

---

## 总结

| 差异点 | Llama2 | Llama3 |
|---|---|---|
| **Tokenizer** | SentencePiece (`SpeEncodeLayer`) | BPE/tiktoken (`BpeEncodeLayer`) |
| **RoPE 基数** | 10000 | 500000 |
| **RoPE 旋转方式** | 传统相邻配对 | Neox 对半旋转 |
| **Attention/FFN/Norm** | 完全相同 | 完全相同 |
| **模型结构（`forward` 流程）** | 完全相同 | 完全相同 |

因此，在这个 demo 里传入 llama2 和 llama3 权重进行前向推理时，**LiteInfer 中实际走不同代码的只有 `rope_kernel`（以及 `sin_cos_cache_calc`）和 `encode_layer`**，其余所有层（RMSNorm、Matmul、MHA、SwiGLU、残差连接等）都走同一份实现。


<br><br><br>
根据 `main_llama.cpp` 及其调用的 `LLama2Model::forward()` 流程，Llama2 和 Llama3 在该代码库中的模型架构如下。两者共享同一套 `LLama2Model` 实现，主体架构完全一致，差异仅体现在 RoPE 参数和 Tokenizer。

---

## 整体架构（Decoder-Only Transformer）

```
输入 Token IDs
    │
    ▼
┌─────────────────┐
│  Token Embedding │  ← llama_layers_->embedding_layer_
└─────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Transformer Block × N                     │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  1. Attention RMSNorm                                       │ │
│  │     input → rmsnorm_layers_[layer_idx] → rmsnorm_output     │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  2. Self-Attention (支持 MHA / GQA)                          │ │
│  │     ├─ Wq @ rmsnorm_output → query                          │ │
│  │     ├─ Wk @ rmsnorm_output → key   ─┐                       │ │
│  │     ├─ Wv @ rmsnorm_output → value ─┼─→ KV Cache            │ │
│  │     │                               │    [layer, seq, kv_dim]│ │
│  │     ├─ RoPE(query, key, pos)        │                       │ │
│  │     │                               │                       │ │
│  │     ├─ MHA/GQA: query × key_cacheᵀ ─┘                       │ │
│  │     │      → scale (1/√head_size)                           │ │
│  │     │      → causal softmax (只算 [0, pos])                 │ │
│  │     │      → × value_cache → attn_output                    │ │
│  │     │                                                       │ │
│  │     └─ Wo @ attn_output → attn_output_proj                  │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  3. 残差连接                                                 │ │
│  │     input + attn_output_proj → input (原地更新)              │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  4. FFN RMSNorm                                              │ │
│  │     input → rmsnorm_layers_[layer_idx+N] → ffn_norm_output  │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  5. Feed-Forward Network (SwiGLU)                            │ │
│  │     ├─ W1 @ ffn_norm_output → gate_branch                   │ │
│  │     ├─ W3 @ ffn_norm_output → up_branch                     │ │
│  │     ├─ SwiGLU(gate_branch, up_branch) → swiglu_output       │ │
│  │     └─ W2 @ swiglu_output → ffn_output                      │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  6. 残差连接                                                 │ │
│  │     input + ffn_output → input (原地更新，作为下一层输入)    │ │
│  └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  7. Final RMSNorm                       │
│     input → rmsnorm_layers_[2N] → input │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│  8. LM Head (CLS Matmul)                │
│     input → cls_layer_ → logits         │
│     [vocab_size, dim] @ [dim]           │
└─────────────────────────────────────────┘
    │
    ▼
  ArgmaxSampler → next_token_id
```

---

## 每层细节（对应代码路径）

| 步骤 | 函数 | 核心算子 | 说明 |
|:---|:---|:---|:---|
| **Embedding** | `embedding()` | `EmbeddingLayer` | 查表获取 token 的向量表示 |
| **Attention Pre-Norm** | `attention_rms()` | `RmsNormLayer` | RMSNorm 归一化，`rmsnorm_layers_[layer_idx]` |
| **Q/K/V 投影** | `attention_qkv()` | `MatmulLayer` (Wq/Wk/Wv) | 线性投影；Wk/Wv 维度为 `kv_dim`（支持 GQA）|
| **位置编码** | `attention_qkv()` → `rope_layer_` | `RoPELayer` | 对 Q/K 应用旋转位置编码 |
| **MHA/GQA** | `attention_mha()` | `MultiHeadAttention` | query × key_cache → causal softmax → × value_cache；通过 `kv_mul = head_num / kv_head_num` 实现 GQA |
| **Output 投影** | `attention_mha()` | `MatmulLayer` (Wo) | 注意力结果映射回模型维度 |
| **残差 Add** | `feed_forward()` 开头 | `VecAddLayer` | `input + attn_output` |
| **FFN Pre-Norm** | `feed_forward()` | `RmsNormLayer` | `rmsnorm_layers_[layer_idx + N]` |
| **FFN** | `feed_forward()` | `MatmulLayer`(W1/W3) → `SwiGLULayer` → `MatmulLayer`(W2) | SwiGLU 结构：`Swish(W1·x) ⊙ (W3·x)`，再经 W2 |
| **残差 Add** | `feed_forward()` 结尾 | `VecAddLayer` | `input + ffn_output` |
| **Final Norm** | `cls_logits()` | `RmsNormLayer` | `rmsnorm_layers_[2N]` |
| **输出头** | `cls_logits()` | `MatmulLayer` (CLS) | 共享或不共享 embedding 权重，由 `is_shared_weight_` 控制 |
| **采样** | `post_processing()` | `ArgmaxSampler` | 取 logits 中概率最大的 token |

---

## Llama2 vs Llama3 的代码级差异

虽然架构图相同，但在该代码库中运行时，以下组件的实现参数不同：

| 组件 | Llama2 | Llama3 |
|:---|:---|:---|
| **Tokenizer** | SentencePiece (`SpeEncodeLayer`) | BPE / tiktoken (`BpeEncodeLayer`) |
| **RoPE 频率基数** | `base = 10000` | `base = 500000` |
| **RoPE 旋转风格** | 传统 LLaMA（逐相邻元素配对）| Neox 风格（head 对半旋转）|
| **GQA** | 7B 为 MHA；70B 为 GQA | 全系列 GQA（`kv_head_num < head_num`）|
| **模型结构** | Pre-Norm + SwiGLU + RoPE | 完全相同 |

> 代码中通过条件编译 `LLAMA3_SUPPORT` 在 `rope_kernel.cpp` 中切换 RoPE 实现，而 `forward()` 主流程、`MHA`、`SwiGLU`、`RMSNorm` 等均走同一套代码。  


<br><br><br>
Llama2 和 Llama3 的前向推理类和函数调用流程如下（两者调用链完全一致，仅在底层 **RoPE Kernel** 和 **Tokenizer** 实现不同）。

---

## 总体调用流程（时序视角）

```
main()
  │
  ▼
generate(model, sentence, total_steps, need_output)
  │
  ├─► model.encode(sentence) ───────────────────────┐
  │     └─► Model::encode()                         │
  │           └─► EncodeLayerBase::encode()         │
  │                 ├─ Llama2: SpeEncodeLayer       │
  │                 └─ Llama3: BpeEncodeLayer       │
  ├─► model.embedding(tokens)                       │
  │     └─► LLama2Model::embedding()                │
  │           └─► EmbeddingLayer::forward()         │
  │                 └─► kernel::emb_kernel          │
  ├─► model.get_buffer(kInputPos)                   │
  │
  │  ╔═══════════════════════════════════════════════╗
  │  ║           自回归生成循环 (while pos < N)       ║
  │  ╚═══════════════════════════════════════════════╝
  │           │
  │           ▼
  │  ┌──────────────────────────────────────────────┐
  │  │  model.fill_input(pos, embedding, is_prompt) │
  │  │    └─► Model::fill_input()                   │
  │  │          (prompt 取 pos 位置, decode 取 index0)│
  │  └──────────────────────────────────────────────┘
  │           │
  │           ▼
  │  ┌──────────────────────────────────────────────┐
  │  │  model.predict(input, pos_tensor, is_prompt, next) │
  │  │    └─► LLama2Model::predict()                │
  │  └──────────────────────────────────────────────┘
  │           │
  │           ▼
  │    ┌────────────────────────────────────────────┐
  │    │        LLama2Model::forward(input, pos, next) │
  │    │                                            │
  │    │  for layer_idx = 0 .. layer_num-1:         │
  │    │    ├─► attention_rms(layer_idx, input)     │
  │    │    ├─► attention_qkv(layer_idx, pos)       │
  │    │    ├─► attention_mha(layer_idx, pos)       │
  │    │    └─► feed_forward(layer_idx, input)      │
  │    │                                            │
  │    │  cls_logits(input)                         │
  │    └────────────────────────────────────────────┘
  │           │
  │           ▼
  │    ┌────────────────────────────────────────────┐
  │    │     LLama2Model::post_processing(pos, is_prompt)│
  │    │       └─► ArgmaxSampler::sample(logits)    │
  │    │             └─► kernel::argmax_kernel (CUDA)│
  │    └────────────────────────────────────────────┘
  │           │
  │           ▼
  │  model.is_sentence_ending(next)
  │  model.decode(words)
  │    └─► Model::decode()
  │          └─► EncodeLayerBase::decode()
  │
  └─► 输出文本
```

---

## 前向传播 `forward()` 内部详细展开

```
LLama2Model::forward(input, pos_tensor, next)
  │
  ├─► 【循环：每一层 Transformer Block】
  │     │
  │     ├─► attention_rms(layer_idx, input)
  │     │     └─► rmsnorm_layers_[layer_idx]
  │     │           └─► RmsNormLayer::forward(input, rmsnorm_output)
  │     │                 └─► kernel::rmsnorm_kernel
  │     │
  │     ├─► attention_qkv(layer_idx, pos_tensor)
  │     │     │
  │     │     ├─► slice_kv_cache(layer_idx, pos) ──► 从 KV Cache 切出当前位置的 key/value 张量
  │     │     │
  │     │     ├─► wq_layers_[layer_idx]
  │     │     │     └─► MatmulLayer::forward(rmsnorm_output, query)
  │     │     │           └─► kernel::matmul_kernel
  │     │     ├─► wk_layers_[layer_idx]
  │     │     │     └─► MatmulLayer::forward(rmsnorm_output, key)
  │     │     │           └─► kernel::matmul_kernel
  │     │     ├─► wv_layers_[layer_idx]
  │     │     │     └─► MatmulLayer::forward(rmsnorm_output, value)
  │     │     │           └─► kernel::matmul_kernel
  │     │     │
  │     │     └─► rope_layer_
  │     │           └─► RoPELayer::forward(query, key, pos, sin_cache, cos_cache)
  │     │                 └─► kernel::get_rope_kernel(device_type)()
  │     │                       ├─► Llama2: rope_kernel_cpu (base=10000, 传统配对)
  │     │                       └─► Llama3: rope_kernel_cpu (base=500000, Neox风格)
  │     │
  │     ├─► attention_mha(layer_idx, pos_tensor)
  │     │     │
  │     │     ├─► mha_layer_
  │     │     │     └─► MultiHeadAttention::forward(query, score, key_cache, value_cache, mha_out)
  │     │     │           └─► kernel::mha_kernel
  │     │     │                 (含 scale, causal softmax, GQA via kv_mul)
  │     │     │
  │     │     └─► wo_layers_[layer_idx]
  │     │           └─► MatmulLayer::forward(mha_out, attn_output)
  │     │                 └─► kernel::matmul_kernel
  │     │
  │     └─► feed_forward(layer_idx, input)
  │           │
  │           ├─► VecAddLayer::forward(input, attn_output, input)  // 残差1
  │           │     └─► kernel::add_kernel
  │           │
  │           ├─► rmsnorm_layers_[layer_idx + layer_num]           // FFN RMSNorm
  │           │     └─► RmsNormLayer::forward(input, ffn_norm_output)
  │           │
  │           ├─► w1_layers_[layer_idx]
  │           │     └─► MatmulLayer::forward(ffn_norm_output, w1_output)
  │           ├─► w3_layers_[layer_idx]
  │           │     └─► MatmulLayer::forward(ffn_norm_output, w3_output)
  │           │
  │           ├─► swiglu_layer_
  │           │     └─► SwiGLULayer::forward(w1_output, w3_output, w1_output)
  │           │           └─► kernel::swiglu_kernel
  │           │
  │           ├─► w2_layers_[layer_idx]
  │           │     └─► MatmulLayer::forward(w1_output, w2_output)
  │           │
  │           └─► VecAddLayer::forward(input, w2_output, input)    // 残差2
  │
  └─► cls_logits(input)
        │
        ├─► rmsnorm_layers_[2 * layer_num]                         // Final RMSNorm
        │     └─► RmsNormLayer::forward(input, input)
        │
        └─► cls_layer_
              └─► MatmulLayer::forward(input, forward_output)      // LM Head
                    └─► kernel::matmul_kernel
                          │
                          ▼
                    post_processing(pos, is_prompt)
                          └─► ArgmaxSampler::sample(logits)
                                └─► 返回 next_token_id
```

---

## 类关系与调用层级图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Demo 层                                         │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ main_llama.cpp                                                        │  │
│  │  - generate()                                                         │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Model 层                                        │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ Model (基类)                                                          │  │
│  │  - encode() / decode() / is_sentence_ending()                         │  │
│  │  - slice_kv_cache() / fill_input()                                    │  │
│  │  - get_buffer()                                                       │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                      ▲                                      │
│                                      │ 继承                                  │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ LLama2Model                                                           │  │
│  │  - predict() ──► forward() + post_processing()                        │  │
│  │  - forward()                                                          │  │
│  │    ├─ attention_rms()                                                 │  │
│  │    ├─ attention_qkv()                                                 │  │
│  │    ├─ attention_mha()                                                 │  │
│  │    ├─ feed_forward()                                                  │  │
│  │    └─ cls_logits()                                                    │  │
│  │  - embedding()                                                        │  │
│  │  - post_processing() ──► ArgmaxSampler                                │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Op 算子层                                       │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐          │
│  │Embedding │ │ Matmul   │ │RmsNorm   │ │ RoPE     │ │ MHA      │          │
│  │Layer     │ │Layer     │ │Layer     │ │Layer     │ │Layer     │          │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘          │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                                     │
│  │ SwiGLU   │ │ VecAdd   │ │ Encode   │ (SentencePiece / BPE)               │
│  │Layer     │ │Layer     │ │Layer     │                                     │
│  └──────────┘ └──────────┘ └──────────┘                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Kernel 内核层                                      │
│  ┌──────────────────────────┐  ┌──────────────────────────┐                 │
│  │      CPU Kernels         │  │      CUDA Kernels        │                 │
│  │  matmul_kernel.cpp       │  │  matmul_kernel.cu        │                 │
│  │  mha_kernel.cpp          │  │  mha_kernel.cu           │                 │
│  │  rope_kernel.cpp         │  │  rope_kernel.cu          │                 │
│  │  rmsnorm_kernel.cpp      │  │  rmsnorm_kernel.cu       │                 │
│  │  swiglu_kernel.cpp       │  │  swiglu_kernel.cu        │                 │
│  │  add_kernel.cpp          │  │  add_kernel.cu           │                 │
│  │  emb_kernel.cpp          │  │  emb_kernel.cu           │                 │
│  │  softmax_kernel.cpp      │  │  argmax_kernel.cu        │                 │
│  │  scale_kernel.cpp        │  │                          │                 │
│  │  scale_sum_kernel.cpp    │  │                          │                 │
│  └──────────────────────────┘  └──────────────────────────┘                 │
│              ▲                              ▲                               │
│              └──────────────┬───────────────┘                               │
│                             │                                               │
│                    kernels_interfaces.cpp                                    │
│                    (get_matmul_kernel / get_mha_kernel ...)                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Llama2 vs Llama3 在流程中的差异点

| 阶段 | 调用链 | Llama2 | Llama3 |
|:---|:---|:---|:---|
| **文本→Token** | `generate()` → `Model::encode()` | `SpeEncodeLayer::encode()` | `BpeEncodeLayer::encode()` |
| **Token→文本** | `generate()` → `Model::decode()` | `SpeEncodeLayer::decode()` | `BpeEncodeLayer::decode()` |
| **位置编码** | `attention_qkv()` → `RoPELayer::forward()` → `rope_kernel` | `base=10000` 传统配对 | `base=500000` Neox 对半旋转 |
| **其余所有层** | Matmul/RMSNorm/MHA/SwiGLU/Add/Embedding | **完全相同** | **完全相同** |