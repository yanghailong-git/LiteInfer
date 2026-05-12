`main_qwen.cpp`（Qwen2）和 `main_qwen3.cpp`（Qwen3）的前向流程，Qwen 系列的模型架构如下：

---

## Qwen2 模型架构

Qwen2 与 LLaMA2/3 结构高度一致，属于标准的 **Decoder-only Transformer**，主要区别仅在于 **Q/K/V 投影带 bias** 和使用 **BPE (tiktoken)** 分词器。

```
输入 Token IDs
    │
    ▼
┌─────────────────┐
│ Token Embedding │  维度: [vocab_size, dim]
└─────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│              Transformer Block × N (重复)                    │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ 1. Attention RMSNorm                                  │  │
│  │    input → RMSNorm(input) → rmsnorm_output           │  │
│  └───────────────────────────────────────────────────────┘  │
│                              │                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ 2. Self-Attention (GQA + RoPE)                        │  │
│  │    ├─ Wq @ rmsnorm_output → query   (dim → dim)       │  │
│  │    ├─ Wk @ rmsnorm_output → key     (dim → kv_dim)    │  │
│  │    ├─ Wv @ rmsnorm_output → value   (dim → kv_dim)    │  │
│  │    │     (注: Wq/Wk/Wv 均带 bias)                     │  │
│  │    ├─ RoPE(query, key, pos)                           │  │
│  │    ├─ MHA/GQA: causal attention                       │  │
│  │    │    query × key_cacheᵀ → softmax → × value_cache  │  │
│  │    └─ Wo @ attn_output → attn_proj  (dim → dim)       │  │
│  └───────────────────────────────────────────────────────┘  │
│                              │                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ 3. 残差连接: input + attn_proj                        │  │
│  └───────────────────────────────────────────────────────┘  │
│                              │                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ 4. FFN RMSNorm                                        │  │
│  └───────────────────────────────────────────────────────┘  │
│                              │                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ 5. Feed-Forward Network (SwiGLU)                      │  │
│  │    ├─ W1 @ ffn_norm → gate   (dim → hidden_dim)       │  │
│  │    ├─ W3 @ ffn_norm → up     (dim → hidden_dim)       │  │
│  │    ├─ SwiGLU(gate, up) → activation                   │  │
│  │    └─ W2 @ swiglu_out → ffn_out  (hidden_dim → dim)   │  │
│  └───────────────────────────────────────────────────────┘  │
│                              │                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ 6. 残差连接: input + ffn_out                          │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│ Final RMSNorm               │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│ LM Head (CLS Matmul)        │
│ [vocab_size, dim] @ [dim]   │
└─────────────────────────────┘
    │
    ▼
 ArgmaxSampler → next_token
```

---

## Qwen3 模型架构

Qwen3 在 Qwen2 基础上做了**结构性改造**，核心变化：

| 改造点 | 说明 |
|:---|:---|
| **输入维度改为 `hidden_dim_`** | 整个模型的输入/输出流转基于 `hidden_dim_`，而非 `dim_` |
| **引入 `immediate_dim_`** | FFN 中 W1/W3 的输出维度与 W2 的输入维度分离（类似 Qwen2.5 的 `ffn_dense`） |
| **QueryNorm + KeyNorm** | 在 RoPE 之前，对 Q/K 分别做 per-head RMSNorm |
| **Wq/Wk/Wv/Wo 维度流翻转** | Wq 将 hidden_dim 投影到 dim，Wo 将 dim 投影回 hidden_dim |

### Qwen3 维度流示意

```
输入 Token IDs
    │
    ▼
┌────────────────────────────────────────────────────┐
│ Token Embedding                                    │
│ 权重: [vocab_size, hidden_dim]                     │
│ 输出: [hidden_dim]                                 │
└────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         Transformer Block × N                            │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ 1. Attention RMSNorm                                              │  │
│  │    输入/输出维度: hidden_dim                                      │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                    │                                    │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ 2. Self-Attention (GQA + RoPE + QueryNorm + KeyNorm)              │  │
│  │                                                                   │  │
│  │    ├─ Wq @ rmsnorm_out → query        [hidden_dim → dim]          │  │
│  │    ├─ QueryNorm(query)                [per-head RMSNorm]          │  │
│  │    ├─ Wk @ rmsnorm_out → key          [hidden_dim → kv_dim]       │  │
│  │    ├─ KeyNorm(key)                    [per-head RMSNorm]          │  │
│  │    ├─ Wv @ rmsnorm_out → value        [hidden_dim → kv_dim]       │  │
│  │    ├─ RoPE(query, key, pos)                                       │  │
│  │    ├─ MHA/GQA: causal attention                                   │  │
│  │    └─ Wo @ attn_output → attn_proj    [dim → hidden_dim]          │  │
│  │                                                                   │  │
│  │    (注: QueryNorm/KeyNorm 各增加 layer_num 个 RMSNorm 层)         │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                    │                                    │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ 3. 残差连接: input(hidden_dim) + attn_proj(hidden_dim)            │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                    │                                    │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ 4. FFN RMSNorm                                                    │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                    │                                    │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ 5. Feed-Forward Network (SwiGLU with immediate_dim)               │  │
│  │                                                                   │  │
│  │    ├─ W1 @ ffn_norm → gate      [hidden_dim → immediate_dim]      │  │
│  │    ├─ W3 @ ffn_norm → up        [hidden_dim → immediate_dim]      │  │
│  │    ├─ SwiGLU(gate, up) → activation                               │  │
│  │    └─ W2 @ swiglu_out → ffn_out [immediate_dim → hidden_dim]      │  │
│  │                                                                   │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                    │                                    │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ 6. 残差连接: input(hidden_dim) + ffn_out(hidden_dim)              │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────────┐
│ Final RMSNorm                                      │
│ 维度: hidden_dim                                   │
└────────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────────┐
│ LM Head (CLS Matmul)                               │
│ 权重: [vocab_size, hidden_dim]                     │
│ 输入: [hidden_dim] → 输出: [vocab_size]            │
└────────────────────────────────────────────────────┘
    │
    ▼
 ArgmaxSampler → next_token
```

---

## Qwen2 vs Qwen3 核心差异对比

| 组件 | Qwen2 | Qwen3 |
|:---|:---|:---|
| **Embedding 输出维度** | `dim_` | `hidden_dim_` |
| **Attention 输入维度** | `dim_` | `hidden_dim_` |
| **Wq 投影** | `dim → dim` | `hidden_dim → dim` |
| **Wk/Wv 投影** | `dim → kv_dim` | `hidden_dim → kv_dim` |
| **Wo 投影** | `dim → dim` | `dim → hidden_dim` |
| **FFN 中间维度** | `hidden_dim` | `immediate_dim_`（新增） |
| **W1/W3 投影** | `dim → hidden_dim` | `hidden_dim → immediate_dim` |
| **W2 投影** | `hidden_dim → dim` | `immediate_dim → hidden_dim` |
| **QueryNorm / KeyNorm** | ❌ 无 | ✅ 有（每层各一个 per-head RMSNorm） |
| **RMSNorm 总数** | `2N + 1` | `4N + 1` |
| **Tokenizer** | BPE (tiktoken) | BPE (tiktoken) |
| **Q/K/V Bias** | ✅ 有 | ✅ 有 |

---

## 代码调用链对应

| 阶段 | Qwen2 (`qwen2.cpp`) | Qwen3 (`qwen3.cpp`) |
|:---|:---|:---|
| **前向主循环** | `forward()` → 每层: `attention_rms` → `attention_qkv` → `attention_mha` → `feed_forward` → `cls_logits` | 同左 |
| **Attention RMSNorm** | `rmsnorm_layers_[layer_idx]` | `rmsnorm_layers_[layer_idx]` |
| **Q/K/V 投影** | `wq/wk/wv_layers_` (带 bias) | `wq/wk/wv_layers_` (带 bias) |
| **Q/K Norm** | 无 | `rmsnorm_layers_[2N+1 + layer_idx]` (QueryNorm)<br>`rmsnorm_layers_[3N+1 + layer_idx]` (KeyNorm) |
| **RoPE** | `rope_layer_` | `rope_layer_` |
| **MHA/GQA** | `mha_layer_` | `mha_layer_` |
| **FFN** | W1/W2/W3 + SwiGLU | W1/W2/W3 + SwiGLU（但维度流不同） |
| **Final Norm + LM Head** | `rmsnorm_layers_[2N]` + `cls_layer_` | `rmsnorm_layers_[2N]` + `cls_layer_` |