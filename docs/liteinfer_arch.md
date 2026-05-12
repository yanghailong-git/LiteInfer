LiteInfer 的代码模块按职责可划分为 **6 层 + 1 应用层**，依赖关系从底向上：

```
┌────────────────────────────────────────────────────────────┐
│                    6. Demo / Application                    │
│                    (main_llama.cpp)                         │
│         自回归生成循环：encode → forward → decode           │
└────────────────────────────────────────────────────────────┘
                              ▲
                              │ 调用
┌────────────────────────────────────────────────────────────┐
│                      5. Model 模型层                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │ Model (基类) │  │LLama2Model  │  │ Qwen2/3     │        │
│  │- 权重mmap   │  │- 层构建      │  │- 层构建      │        │
│  │- Tokenizer  │  │- forward()  │  │- forward()  │        │
│  │- KV Cache   │  │- init_mem() │  │- init_mem() │        │
│  │- 采样器     │  └─────────────┘  └─────────────┘        │
│  └─────────────┘                                           │
│  ┌─────────────┐  ┌─────────────┐                          │
│  │ModelConfig  │  │RawModelData │                          │
│  │- dim/hidden │  │- mmap指针   │                          │
│  │- head_num   │  │- INT8/FP32  │                          │
│  └─────────────┘  └─────────────┘                          │
└────────────────────────────────────────────────────────────┘
                              ▲
                              │ 持有 / 调用
┌────────────────────────────────────────────────────────────┐
│                   4. Op (Operator) 算子层                   │
│  ┌─────────────┐  ┌─────────────────────────────────────┐  │
│  │ Layer (基类) │  │  具体算子 (均继承 Layer)            │  │
│  │- device_type│  │  Embedding  Matmul  RMSNorm  RoPE  │  │
│  │- forward()  │  │  MHA        SwiGLU  VecAdd         │  │
│  │- set_weight │  │  Encode (SentencePiece / BPE)      │  │
│  └─────────────┘  └─────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────┘
                              ▲
                              │ 调用
┌────────────────────────────────────────────────────────────┐
│                3. Kernel 计算内核层 (Backend)               │
│  ┌─────────────────────────┐  ┌─────────────────────────┐  │
│  │      CPU Kernels        │  │      CUDA Kernels       │  │
│  │  ┌─────────────────┐    │  │  ┌─────────────────┐    │  │
│  │  │ add_kernel      │    │  │  │ add_kernel.cu   │    │  │
│  │  │ matmul_kernel   │    │  │  │ matmul_kernel.cu│    │  │
│  │  │ mha_kernel      │    │  │  │ mha_kernel.cu   │    │  │
│  │  │ rope_kernel     │    │  │  │ rope_kernel.cu  │    │  │
│  │  │ rmsnorm_kernel  │    │  │  │ rmsnorm_kernel.cu     │  │
│  │  │ swiglu_kernel   │    │  │  │ swiglu_kernel.cu      │  │
│  │  │ softmax_kernel  │    │  │  │ argmax_kernel.cu      │  │
│  │  │ emb_kernel      │    │  │  │ emb_kernel.cu   │    │  │
│  │  └─────────────────┘    │  │  └─────────────────┘    │  │
│  └─────────────────────────┘  └─────────────────────────┘  │
│       kernels_interfaces.cpp (工厂函数，按 device 分发)     │
└────────────────────────────────────────────────────────────┘
                              ▲
                              │ 操作
┌────────────────────────────────────────────────────────────┐
│                    2. Tensor 张量层                         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ Tensor                                               │   │
│  │  - shape / strides                                   │   │
│  │  - DataType (FP32 / INT32 / INT8)                    │   │
│  │  - DeviceType (CPU / CUDA)                           │   │
│  │  - Buffer (data_ptr + allocator)                     │   │
│  └─────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────┘
                              ▲
                              │ 管理 / 分配
┌────────────────────────────────────────────────────────────┐
│                  1. Base 基础设施层                         │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐  │
│  │  Allocator  │ │   Buffer    │ │   CudaConfig        │  │
│  │- CPU alloc  │ │- data_ptr   │ │- cudaStream         │  │
│  │- CUDA alloc │ │- byte_size  │ │- handle             │  │
│  │- posix_mem  │ └─────────────┘ └─────────────────────┘  │
│  └─────────────┘                                           │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────────────┐  │
│  │   Status    │ │  Unicode    │ │   Tiktoken          │  │
│  │- error code │ │- 预处理     │ │- BPE merge          │  │
│  └─────────────┘ └─────────────┘ └─────────────────────┘  │
└────────────────────────────────────────────────────────────┘
```

---

## 模块间核心交互关系

```
Demo (main_llama.cpp)
    │
    ├─► Model::encode() ───────► Op::EncodeLayer ───► Base::Unicode/Tiktoken
    │
    ├─► Model::embedding() ────► Op::EmbeddingLayer ─► Kernel::emb_kernel
    │
    ├─► Model::predict() ──────► Model::forward()
    │                              │
    │                              ├─► Op::RmsNormLayer  ──► Kernel::rmsnorm_kernel
    │                              ├─► Op::MatmulLayer    ──► Kernel::matmul_kernel
    │                              ├─► Op::RoPELayer      ──► Kernel::rope_kernel
    │                              ├─► Op::MultiHeadAttention ─► Kernel::mha_kernel
    │                              ├─► Op::SwiGLULayer    ──► Kernel::swiglu_kernel
    │                              ├─► Op::VecAddLayer    ──► Kernel::add_kernel
    │                              └─► Op::MatmulLayer(CLS) ──► Kernel::matmul_kernel
    │
    └─► Model::decode() ───────► Op::EncodeLayer ───► Base::Unicode/Tiktoken
```

---

## 关键设计特点

| 设计点 | 说明 |
|:---|:---|
| **分层解耦** | Kernel(纯计算) → Op(封装接口) → Model(组装网络) → Demo(业务逻辑) |
| **设备抽象** | 每层均持 `DeviceType`，通过 `kernels_interfaces.cpp` 工厂函数自动分发到 CPU/CUDA 实现 |
| **内存管理** | `base::Buffer` + `base::DeviceAllocator` 统一管理 CPU(`posix_memalign`) / CUDA(`cudaMalloc`) 内存 |
| **权重加载** | `RawModelData` 通过 `mmap` 映射模型文件，FP32/INT8 派生类区分量化与非量化布局 |
| **KV Cache** | 由 `Model` 基类统一管理，布局为 `[layer_num, seq_len, kv_dim]`，通过 `slice_kv_cache()` 切片写入 |