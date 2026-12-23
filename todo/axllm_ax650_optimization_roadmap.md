# `ax-llm` 推理引擎（面向 AX650 NPU 架构）性能优化全景方案与路线图

## 一、AX650 硬件特征与 `ax-llm` 真实性能边界

从通用推理引擎视角出发，任何优化特性的取舍都必须贴合 **AX650 SoC 的真实物理边界**：
1. **计算与带宽特征**：
   - **Decode（自回归吐字）高度受限于 DDR 内存带宽墙**：AX650 配备 64-bit LPDDR4x（实测有效带宽约 `22 ~ 26 GB/s`）。以 4B INT4 模型为例，每生成 1 个 token 需从 DDR 完整读取一次全部 Transformer 层权重（`~2.75 GB`）+ 大词表 `lm_head` 权重（INT8 `~0.42–0.64 GB`），NPU 算子耗时占单步耗时的 **99.5%**，C++ 调度循环仅占 **0.4%~0.5%**（在 0.5B~1.5B 超小模型上 C++ 与 Cache 系统调用占比则会升至 15%~35%）。
   - **Prefill / 批量验证具有极高的“带宽摊薄增益”**：NPU CONV EU 读 1 次权重计算 `1` 个 token 需 `~120 ms`，但读 1 次权重同时计算 `8 ~ 16` 个 token 仅需 `~130–145 ms`，计算 `128` 个 token 约 `~325 ms`。
2. **CPU 与片上异构单元特征**：
   - CPU 为 8 核 **Cortex-A55 @ 1.7GHz**（顺序执行弱核，单核标量图像处理、大词表 `std::sort`/`std::exp`、高频 `memcpy` + 内核 Cache Flush 极易成为瓶颈）；
   - 片上自带闲置的高性能专用硬件：**`AX_VDEC`（JPEG/H264/H265 硬解码）**、**`AX_IVPS`（TDP/VPP/VGP 硬件缩放、裁剪、色彩空间转换与 CMM 拷贝）**、**`AX_DMADIM`**。
3. **执行模型边界**：
   - 算子、数据类型与静态 Shape Group 由 **Pulsar2** 编译期固化在 `.axmodel` 中，通过 `AX_ENGINE` 执行；`ax-llm` 负责多模态预处理、Tokenizer、多槽位 KV/状态调度、Group 换挡、片上 CMM 缓冲编排以及后处理采样。

因此，`ax-llm` 的演进原则非常明确：**不盲目照搬 GPU/CPU 算子级重构，而是借鉴业界引擎（SGLang、vLLM、TensorRT-LLM、Qualcomm QNN/Genie、RKLLM、MNN-LLM、llama.cpp）在“CPU 减负、异构卸载、前缀缓存、一次读权重换多 Token”上的成熟机制。**

---

## 二、三大梯队优化特性详解

### 第一梯队：纯 `ax-llm` 运行时演进（无需重编 `.axmodel`，兼容存量模型包）

#### 1. 多模态图像/视频预处理并行化与硬件卸载（借鉴 DeepStream / RKLLM）
- **瓶颈现状**：当前 VLM 请求在全局推理锁内串行执行单核标量解码（`SimpleCV`/`stb_image`）、单核像素重采样（`pillow_resize_bgr_to_rgb_u8` 或 `SimpleCV::resize`）、多维嵌套循环 Patchify 及标量 FP32 归一化。处理一张 `2560×1440` 图像耗时高达 `~270 ms`（多图或视频多帧场景下耗时成倍累加至数秒）。
- **演进方向**：
  - **跨平台通用纯软加速底座**：OpenMP 多核行并行 + ARM NEON 定点/浮点 SIMD 加速重采样与归一化 + 预分配连续内存消除逐字节 `push_back` + 引入 `libjpeg-turbo` SIMD 解码；确保 AX650 / AXCL（Linux & Windows）全平台通用且数值精度可控。
  - **AX650 片上可选硬件卸载快路径**：针对标准 YUV420 JPEG / 视频流，可选启用 `AX_VDEC` + `AX_IVPS` 在 CMM 物理内存内完成毫秒级解码与缩放。
  - **锁外异步预处理流水线（Async Preprocessing Pipeline）**：在 HTTP `serve` 队列中将图像解码、缩放、Patchify 移至抢占 NPU 互斥锁之前，使下一请求的 CPU/IVPS 预处理与当前请求的 NPU Decode 完全并行重叠。

#### 2. CPU Logits 采样器快路径重构与高水位按需 KV 清零（借鉴 `llama.cpp` / `MNN-LLM` / `TRT-LLM`）
- **瓶颈现状**：
  1. `LLMPostprocess.hpp` 在开启 `top_p` 未显式传 `top_k` 时，对 `15万 ~ 26万` 全词表做 `std::sort` 与 `double` 精度 `std::exp`（每步临时分配数 MB 堆内存），在 Cortex-A55 上每 token 额外耗费 **`60 ~ 85 ms`**，直接拖慢 Decode 达 30%~50%；
  2. KV 清零虽已完成同址去重与双清消除（`~50 ms`），但仍按最大上下文容量（如 `2048/4096`）整块清零，而短请求仅写脏前 `10%~15%` 槽位。
- **演进方向**：
  - **持久化采样缓冲 + NEON Logit 阈值粗筛**：扫描 BF16→FP32 求 `max_logit` 时直接按安全对数下界（或 `std::nth_element` Top-256）筛出数十个高概率候选再排序求 `expf`，未达 `top_p` 累积阈值时自动扩容回退，数学分布等价，将采样耗时从 `60+ ms` 压至 **`< 0.5 ms`**。
  - **每层高水位（High-Water-Mark）按需清零**：对全注意力层记录上次实际写脏的最大 token 偏移 `dirty_bytes`，Reset 时仅清零并刷写 `[0, dirty_bytes)`（线性注意力层仍清全状态），将 `50 ms` 进一步压至 **`< 8 ms`**。

#### 3. AX650 片上层间 IO 物理地址直连与精确 Cache 同步（借鉴 Qualcomm QNN / 现有 AXCL 路径）
- **瓶颈现状**：`LLMImpl.hpp` 中的 `decode_io_share_*`（共享 `indices`/`mask`、层间 `output -> input` 直连、`K/V_cache_out` 直写目标槽位）目前仅对 `USE_AXCL` 开启；AX650 片上后端在 Prefill 与 Decode 期间仍逐层执行 CPU `memcpy` 与数百次内核态 `AX_SYS_MflushCache` / `MinvalidateCache`。
- **演进方向**：在 `ax_runner_ax650` 上开放 IO 缓冲重绑定（除需在 CPU 注入 DeepStack 特征的层或共享 KV 层外），消除中间层 CPU 往返拷贝与冗余 Cache 系统调用，降低 Prefill 耗时 `30 ~ 60 ms`，显著压低 0.5B~4B 模型推理时的 CPU 占用率。

#### 4. 带媒体内容哈希的多模态块级 RadixCache（借鉴 SGLang / vLLM V1）
- **瓶颈现状**：目前 VLM 因不同图像的 `<|image_pad|>` token ID 相同，在单槽位非整轮追加时一律强制 `ResetKVCache()`，既无法跨图像请求保留长 `System Prompt` 的 KV，也无法在同一帧画面的多条独立检测请求间复用图像 ViT + LLM KV。
- **演进方向**：将多模态前缀匹配键升级为 `(token_id, media_content_hash)` 并扩展多槽位块级前缀树：
  - **跨图请求**：自动保留对齐到 `prefill_token_num` 边界的纯文本 `System Prompt` KV（长系统规则每帧省 `350 ~ 700 ms`）；
  - **同图多检请求**（一帧画面连续检测多项业务规则）：直接命中 `System + Image` 完整前缀，跳过 ViT 与图像 Prefill，单问耗时缩短 60% 以上。

---

### 第二梯队：`ax-llm` + Pulsar2 微型验证 Group（如 `p8 / p16`）协同，突破 Decode 内存带宽墙

利用 NPU **“一次权重读取可同时验证 `8~16` 个 token”** 的特性，仅需在 `.axmodel` 导出时增加一个轻量级 `p8` 或 `p16` Group，即可在不增加大模型显存的前提下突破 `1 token / 次读权重` 的物理瓶颈：

#### 5. 结构化输出压缩有限状态机与“跳步解码”（Jump-Forward Decoding，借鉴 SGLang）
- **原理**：在 JSON Schema / Function Calling / 格式化告警输出场景中，约 `35%~50%` 的输出 token 是由语法唯一确定的固定模板字符串（如 `{\n  "result": "`、`",\n  "confidence": `、`",\n  "bbox": [`）。
- **收益**：引擎内置轻量 Grammar/JSON FSM，遇到确定性语法片段时不再逐 token 跑 `Group 0` Decode，而是直接拼接多个确定性 token 一次性送入 `p8/p16` Group 前向推进，**0 MB 额外模型显存、100% 精度无损、100% 格式合法**，可将结构化 JSON 生成总耗时压缩 **30% ~ 45%**。

#### 6. 零显存 Prompt / 历史后缀 N-gram 投机解码（Prompt Lookup Decoding，借鉴 vLLM）
- **原理**：无需额外加载草稿小模型（**0 MB 显存增量，且天然兼容 VLM 多模态上下文**）。CPU 利用当前 Prompt 文本及近期历史高频回复维护轻量级后缀自动机，每步以 `< 0.05 ms` 预测后续 `4 ~ 8` 个候选 token，交由主模型 `p8` Group 单次前向并行验证并回退首个不匹配位置之后的槽位。
- **收益**：在摘要、OCR 抽取、垂直行业固定话术描述、代码/JSON 修改等高重复度场景下，平均单步可接受 `2.5 ~ 4` 个 token，将有效生成吞吐拉升 **1.8x ~ 3x**。
- *(扩展：对原生自带轻量 **MTP 多词预测头** 的新一代模型如 `Qwen3.5` / `DeepSeek` 系列，可进一步配合导出原生 MTP 头 + `p2/p4` 验证组，在开放式自由生成场景稳定获得 **1.5x ~ 1.8x** 加速。)*

---

### 第三梯队：端侧模型编译与引擎协同裁剪（借鉴 Qualcomm Genie / MNN-LLM / ExecuTorch）

#### 7. 大词表 `lm_head (post)` W4A16 量化与垂直词表热裁剪（Shortlist）
- **现状**：新一代模型词表持续膨胀（`Qwen3` `152k`、`Qwen3.5` `248k`、`Gemma4` `262k`），仅 `post.axmodel`（INT8）即占用 `420 ~ 680 MB` CMM 及每步 `20 ~ 32 ms` 延迟。
- **方案**：① 推进 `post.axmodel` 支持 W4A16 Group 量化（显存与带宽耗时直接减半）；② 支持加载带 `token_id_map.bin` 的裁剪版 `post.axmodel`（针对垂直行业盒子剔除罕见多语种符号至 `32k~48k`），单步省 `15 ~ 25 ms` 且节省 `350 ~ 500 MB` CMM。

#### 8. 细粒度对数分桶 Prefill Group 与多分辨率 ViT Group（借鉴 Apple ANE / Genie）
- **Prefill 多档桶（如 `p32 + p128` 或 `p64 + p256`）**：消除 `135 tokens = 128 + 7` 尾块被迫跑满 `p128` 的空算，同时缩短 `150~240 tokens` 常规图文请求的权重读取遍数（TTFT 可再降 `150 ~ 230 ms`）。
- **ViT 多分辨率 Group（如快检小图档 + 16:9 原生比例精检档）**：在不重启进程的前提下，由引擎按请求任务类型动态选择低 token 快检档或高分辨率精检档，兼顾亚秒级快检与小目标定位精度。

---

## 三、路线图优先级与综合评估矩阵

| 优先级 | 优化特性 | 借鉴引擎 | 是否需重编 `.axmodel` | 额外 CMM 占用 | 核心收益指标 | 实现复杂度 |
| :---: | --- | --- | :---: | :---: | --- | :---: |
| **P0** | 多 Group KV 清零去重与消除双清 *(已完成)* | 自研 | 否 | 0 | **TTFT `-165 ~ -600+ ms`** | 低 |
| **P0** | 图像预处理多核 SIMD 重构 + 可选 `VDEC/IVPS` | RKLLM / DeepStream | 否 | ~0 | **VLM TTFT `-200 ~ -255 ms`**（多帧视频收益倍增） | 低~中 |
| **P0** | CPU 采样器 Logit 预筛 + 高水位按需 KV 清零 | `llama.cpp` / `MNN` | 否 | 0 | **采样 Decode `+45%`**；TTFT 再 **`-40 ms`** | 低 |
| **P1** | AX650 片上层间 IO 物理直连 + 锁外异步预处理 | QNN / AXCL 现有机制 | 否 | 0 | **小模型 Decode `+15%~30%`**；Prefill **`-30~60 ms`**；并发吞吐 **+20%** | 中 |
| **P1** | 媒体哈希多模态 RadixCache（跨图留 System / 同图多检） | SGLang / vLLM V1 | 否 | 按槽位配 | **长规则 TTFT `-350~700 ms`**；**同帧多检 `-60%`** | 中 |
| **P2** | JSON Schema 状态机 + Jump-Forward 跳步解码 | SGLang | 需加 `p8/p16` Group | `< 50 MB` | **结构化 JSON 总耗时 `-30% ~ -45%`** | 中 |
| **P2** | 零显存 N-gram 投机解码（或原生 MTP 头验证） | vLLM (`ngram`) | 需加 `p8/p16` Group | **0 MB** *(MTP ~100MB)* | **Decode 突破带宽墙 `1.5x ~ 2.5x`** | 中~高 |
| **P2** | `post` W4A16 / 词表裁剪 + 多桶 Prefill/ViT Group | MNN / ExecuTorch / Genie | 需重编模型 | **反省 `200~500 MB`** | **Decode `+10%~18%`**；尾块 TTFT **`-150~230 ms`** | 中 |
