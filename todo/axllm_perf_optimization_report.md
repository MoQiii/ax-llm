# `ax-llm` 推理引擎性能优化成果汇报记录

> **文档说明**：本文档从 **`ax-llm` 通用多模型推理引擎**视角，持续记录各项已落地的性能优化背景、核心机制、跨模型/双后端兼容性保障及板端实测收益，供阶段性汇报使用。后续每完成一项新的优化并验证通过后，按统一章节格式追加至文末。

---

## 已落地成果总览

| 序号 | 优化项名称 | 合入提交 | 受益范围（模型与后端） | 核心实测收益（AX650 板端） | 状态 |
| :---: | --- | :---: | --- | --- | :---: |
| **01** | **多 Group KV Cache 同址去重清零与重复清零消除** | `ea06050af8a3` | 全量多 Group LLM / VLM / 混合线性注意力 (`Qwen3.5`) / 共享 KV (`Gemma4`) / Embedding；AX650 & AXCL 双后端 | 单次请求 KV 清零开销降低 **85%~86%**：<br>• `Qwen3-VL-4B`（36 层全注意力）：`367 ms → 56 ms`（**TTFT 稳定缩短 `~311 ms`**）<br>• `Qwen3.5-4B`（24 线性 + 8 全注意力）：`~192 ms → ~27 ms`（**TTFT 稳定缩短 `~165 ms`**）<br>• 输出精度与原版 **100% 逐字符一致**，0 额外显存开销 | 已合入验证 |
| **02** | **多模态视觉预处理全链路纯软并行化与 ARM NEON 加速 + TTFT 全链路计时统一** | `59f65e8` | 引擎全部 10 类 VLM（`Qwen2.5/3/3.5-VL`、`Qwen3-Omni`、`PaddleOCR-VL`、`MiniCPM-V`、`LocateAnything`、`InternVL3`、`FastVLM`、`SmolVLM2`、`Gemma4`）、单图/多图/视频帧、Base64/本地文件；AX650 & AXCL 双后端 | 单帧 2K (`2560×1440`) CPU 视觉前处理耗时降低 **53%**（`~315 ms → ~148 ms`）：<br>• `Qwen3-VL-4B`：在优化 01 基础上 TTFT 再降 **`163~171 ms`**（`1247.9 → 1085.1 ms`，累计较原版 **`1659.8 → 1085.1 ms, -34.6%`**，单帧 E2E **`1.84s → 1.26s`**）；双 2K 图 TTFT 再降 **`333.4 ms`**<br>• `Qwen3.5-4B`：在优化 01 基础上 2K 图 TTFT 再降 **`157~202 ms`**（累计较原版 **`-325~366 ms`**）<br>• 统一 `Run` / `RunPrompt` 全链路 `ttft (prepare + text)` 计时，预处理像素 **0-bit 漂移** | 已合入验证 |
| **03** | **全模型多模态图文/音文分离 Prefix Cache 与尾部 KV 定点清零** | `b2fc877` | 全部 33 类文本 LLM + 全部 VLM / Audio / Omni、混合线性注意力 (`Qwen3.5`)、共享 KV (`Gemma4`)、单槽位与多槽位 `KvSlotManager`；AX650 & AXCL 双后端 | 跨不同图片复用 System Prompt KV，同图不同问题连同图像 KV 一并复用：<br>• `Qwen3-VL-4B`（453-token 规则 + 6 张不同 2K 图）：`prefill_tokens: 453 → 197`（4 块→2 块），稳态 TTFT **`2081 ms → 1171 ms`（-910 ms，较原版 `-1220 ms`）**；同图换问题 TTFT **`2084 ms → 760 ms`（-1324 ms）**<br>• `Qwen3.5-4B`（441-token 规则 + 6 张不同 2K 图）：稳态 TTFT **`3320 ms → 1785 ms`（-1535 ms）**；同图换问题 TTFT **`3308 ms → 1103 ms`（-2205 ms）**<br>• 尾部 KV 定点清零（`~6 ms`）消除 Pulsar2 动态量化漂移，**18/18 用例 100% 逐字符一致** | 已合入验证 |
| **04** | **全词表通用 GBNF Grammar / OpenAI JSON Schema 约束采样与确定性早停** | `065065f` | 全部 33 类 `BaseTokenizer`（文本 LLM / VLM / Audio / Omni）、贪心 BF16/FP32 与随机采样 (`top_k`/`top_p`/`min_p`)、思考模型 (`<think>...</think>` 与 Gemma4 `<\|channel>`)、流式 SSE / 非流式 / CLI；AX650 & AXCL 双后端 | 彻底消除 Markdown ```` ```json ```` 围栏、闲聊前缀、字段缺失、JSON 语法损坏及 `"否"` 时编造 BBox 幻觉，首字节闭合 `}` 确定性早停立省 1 步 NPU Decode（`~144 ms`）：<br>• `Qwen3-VL-4B`（6 张客户 2K 图 + 条件 `oneOf` Schema）：严格合规率 **`0/6 → 6/6 (100%)`**，TTFT **零额外开销（`1170.6 ms`）**，复杂阳性帧 E2E **`9.78s → 7.37s`（-2.40s）**<br>• `Qwen3.5-4B`（6 张客户 2K 图 + 条件 `oneOf` Schema）：严格合规率 **`0/6 → 6/6 (100%)`**，稳态平均 E2E **`9.01s → 5.29s`（-3.72s / -41.3%）**，单帧最高 **`12.66s → 4.60s`（-63.7%）** | 已合入验证 |

---

## 优化成果 01：多 Group KV Cache 同址去重清零与重复清零消除

### 1. 问题背景与瓶颈定位

在 AX650 / AXCL 静态图 NPU 架构下，单层 Transformer `.axmodel` 内封装了多个静态形状档位（Shape Group：`grpid=0` 用于单 token Decode，`grpid=1..N` 用于不同历史长度的 Prefill 分档，常见模型包含 `11 ~ 33` 个 Group）。为节省 CMM 物理显存，引擎底层 Runner（`ax_runner_ax650` / `ax_runner_axcl`）在初始化每层时，仅按所有 Group 的最大容量分配**唯一一块** `K_cache` 和 `V_cache` 物理缓冲区，并将该层所有 Group 的输入指针指向**同一首地址**。

经板端毫秒级链路剖析，发现原引擎在 KV 清零环节存在两重全局性冗余开销：
1. **单次清零内的多 Group 同址重复写零**：`clear_all_group_kv_cache_tensors()` 与 `ResetKVCache()` 按 `gid = 0 .. ng-1` 逐个循环执行 `llm_memset`（含 CPU `memset` + AX650 内核态 `AX_SYS_MflushCache` 或 AXCL PCIe `axcl_Memset`），导致同一块物理内存被连续重复清零并刷写缓存 `11 ~ 33` 遍。
2. **单次请求内的重复“双清”**：在 HTTP `serve` 模式的常规单轮独立请求（以及 `/v1/completions`、CLI `/reset`、多槽位淘汰）路径中，请求入口判定非历史追加后先调用一次 `ResetKVCache()` 全量清零；随后经过分词或 ViT 视觉编码进入 `SetKVCache(_precompute_len=0)` 时，在未发生任何层写入的情况下又调用 `clear_all_group_kv_cache_tensors()` 重复执行第二次全量清零。
   - 在 36 层 × 11 Group 的 4B 模型上，仅上述重复清零在每次请求首字前就固定消耗 **`~368 ms`**（占短指令总耗时的 **20% 以上**）。

### 2. 引擎级优化方案设计

本次修改聚焦于引擎通用内存管理层（共涉及 `LLMImpl.hpp`、`KvSlotManager.hpp`、`LLM_init.cpp`、`LLM_decode.cpp`、`LLM_embed.cpp` 5 个文件，净增约 55 行代码），不绑定任何特定模型结构：

1. **按层内真实物理/虚拟首地址动态去重并取最大跨度**：
   - 重构 `clear_all_group_kv_cache_tensors()`，遍历单层内所有 Group 时按 `LLM_WADDR(*t)` 首地址聚合取 `max(nSize)`，对同一共享缓冲区仅执行 **1 次**最大跨度 `llm_memset`；若遇到不同 Group 独立分配地址的模型则自动保留多段分别清零。
   - 将 `ResetKVCache()` 收口统一复用该函数，并在 AX650 `LLM_init.cpp` 注册 `CmmFlushRegistry` 时按同址最大 `nSize` 注册，修复了原先末尾较小 Prefill Group 覆盖截断最大刷写跨度的隐患。
2. **建立全闭环设备 KV 全零状态机（`device_kv_all_zero_`）**：
   - 清零完成后置 `device_kv_all_zero_ = true`，拦截同一请求内后续 `SetKVCache(0)` 等连续重复清零（直接 **`0 ms`** 返回）。
   - 在所有可能改写或切换设备 KV 缓冲的入口前强制置回脏状态（`mark_device_kv_dirty()`）：包括 `Init/Deinit` 初始未刷缓存状态、全部 3 个层推理入口（`Run(embed)`、`GenerateKVCachePrefill`、`EmbedTokens`）、前缀复用同步、`Qwen3.5` 线性注意力快照恢复、以及 `KvSlotManager` 多会话槽位切换入口。

### 3. 跨模型与多场景兼容性验证

- **架构覆盖**：完整兼容常规全注意力 LLM/VLM（`Qwen2.5/3`、`Qwen3-VL`、`InternVL3`、`MiniCPM-V` 等）、混合线性注意力架构（`Qwen3.5` 循环状态层清零与快照回滚）、跨层共享 KV 与滑动窗口架构（`Gemma4`）、无状态向量模型（`Embedding`）、多会话前缀缓存（`kv_cache_slots > 1` 的 Device/Host 模式）及动态层加载（`dynamic_load_enable`）。
- **单元与内存测试**：板端 ARM64 5 项引擎单测（`vision_infer_test`、`kv_slot_select_test`、`vision_preprocess_test`、`qwen3_5_runtime_test`、`media_history_test`）全部通过；服务退出 `[cmm-sentry]` 校验 CMM 显存零泄漏。

### 4. AX650 板端实测收益对比

在 AX650 开发板上保持环境变量与输入参数严格一致（单一变量对照原版 `/usr/bin/axllm` 与优化版 `axllm`）：

#### （1）全注意力多模态模型：`Qwen3-VL-4B-Instruct`（36 层全注意力，11 Group）
- 服务端日志实测：首次清零从 `~184 ms` 降至 `~56 ms`，同请求内第二次清零（`SetKVCache(0)`）从 `~183 ms` 降至 **`0.0 ms`**，单请求纯 KV 清零固定节省 **`~311 ms`**（配合 `AXLLM_VISION_CACHE=0` 免除无效 5MB 写盘毛刺后，单帧简单判断 TTFT 从 `1659.8 ms` 降至 `1240.0 ~ 1279.0 ms`，端到端耗时从 `1.84s` 降至 **`1.41s`，提速约 23%**；复杂 87-token BBox JSON 首字延迟从 `2311.8 ms` 降至 **`1735.0 ms`**，输出逐字符 100% 一致）。

#### （2）混合线性注意力多模态模型：`Qwen3.5-4B`（24 层线性注意力 + 8 层全注意力，11 Group）
在两版均设置 `AXLLM_VISION_CACHE=0` 的严格单变量对比下，7 组跨模态、多轮追问与分支回退测试结果如下：

| 测试场景 | 原版 TTFT | 优化版 TTFT | **TTFT 净收益** | 原版 E2E | 优化版 E2E | 输出一致性核验 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1. 首次启动多模态描述（宇航员图） | `1761.52 ms` | **`1692.66 ms`** | **-68.87 ms** *(首轮单清去重)* | `5138.96 ms` | **`5076.90 ms`** | 23 tokens 逐字 100% 一致 |
| 2. 切换客户 2K 监控图单帧判断 | `2102.35 ms` | **`1938.76 ms`** | **-163.59 ms** *(去重+消双清)* | `2274.22 ms` | **`2114.36 ms`** | `'是'`（100% 一致） |
| 3. 再次切回宇航员图（检验线性层零残留） | `1831.63 ms` | **`1665.33 ms`** | **-166.30 ms** | `5163.81 ms` | **`5004.42 ms`** | 与场景 1 逐字 100% 一致 |
| 4. 多模态切换至纯文本第 1 轮（记口令） | `925.58 ms` | **`762.66 ms`** | **-162.92 ms** | `1216.45 ms` | **`1053.24 ms`** | `'已记住'`（100% 一致） |
| 5. 多轮连续追问（KV + 线性状态增量复用） | `749.78 ms` | **`748.59 ms`** | `-1.19 ms` *(无需清零)* | `3489.16 ms` | **`3485.29 ms`** | `'7392 × 2 = 14784。'`（100% 一致） |
| 6. 从第 1 轮换分支重问（回退重算路径） | `903.47 ms` | **`742.28 ms`** | **-161.18 ms** | `1195.45 ms` | **`1034.42 ms`** | 100% 一致 |
| 7. 分支回退后再切回客户 2K 监控图 | `2054.05 ms` | **`1886.25 ms`** | **-167.81 ms** | `2227.96 ms` | **`2062.88 ms`** | `'是'`（100% 一致） |

> **注**：上下文越长、Prefill Group 分档越多的模型（如 `2560 / 4096` 上下文的 20~33 Group 模型），本项优化在单次请求上节省的绝对耗时还会进一步成倍放大（可达 `600 ms ~ 1 s+`）。

---

## 优化成果 02：多模态视觉预处理全链路纯软并行化与 ARM NEON 加速

### 1. 问题背景与瓶颈定位

在完成优化成果 01（消除 KV Cache 重复清零）后，对多模态请求首字准备阶段（`ttft_prepare`）进行逐毫秒拆解发现：在 AX650 板端默认未依赖外部 OpenCV（走内置 `SimpleCV` + 自研 `Pillow` 双三次重采样）的场景下，**单张 2K（`2560×1440`）Base64 JPEG 图像的纯 CPU 前处理耗时高达 `~315 ms`**（其中 Base64 解码约 `39 ms`，JPEG 解码 + BGR/RGB 转换 + 双三次缩放 + Patchify 约 `276 ms`），甚至超过了 ViT NPU 推理本身（`165 ms`），占整个多模态准备阶段的 **59%**。

从引擎全局排查，定位出影响全部 10 类 VLM 的 5 个共性单线程/标量瓶颈：
1. **HTTP Base64 解码逐字节线性查找**：`src/main.cpp` 中 `base64_decode_bytes()` 对每个字符调用 `std::string::find()`（64 字符线性扫描）并逐字节 `push_back` 扩容。
2. **`SimpleCV` 未开启 `stb_image` 内置 ARM NEON 硬件解码**：`third_party/SimpleCV` 编译时未定义 `STBI_NEON`，导致 JPEG 整数 IDCT、2×2 色度上采样及 PNG Paeth 滤波全部退化为纯标量 C 循环；同时 `SimpleCV::imread(BGR)`、`cvtColor` 与 `resize` 均为单核标量执行。
3. **Pillow 对齐双三次插值（`pillow_resize_*`）存在大缓冲冗余与单核标量卷积**：6 类主力 VLM（`Qwen2.5/3/3.5-VL`、`Qwen3-Omni`、`PaddleOCR-VL`、`MiniCPM-V 4.6`、`LocateAnything`）依赖 22-bit 定点 Pillow 双三次插值对齐视觉特征，但原实现先分配 `14.75 MB`（2K 图）的 `src_rgbx` 临时缓冲，再用单核标量执行约 4800 万次乘加循环。
4. **Patchify 重排逐字节 `push_back` 与冗余拷贝**：`Qwen2VideoProcessor` 先拷贝整块 `patches` 缓冲，再通过 8 层嵌套循环执行 `884,736` 次单字节 `push_back` 与 9 次整数乘法寻址。
5. **浮点归一化与 `FP32 → BF16` 转换额外分配与单核串行**：`vision_module.cpp` 中浮点输入 VLM（`PaddleOCR-VL`、`Qwen3-Omni`、`Gemma4`、`InternVL3` 等）在归一化及输出转 `BF16` 时存在多余的数 MB `std::vector<float>` 临时分配、`memcpy` 与单线程循环；多帧视频解码也为单帧串行。

### 2. 引擎级优化方案设计

本次纯软优化严格遵循**不改第三方 Git 子模块（`third_party/SimpleCV` 保持零改动）、不引入外部库依赖、像素级 100% 逐比特一致（0-bit 漂移）**的约束，修改收敛在 `CMakeLists.txt`、`src/main.cpp`、`src/runner/utils/ax_cv.hpp`、`src/runner/utils/image_processor.cpp`、`src/runner/vision/vision_module.cpp` 及单测 `tools/vision_preprocess_test.cpp` 共 6 个文件：

1. **Base64 O(1) 查表与预分配解码（`src/main.cpp`）**：
   - 使用 256 项 `int8_t` 静态查找表替代 `std::string::find()`，并按输入长度预分配输出缓冲区直接写入，保留原有的空白符跳过、`' '→'+'` 容错、URL-safe（`'-'`/`'_'`）及非法字符校验语义。
2. **无侵入启用 `STBI_NEON` 与 `axcv` 多核/NEON 加速层（`CMakeLists.txt` + `ax_cv.hpp`）**：
   - 在顶层 `CMakeLists.txt` 对 `aarch64/arm64` 目标为 `simplecv` 注入 `STBI_NEON` 编译宏，零子模块改动激活 `stb_image` 的 ARM NEON 整数 IDCT、色度重采样与 PNG 滤波（全部保持整数定点逐比特等价）。
   - 新增引擎统一的自适应视觉线程调度策略 `axcv::vision_omp_threads()`（默认上限 4 核以兼顾嵌入式 Cortex-A55 内存带宽与 PCIe 多核宿主机线程屏障开销，支持 `AXLLM_VISION_THREADS` 按需覆盖；小图与嵌套并行区自动退化为单线程）。
   - 在 `axcv::imread` 与 `axcv::cvtColorBGR2RGB` 中实现 OpenMP + ARM NEON `vld3q_u8`/`vst3q_u8`（单次 16 像素 48 字节交织交换）；在 `axcv::resize` 中利用 `stbir_build_samplers_with_splits` + `stbir_resize_extended_split` 实现多线程分块缩放，与单线程 `SimpleCV::resize` 输出逐比特一致。
3. **零 `src_rgbx` 缓冲的 OpenMP + ARM NEON 22-bit 定点 Pillow 双三次核（`image_processor.cpp`）**：
   - 消除 `14.75 MB` 的 `src_rgbx` 临时缓冲，直接在源 BGR/RGB 行指针上重采样（瞬时中间内存降低约 **90%**）。
   - 利用 22-bit 定点权重累加绝对上限（`< 1.46×10⁹ < INT32_MAX`）无溢出、严格满足整数加法结合律的特性：水平卷积采用 OpenMP 行并行 + NEON `vld3_u8` 8-tap `int32x4_t` 向量乘加；垂直卷积在 16 字节对齐的连续 RGB 中间行上采用 OpenMP 行并行 + NEON `vld1q_u8` 单次处理 **16 个输出字节**（`vmlaq_s32` + `vshrq_n_s32(..., 22)` + `vqmovun_s32`/`vqmovn_u16` 饱和裁剪），与原标量 `pillow_clip8` **数学严格 0-bit 误差**。
4. **全系列 VLM Patchify 连续内存块化与多帧并行（`image_processor.cpp` + `vision_module.cpp`）**：
   - `Qwen2VideoProcessor` 移除冗余 `patches` 整块拷贝与 88 万次 `push_back`，改为预分配 + 按 `patch_size * 3`（48 字节）连续行切片 `memcpy` 与 Merge Block 并行；多帧视频输入按帧级 OpenMP 并行执行解码与缩放。
   - 同步向量化/并行化 `PaddleOCRVLImageProcessor`、`LocateAnythingImageProcessor`、`MiniCPMV46ImageProcessor`、`Gemma4ImageProcessor`，并在 `vision_module.cpp` 的 `encode_block_normalized_float` / `encode_classic_image` 中支持 OpenMP 并行直写 `in0.pVirAddr` 及并行 `fp32_to_bfloat16_rne` 输出转换，消除多余的数 MB Host 缓冲分配与二次拷贝。

### 3. 跨模型覆盖与逐比特精度验证

- **全引擎 10 类 VLM 覆盖矩阵**：
  - `Qwen2_5VL` / `Qwen3VL`（含 `Qwen3.5-VL`）/ `Qwen3Omni`：`STBI_NEON` + NEON R/B 交换 + OpenMP/NEON Pillow 双三次缩放 + 连续块 Patchify + 多帧并行（`Qwen3Omni` 额外受益于并行直写浮点归一化）。
  - `PaddleOCRVL` / `MiniCPMV46VL` / `LocateAnythingVL`：`STBI_NEON` + OpenMP/NEON Pillow 双三次缩放 + 并行 Patchify + 并行直写浮点归一化。
  - `InternVL3` / `FastVLM` / `SmolVLM2` / `Gemma4VL`：`STBI_NEON` + 多线程 `stbir` 分块 `axcv::resize` + NEON `cvtColorBGR2RGB` + 并行 NCHW/浮点归一化。
- **逐比特一致性单测（x86_64 本机 + AX650 ARM64 板端双平台验证）**：
  - 扩展 `tools/vision_preprocess_test.cpp`，将原版单线程标量 `RGBX` Pillow 双三次实现与参考 Patchifier 内嵌为基准，在 `64×64`、`2560×1440 → 384×384`、非对齐奇素数尺寸 `517×349 → 225×195`（覆盖全部 NEON 尾部标量分支）、3 帧视频序列，以及 `PaddleOCRVL`、`LocateAnything`、`MiniCPMV46`、`Gemma4`、`axcv::resize`、`axcv::cvtColorBGR2RGB` 上逐字节比对：在本机 `x86_64` 与 AX650 `Cortex-A55`（4 线程与单线程）上均实现 **100% 字节级完全一致（0-bit 差异）**。

### 4. AX650 板端实测收益对比

在 AX650 开发板上固定 `AXLLM_VISION_CACHE=0`，对**优化 01 基线版（`ea06050af8a3`）**与**优化 01+02 版**进行同机连续 A/B 实测：

#### （1）`Qwen3-VL-4B-Instruct`（客户 6 张 `2560×1440` Base64 JPEG + 复杂 BBox 检测 + 双 2K 图并发）

- **子阶段耗时拆解（服务端毫秒级日志对比）**：
  - HTTP Base64 解码（单张 `~456 KB` / 双张 `~912 KB`）：单张从 `39 ms → 14 ms`（**提速 2.8×**），双张从 `75 ms → 27 ms`。
  - CPU 图像解码 + Pillow 双三次缩放 + Patchify（单张 2K 图）：从 `~276 ms → ~134 ms`（**提速 2.06×，单帧净省 `~142 ms`**）。
  - 多模态首字准备总耗时（`ttft_prepare`，含 KV 清零 + CPU 前处理 + ViT NPU）：单张 2K 图从 `533.88 ms → 372.33 ms`（**-161.55 ms / -30.3%**）；双张 2K 图从 `1022.00 ms → 688.74 ms`（**-333.26 ms / -32.6%**）。

| 测试用例 | 原版 `/usr/bin/axllm` | 优化 01 (`ea06050`) | **优化 01 + 02** | **本项净收益 (vs 优化 01)** | **累计净收益 (vs 原版)** | 输出一致性 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 首帧 2K 简单判断 (`simple_0`) TTFT | `1659.8 ms` | `1286.60 ms` | **`1115.16 ms`** | **-171.44 ms** | **-544.6 ms (-32.8%)** | `'是'`（100% 一致） |
| 稳态 5 帧 2K 简单判断均值 TTFT | `~1659.8 ms` | `1247.93 ms` | **`1085.07 ms`** | **-162.86 ms** | **-574.7 ms (-34.6%)** | 5 帧全部 100% 一致 |
| 稳态 5 帧 2K 简单判断均值 E2E | `~1840.0 ms` | `1424.28 ms` | **`1259.41 ms`** | **-164.87 ms** | **-580.6 ms (-31.6%)** | **`1.84s → 1.26s`** |
| 2K 复杂人员/手机 BBox JSON TTFT | `2311.8 ms`* | `1278.25 ms` | **`1115.98 ms`** | **-162.26 ms** | **TTFT 缩短过半** | 218 字符 BBox 坐标逐字 100% 一致 |
| 单请求双张 2K 监控图 TTFT | — | `2139.43 ms` | **`1806.02 ms`** | **-333.40 ms** | — | `'是'`（100% 一致） |

> *注：复杂 BBox 原版 `2311.8 ms` 含客户较长提示词场景；同提示词同环境对比以“优化 01 vs 优化 01+02”列为准，输出 JSON（如 `{"label": "人员", "bbox_2d": [550, 359, 605, 642]}` 等全部坐标数字）逐字符 100% 一致；服务退出 `[cmm-sentry]` 校验 CMM 显存零泄漏（`9971 MB → 9971 MB`）。*

#### （2）`Qwen3.5-4B`（24 线性 + 8 全注意力，PNG + 2K JPEG + 多轮文本 + 分支回退 7 组全套回归）

| 测试场景 | 原版 TTFT | 优化 01 TTFT | **优化 01 + 02 TTFT** | **本项净收益 (vs 优化 01)** | **累计净收益 (vs 原版)** | 输出一致性核验 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1. 首次启动多模态描述（宇航员 PNG） | `1761.52 ms` | `1692.66 ms` | **`1622.74 ms`** | **-69.92 ms** | **-138.79 ms** | 23 tokens 逐字 100% 一致 |
| 2. 切换客户 2K 监控图 JPEG 判断 | `2102.35 ms` | `1938.76 ms` | **`1736.50 ms`** | **-202.26 ms** | **-365.85 ms** | `'是'`（100% 一致） |
| 3. 再次切回宇航员 PNG | `1831.63 ms` | `1665.33 ms` | **`1625.01 ms`** | **-40.32 ms** | **-206.62 ms** | 与场景 1 逐字 100% 一致 |
| 4~6. 纯文本首轮 / 多轮追问 / 分支回退 | `925.6 / 749.8 / 903.5 ms` | `762.7 / 748.6 / 742.3 ms` | **`745.1 / 725.9 / 746.4 ms`** | 纯文本不受负面影响 | 首轮/回退累计 **-157~180 ms** | 3 组逐字 100% 一致 |
| 7. 分支回退后再切回客户 2K 监控图 | `2054.05 ms` | `1886.25 ms` | **`1729.17 ms`** | **-157.08 ms** | **-324.89 ms** | `'是'`（100% 一致） |

---

## 优化成果 03：全模型多模态图文/音文分离 Prefix Cache 与尾部 KV 定点清零

### 1. 问题背景与瓶颈定位

在智能视频监控、OCR 审单、工业质检等高频边缘多模态场景中，每次请求往往携带**完全固定的长段业务规则 System Prompt**（例如 `250 ~ 800+` tokens），仅每帧图像和末尾简短提问发生变化；或围绕同一张高清图连续发起多道不同维度的结构化提问。

经全局排查原 `ax-llm` 引擎的 KV 复用链路，发现两处核心瓶颈与精度隐患：
1. **多模态非追加请求无法安全复用前缀 KV**：原引擎对 VLM 请求仅依赖粗粒度历史快照或纯 `token_ids` 相等匹配。由于所有图片的视觉占位符在词表中共享相同的 `<|image_pad|>` token ID（且 HTTP Base64 每次写入不同临时文件路径 `/tmp/axllm_img_xxxx`），若直接按 token ID 复用会导致“张冠李戴”复用旧图视觉特征；而遇到非追加请求直接全量清零又会导致固定 System Prompt 在每一帧都被重复分块 Prefill（例如 453 tokens 需跑 4 个 128-token Prefill Chunk，耗时 `~1540 ms`）。
2. **Pulsar2 NPU 静态图动态量化对残留尾部 KV 敏感**：在 AX650 上回退复用前缀 `keep`（如前 `256` 个纯文本 System Prompt token）时，若上一轮曾写入 `[256, 490)` 区间的旧 KV 行且未擦除，尽管因果掩码（`-65536`）在注意力权重阶段屏蔽了 `>= keep` 的列，Pulsar2 NPU 算子在对整块静态 `K_cache` / `V_cache` 张量做动态量化缩放因子统计时仍会扫过整张缓冲，造成 1~2 ULP 的数值扰动（实测曾导致 BBox 坐标出现 `579 → 575` 的细微偏移）。

### 2. 引擎级优化方案设计

本次设计完全立足于多模型通用引擎层（新增 `src/runner/MultimodalPrefixCache.hpp` 与 `tools/mm_prefix_cache_test.cpp`，联动修改 `KvSlotTypes.hpp`、`KvSlotSelect.hpp`、`LLMImpl.hpp`、`LLM_decode.cpp`、`kv_slot_select_test.cpp`），天然覆盖文本 LLM、VLM、Audio 及 Omni 全架构：

1. **逐 Token 多模态全特征签名（`build_token_media_hashes`）**：
   - 纯文本位置签名为 `0`；凡落入媒体注入区间（`pos2vision[pos] >= 0`，涵盖图像、视频、音频嵌入），将该连续媒体 Span 的全部 `vision_embed` 字节、`DeepStack` 多层视觉特征及 `3D mRoPE` 空间/时间坐标统一混入 `64-bit FNV-1a` Span 指纹。
   - 前缀匹配函数 `media_safe_common_prefix_len()` 同时比对 `token_id` 与逐位置媒体签名：
     - **同 System Prompt + 不同图片**：严格在首个媒体 token 处截断，按 `prefill_token_num` 分块对齐（或对 `Qwen3.5` 线性注意力层自动回滚至最近的 `LinearStateSnapshot` 快照边界）100% 复用前置纯文本 KV，绝不跨图污染。
     - **同 System Prompt + 完全相同的图片 + 不同末尾提问**：媒体 Span 指纹完全一致，连同 System Prompt 与整段 ViT 视觉嵌入在 LLM 内的 KV 一并直接复用，仅需 Prefill 末尾新增提问的十几个 token。
2. **基于文件字节内容的媒体历史校验与多槽位前缀路由**：
   - 对 HTTP Base64 生成的临时媒体文件按实际字节内容计算指纹（`prior_history_media_matches`），消除随机临时文件名导致的多轮误判。
   - 扩展 `KvSlotManager`（`kv_cache_slots > 1`）的 `select_kv_slot_by_history`，支持在多会话并发下按图片前公共文本前缀自动路由命中对应 KV 槽位。
3. **尾部脏 KV 区间定点清零（`clear_kv_cache_tail_range`）**：
   - 在所有前缀截断/回退分支（常规全注意力 Chunk 对齐复用、`Qwen3.5` 线性快照恢复复用、同请求重问回退）中，精准将全注意力层 `[keep, dirty_end)` 区间内的残留 KV 行清零并刷写 CMM Cache（单次仅需 **`~6 ms`**，远低于全量清零的 `56 ms`），彻底消除 Pulsar2 动态量化缩放因子受旧尾部数据干扰的问题。

### 3. 跨模型与逐字符一致性验证

- **单测覆盖**：新增 `mm_prefix_cache_test`（7 项断言覆盖跨图截断、同图复用、`DeepStack` 差异拦截、`3D mRoPE` 坐标差异拦截、图文/纯文交叉隔离、Base64 临时文件同内容识别与篡改拒绝）及 `kv_slot_select_test`（12 项多槽位路由断言），在 `x86_64` 与 AX650 `ARM64` 上全部通过。
- **双模型 18 组严苛逐字符一致性核验**：在 AX650 板端对 `Qwen3-VL-4B-Instruct`（36 层全注意力）与 `Qwen3.5-4B`（24 层线性注意力 + 8 层全注意力）分别执行“每帧强制冷启动清零基准”与“连续开启 Prefix Cache”对照（含 6 张客户 2K 图切换、同图换问题、无 System Prompt 切换、纯文本切换），**双模型共 18/18 组输出（含全部 BBox 像素坐标数字）与冷启动基准 100.000% 逐字符完全一致**。

### 4. AX650 板端实测收益对比

以客户真实 453-token 手机违规检测规则（置于 `system` 角色）+ 6 张 `2560×1440` Base64 监控图连续推理实测：

| 模型架构 | 测试场景 | 优化 01 TTFT | 优化 01+02 冷算 TTFT | **优化 01+02+03 (Prefix Cache) TTFT** | **本项净省 (vs 冷算)** | **累计净省 (vs 优化 01)** | Prefill Token 变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen3-VL-4B-Instruct`**<br>*(36 层全注意力)* | 固定 System 规则 + **连续切换不同 2K 图**（稳态均值） | `2081.0 ms` | `1973.4 ms` | **`1171.2 ms`** | **-802.2 ms (-40.6%)** | **-909.8 ms** *(较原版 `/usr/bin/axllm` **-1220 ms**)* | `453 → 197`<br>*(4 块 → 2 块)* |
| **`Qwen3-VL-4B-Instruct`** | 固定 System 规则 + **同一张 2K 图换新问题** | `~2190 ms` | `2083.97 ms` | **`759.65 ms`** | **-1324.32 ms (-63.5%)** | **-1430+ ms** | `442 → 58`<br>*(复用 384 tok 图+文)* |
| **`Qwen3.5-4B`**<br>*(24 线性 + 8 全注意力)* | 固定 System 规则 + **连续切换不同 2K 图**（稳态均值） | `3320.0 ms` | `3185.2 ms` | **`1785.0 ms`** | **-1400.2 ms (-44.0%)** | **-1535.0 ms (-46.2%)** | `441 → 185`<br>*(线性快照+KV 复用)* |
| **`Qwen3.5-4B`** | 固定 System 规则 + **同一张 2K 图换新问题** | `~3470 ms` | `3308.34 ms` | **`1103.28 ms`** | **-2205.06 ms (-66.7%)** | **-2360+ ms** | `431 → 47`<br>*(复用 384 tok 图+文)* |

---

## 优化成果 04：全词表通用 GBNF Grammar / OpenAI JSON Schema 约束采样与确定性早停

### 1. 问题背景与瓶颈定位

在客户边缘盒子结构化告警任务中，解码阶段（Decode，4B 模型每生成一个 token 约耗时 `135 ~ 148 ms`）暴露出两大痛点：
1. **冗余包装与废话拖慢端到端（E2E）耗时**：无语法约束时，模型常输出 ```` ```json\n{\n  ...\n}\n``` ```` Markdown 围栏、多行缩进空格，甚至在 JSON 前后附加自然语言解释（例如 `Qwen3.5-4B` 在图 2 上先输出 *“虽然画面中确实有一个人，但他/她没有使用手机。\n\n```json...”* 共 75 tokens，单帧耗时高达 **`12.66s`**；`Qwen3-VL-4B` 在阳性图 4 上输出 Markdown 围栏耗时 **`9.78s`**）。
2. **结构化字段违规与条件幻觉导致业务解析失败**：在客户 6 张 2K 图测试中，无约束模式下 `Qwen3-VL-4B` 在 5 张阴性图上全部漏掉了必填的 `"bbox": []` 字段（严格 Schema 合格率 **`0/6`**）；`Qwen3.5-4B` 则在 `"result": "否"` 时强行编造 `[0, 0, 1000, 1000]` 或 `[694, 760, 768, 999]` 假框，甚至偶发 `[[585, 513, 667, 898}}` 括号错配导致 `json.loads` 直接抛异常（严格 Schema 合格率同样为 **`0/6`**）。

### 2. 引擎级优化方案设计

从通用推理引擎角度出发，零外部库依赖实现了覆盖全部 33 类 `BaseTokenizer` 的字节级下推自动机（PDA）语法约束解码器（新增 `src/runner/GrammarSampler.hpp` 与 `tools/grammar_sampler_test.cpp`，联动 `LLMPostprocess.hpp`、`LLMImpl.hpp`、`LLM_decode.cpp`、`KvSlotTypes.hpp`、`LLM.hpp/cpp`、`main.cpp`）：

1. **全词表通用字节映射表（`VocabByteTable`）与 32 路编译缓存**：
   - 仅依赖 `BaseTokenizer::decode(id)` 与 `is_stop(id)` 懒加载构建词表字节序列（兼容 BPE、Byte-level BPE、SentencePiece、TikToken 等全部 33 类分词器），自动屏蔽零字节非停止控制符避免死循环；`LLMImpl` 内置 32 项已编译语法缓存，重复 Schema 请求编译开销为 **`0.0 ms`**。
2. **GBNF 编译器与 OpenAI JSON Schema → GBNF 转换器（`JsonSchemaToGbnf`）**：
   - 完整支持 OpenAI 标准 `response_format`（`text` / `json_object` / `json_schema`）、vLLM 兼容字段 `guided_json` / `guided_grammar` / `grammar`，以及 CLI `axllm run` 交互指令 `/json`、`/schema {...}`、`/grammar off`。
   - 支持对象 `properties`、`required` 与可选字段组合、`propertyOrdering` / `required` 因果键序自动还原（解决 `nlohmann::json` 字典序重排把 `bbox` 排在 `result` 前的问题）、`const`、`enum`、`minLength`/`maxLength`、数组 `items`/`prefixItems`/`minItems`/`maxItems`、条件分支 `oneOf`/`anyOf`/`allOf`、多类型联合 `["integer", "null"]`、`$defs`/`$ref` 引用、紧凑/多行缩进格式兼容及右递归 O(1) 栈深 `int64`/`float64` 位数保护。
3. **三级零开销 Logits 掩码采样（`LLMPostprocess.hpp`）**：
   - **贪心快速路径**：先取原始 BF16/FP32 全局 `argmax`，当模型首选 token 已符合语法（占结构化生成 >90% 步数）时仅需 **1 次** `AcceptsToken` 校验，CPU 开销 **`< 0.02 ms/token`**；若首选违规（如 ```` ```json ````），先扫 Top-64 高概率候选，未命中再回退全词表扫描。
   - **随机采样路径**：完整兼容 `temperature`、`top_k`、`top_p`、`min_p`、重复惩罚与 `seed`，按降序惰性过滤非法 token，仅在合法分布上做 Softmax 采样。
4. **思考模型透传门控与真实模板探测（`PromptOpensThinkingBlock`）**：
   - 通过 `BaseTokenizer::apply_chat_template` 动态探测当前请求模板是否真正打开了未闭合的 `<think>` 块（兼容 `Qwen3`、`Qwen3.5`、`GLM5`、`Kimi`、`SmolLM3`、`MiniCPM5` 及 `Gemma4` `<|channel>thought...<channel|>`）：思考段内放行自由推理并阻止提前 EOS，一旦闭合 `</think>` 或 `<channel|>` 立即无缝激活严格语法状态机；同时修复了非思考 Instruct 模型被传入 `enable_thinking: true` 时 `content` 被误归入 `reasoning_content` 的问题。
5. **根节点闭合确定性早停与未提交尾 Token KV 续接（`uncommitted_generated_tail_ids_`）**：
   - 当根 JSON 右花括号 `}` 被采样且语法栈到达唯一终态（`is_complete_and_terminal()`）时，**立即结束本轮生成**，无需为等待 `<|im_end|>` 额外空跑一整轮 36 层 NPU Decode（每次请求固定再省 **`~144 ms`**）。
   - 同时将尚未送入 NPU 计算 KV 的末尾闭合 token 记录于 `uncommitted_generated_tail_ids_`，在多轮对话下一轮追问时自动拼入增量 Prefill 队列，并由 `cached_im_chat_assistant_prompt()` 动态补齐模型专属生成后缀，保证全注意力与 `Qwen3.5` 线性注意力多轮状态 100% 连续无损。

### 3. 跨模型与全场景验证

- **单测验证**：`grammar_sampler_test` 共 **40 项断言**（涵盖 `json_object`、条件 `oneOf` Schema 因果约束、可选字段与 `$ref`、多行缩进 `\n}` 与 20 位整数越界拦截、`Qwen3/3.5` `<think>...</think>\n\n` 与 `Gemma4` `<|channel>` 门控、BF16 贪心与随机采样联动、确定性终态早停），在 `x86_64` 与 AX650 `ARM64` 上全部通过。
- **板端全链路功能矩阵验证**：在 `Qwen3-VL-4B-Instruct` 与 `Qwen3.5-4B` 双模型上，非流式、SSE 流式（`stream: true`）、早停后多轮 `json_object` 追问、随机采样 `guided_grammar`、`Qwen3.5-4B` 完整 942 字符英文思考链 + `json_schema` 输出、以及原有 7 组无约束回归套件（`verify_qwen35.py`）全部 100% 通过；`[cmm-sentry]` 显存零泄漏（`9971 MB → 9971 MB`）。

### 4. AX650 板端实测收益对比（Prefix Cache + 条件 `oneOf` JSON Schema 联调）

针对客户 6 张 `2560×1440` 监控图与手机检测规则，使用条件 `oneOf` JSON Schema（强制 `"result": "是"` 时 `"bbox"` 必为 4 个整数，`"result": "否"` 时 `"bbox"` 必为空数组 `[]`，`"description"` 不超 10 字）：

| 模型 | 对比维度 | 无语法约束（仅开启 Prefix Cache） | **开启 `json_schema` (`oneOf`) + Prefix Cache** | 核心改善效果 |
| --- | --- | :---: | :---: | --- |
| **`Qwen3-VL-4B-Instruct`** | 严格 Schema 合格率 | `0 / 6` *(5 帧漏 `bbox` 字段，1 帧套 ```` ```json ````)* | **`6 / 6 (100%)`** | 100% 纯净合法 JSON，零后处理正则清洗 |
| **`Qwen3-VL-4B-Instruct`** | 稳态平均 TTFT | `1172.42 ms` | **`1170.64 ms`** | **TTFT 零额外损耗**（较原版 `~2390 ms` 缩短 **51%**） |
| **`Qwen3-VL-4B-Instruct`** | 复杂阳性帧 (`a1733bdf`) E2E | `9776.66 ms` *(61 tokens，含围栏缩进)* | **`7373.92 ms`** *(45 tokens，紧凑早停)* | **单帧端到端缩短 `-2402.74 ms (-24.6%)`** |
| **`Qwen3.5-4B`** | 严格 Schema 合格率 | `0 / 6` *(套围栏、夹带散文、`"否"` 编造 `[0,0,1000,1000]`)* | **`6 / 6 (100%)`** | 彻底根治 `"否"` 时的假框幻觉与围栏废话 |
| **`Qwen3.5-4B`** | 稳态 5 帧平均 E2E | `9009.90 ms` *(33~75 tokens)* | **`5288.76 ms`** *(20~38 tokens)* | **稳态端到端平均缩短 `-3721.14 ms (-41.3%)`** |
| **`Qwen3.5-4B`** | 最差复杂帧 (`1422ef7b`) E2E | `12656.58 ms` *(75 tokens)* | **`4598.79 ms`** *(20 tokens)* | **最慢帧端到端从 `12.66s` 降至 `4.60s (-63.7%)`** |

---

## 附录：15 款主线异构模型（+ 1 款 Jina LoRA 定制分支包）× 双硬件后端（Box 片上 `BUILD_AX650` + 算力卡 `BUILD_AXCL V3.17.0`）扩展验证汇总

在完成上述 4 项引擎级优化后，进一步在 **Box 形态 AX650** 与 **PCIe 算力卡形态 AX650N (`AXCL V3.17.0`)** 上完成了总计 **15 款主线异构模型**（涵盖全注意力、线性+全局混合注意力、滑动窗口+跨层 shared-KV、超多 Group `16K` 长上下文、多模态文/图/音/视、`1024×1024` 高清 FastVLM、零样本 `<box>` 视觉检测 Grounding、多语种机器翻译、专业 OCR、多模态 Embedding，分词器覆盖 BPE / Tiktoken / SentencePiece，词表跨度 `49k ~ 262k`）+ **1 款 `jina-embeddings-v5-omni-nano` 定制分支包完整性核验**及 8 线程并发/动态加载压测验证，全部 100% 通过且双端 CMM 显存零泄漏：

| 硬件后端 | 代表模型 | 架构 / 场景特征 | Prefix Cache 冷启动 TTFT | **Prefix Cache 热命中 TTFT** | **TTFT 降幅** | JSON Schema / 专项结果 |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **Box `BUILD_AX650`** | **`MiniCPM5-1B-C256-P12K-CTX16K`** | `49` Prefill Groups (`C256`, `16K` 上下文，`3,325` tok 长文档) | `6398.9 ms` | **`958.7 ms`** | **-85.0% (6.67×)** | 24 层 `16K` 多 Group 去重清零仅 **`67 ms`**；`Think ON/OFF` + Schema 全过 |
| **Box `BUILD_AX650`** | **`gemma-4-E2B-it-GPTQ-INT4`** | 35 层（28 滑窗 + 7 全局 + 20 shared-KV），262k SentencePiece，文/图/音/视全模态 | `2920.9 ms` | **`1270.2 ms`** | **-56.5%** | 文本/`<\|think\|>`/图像/5s 音频/32 帧视频 + `json_schema` **8/8 通过** |
| **Box `BUILD_AX650`** | **`InternVL3_5-2B_GPTQ_INT4`** | NCHW float 视觉编码 + `<IMG_CONTEXT>` 图文 VLM | `3248.5 ms` | **`2433.3 ms`** *(跨图)*<br>**`1399.1 ms`** *(同图多轮)* | **-25.1%** *(跨图)*<br>**-56.9%** *(同图)* | 条件 `oneOf` JSON Schema、`guided_grammar`、SSE 中文流式全过 |
| **Box `BUILD_AX650`** | **`FastVLM-1.5B-GPTQ-Int4`** | `1024×1024` 高清 ViT + 用户文本前置 `FastVLMTokenizer` | `896.3 ms` | **`792.5 ms`** *(跨图)*<br>**`638.1 ms`** *(同图多轮)* | **-11.6%** *(跨图)*<br>**-28.8%** *(同图)* | 较原版首帧 **`-29.5%`**、跨图 **`-26.4%`**；`json_schema` 与早停多轮 GBNF 全过 |
| **Box `BUILD_AX650`** | **`LocateAnything-3B`** | `560×560` 零样本检测 VLM + `152,681` 词表（含 `1038` 个 `<0>..<1000>` 坐标 token） | `2573.8 ms` | **`2373.3 ms`** *(跨图)*<br>**`1630.9 ms`** *(同图换类别)* | **-7.8%** *(跨图)*<br>**-36.6%** *(同图换类)* | 客户 2K 图零样本检出手机框；自定义 GBNF 直接约束原生 `<box>` 特殊坐标 token 通过 |
| **Box `BUILD_AX650`** | **`HY-MT1.5-1.8B_GPTQ_INT4`** | 32 层混元翻译 + **Tiktoken (`430 1`) 120k 词表** + 单句重置模式 | `184.5 ms` *(较原版 `331.2 ms`)* | *(单句强制重置模式)* | **较原版 -44.3%** | 中/英/日互译 100% 确定性一致；Tiktoken 词表 `json_schema` 与 GBNF 100% 合规 |
| **Box `BUILD_AX650`** | **`PaddleOCR-VL-1.5`** | `756×588` float patch OCR + SentencePiece `101316→103424` 对齐词表 | `2161.1 ms` | *(单图强制重置模式)* | — | 双次确定性 100% 一致；对齐词表越界修复后 `json_schema` 100% 合规 |
| **Card `BUILD_AXCL`** | **`Qwen3-4B`** *(PCIe 算力卡)* | 36 层纯文本思考模型（`AXCL V3.17.0`） | `1903.0 ms` | **`626.7 ms`** | **-67.1%** | `Think ON` (`530` 字符思考链) / `No-Think` + `json_schema`、早停多轮全过 |
| **Card `BUILD_AXCL`** | **`MiniCPM-V-4.6` (`C256`, `CTX8K`)** | PCIe 卡端混合线性+全局注意力 VLM（248k 词表） | `1373.6 ms` | **`675.1 ms`** | **-50.9%** | 线性快照跨图回滚冷/热 100% 一致；248k 词表 `json_schema` 通过 |
| **Card `BUILD_AXCL`** | **`SmolVLM2-500M` (3 槽 Device KV)** | PCIe 卡端 `kv_cache_slots=3` 三会话零拷贝切换 + `golden_runner` | `1182.8 ms` | **`389.2 ms`** *(3 槽命中)* | **-67.1%** | `golden_runner` 5 轮输出与卡端 KV 指纹 100% 匹配；跨图/同图 Schema 全过 |
| **双端 `AX650` & `AXCL`** | **`Qwen3-VL-Embedding-2B`** | 2048 维文本批量 + 2K 图文多模态向量 | — | — | — | 双端语义区分正常，双次推理余弦确定性均达 **`1.00000000`** |

详细逐模型测试数据、并发压测结果及跨架构边界修复记录见同目录 `axllm_multi_model_verification_report.md`。

### 原版基底 (`c4cb2e2`) vs 新版 (`11c7da4`) 客户端真实 Wall-Clock 同口径 A/B 实测简表

采用统一客户端 SSE 流式 `time.perf_counter()` Wall-Clock 脚本对改动前原版 `c4cb2e2` 与新版 `11c7da4` 进行双二进制对比：**全部 17 组跨版本对比输出文本（42 条请求）/ `golden_runner` 5 轮实时 KV 哈希 / 2048 维 Embedding 向量（`max_abs_diff = 0.00e+00`）100% 零误差一致**：

| 平台 | 模型 | 原版 `c4cb2e2` 首帧冷算 | **新版 `11c7da4` 首帧冷算** | 原版 `c4cb2e2` 连续帧稳态 | **新版 `11c7da4` 连续帧稳态** | 跨版本精度一致性 |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Box `AX650`** | **`Qwen3-VL-4B-Instruct`** *(2K 图)* | `2608.6 ms` | **`2270.3 ms (-13.0%)`** | `2429.8 ms` *(E2E 6318.6ms)* | **`1194.8 ms (-50.8%)`** *(E2E 4914.2ms)* | **100% 逐字一致** |
| **Box `AX650`** | **`Qwen3.5-4B`** *(混合线性 2K 图)* | `3727.0 ms` | **`3686.9 ms (-1.1%)`** | `3592.1 ms` *(Schema 0/3)* | **`1823.3 ms (-49.2%)`** *(Schema 3/3)* | **100% 逐字一致** |
| **Box `AX650`** | **`gemma-4-E2B-it`** *(滑窗+shared-KV)* | `4872.1 ms` | **`4631.8 ms (-4.9%)`** | `3973.1 ms` | **`2090.5 ms (-47.4%)`** | **100% 逐字一致** |
| **Box `AX650`** | **`MiniCPM-V-4.6`** *(C256 混合线性)* | `1551.5 ms` | **`1097.5 ms (-29.3%)`** | `1597.0 ms` | **`767.7 ms (-51.9%)`** | **100% 逐字一致** |
| **Box `AX650`** | **`MiniCPM5-1B-16K`** *(49 Group 3.3K tok)* | `7685.3 ms` | **`6507.2 ms (-15.3%)`** | `960.5 ms` | **`961.7 ms`** *(原版已有纯文复用)* | **100% 逐字一致** |
| **Box `AX650`** | **`InternVL3_5-2B`** *(NCHW float 2K 图)* | `3557.6 ms` | **`3326.6 ms (-6.5%)`** | `3532.3 ms` | **`2479.7 ms (-29.8%)`** | **100% 逐字一致** |
| **Box `AX650`** | **`FastVLM-1.5B`** *(`1024×1024` ViT 2K 图)* | `1347.1 ms` | **`949.0 ms (-29.5%)`** | `1200.0 ms` | **`882.9 ms (-26.4%)`** | **100% 逐字一致** |
| **Box `AX650`** | **`LocateAnything-3B`** *(2K 同图多类检测)* | `2977.6 ms` | **`2620.9 ms (-12.0%)`** | `2814.8 ms` *(E2E 3539.0ms)* | **`1655.1 ms (-41.2%)`** *(E2E 2382.2ms)* | **100% 逐字一致** |
| **Box `AX650`** | **`HY-MT1.5-1.8B`** *(单句重置翻译均值)* | `331.2 ms` | **`184.5 ms (-44.3%)`** | — | — | **100% 逐字一致** |
| **Box `AX650`** | **`PaddleOCR-VL-1.5`** *(2K 单图重置)* | `2523.1 ms` | **`2243.5 ms (-11.1%)`** | — | — | **100% 逐字一致** |
| **Box `AX650`** | **`Qwen3-VL-Embedding-2B`** *(2K E2E)* | `2043.5 ms` | **`1033.3 ms (-49.4%)`** | — | — | **`diff = 0.00e+00`** |
| **Card `AXCL`** | **`Qwen3-4B`** *(PCIe 纯文本)* | `2230.1 ms` | **`1870.2 ms (-16.1%)`** | `603.0 ms` | **`632.9 ms`** *(原版已有纯文复用)* | **100% 逐字一致** |
| **Card `AXCL`** | **`MiniCPM-V-4.6`** *(PCIe 2K 图)* | `1401.4 ms` | **`1028.4 ms (-26.6%)`** | `1798.3 ms` | **`679.8 ms (-62.2%)`** | **100% 逐字一致** |
| **Card `AXCL`** | **`SmolVLM2-500M`** *(PCIe 2K 图)* | `2539.7 ms` | **`2395.4 ms (-5.7%)`** | `2662.1 ms` | **`1828.2 ms (-31.3%)`** | **100% 逐字一致** |
| **Card `AXCL`** | **`Qwen3-VL-Embedding-2B`** *(PCIe 2K)* | `2005.2 ms` | **`1004.4 ms (-49.9%)`** | — | — | **`diff = 0.00e+00`** |
