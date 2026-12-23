# `ax-llm` 核心性能优化与新特性全覆盖验证测试方案

> **适用版本**：`axllm` 分支（含提交 `ea06050` KV 同址去重单清、`59f65e8` 视觉多核/NEON 与 TTFT 统一计时、`b2fc877` 全模型多模态 Prefix Cache 与尾部定点清零、`065065f` 全词表通用 GBNF / OpenAI JSON Schema 约束采样）  
> **设计原则**：本次改动横跨**显存生命周期管理、10 类多模态前处理、KV 前缀匹配/回滚状态机、全词表后处理采样器、以及 HTTP/CLI 服务层**。不能仅用单一家族模型验证，必须按**“模型底层架构正交采样 × 功能边界正交组合 × 双硬件后端”**建立分层完备验证体系。

---

## 一、改动影响面与潜在风险映射表

在设计测试用例前，先把本次 4 项改动触及的引擎模块及最容易出 Bug 的边界列清楚，确保每一处改动都有专门用例兜底：

| 改动模块 | 触及的核心代码 | 潜在高风险边界（测试重点盯防对象） | 对应测试层级 |
| --- | --- | --- | :---: |
| **1. 多 Group KV 去重清零与全零状态机**<br>(`ea06050`) | `clear_all_group_kv_cache_tensors`<br>`ResetKVCache`、`device_kv_all_zero_`<br>`CmmFlushRegistry`、`KvSlotManager` | • 不同 Group 独立分配地址的模型是否漏清<br>• `Embed` 向量模型、`/v1/completions`、动态层加载 `dynamic_load_enable`、多槽位淘汰时 `mark_device_kv_dirty()` 是否漏标导致脏 KV 残留<br>• AX650 CMM Cache 刷写跨度与 AXCL PCIe `axcl_Memset` 一致性 | L0 / L1 / L2.1 / L3 |
| **2. 视觉预处理多核并行与 ARM NEON**<br>(`59f65e8`) | `ax_cv.hpp`、`STBI_NEON`<br>`image_processor.cpp`<br>`vision_module.cpp`<br>Base64 O(1) 解码 | • **非 16 对齐奇素数分辨率**（触发 NEON 尾部标量回退分支）<br>• 4 条不同的图像处理器管线（`Qwen-VL` u8 块化 / `PaddleOCR-VL` & `MiniCPM-V` 浮点归一化 / `InternVL` & `FastVLM` `stbir` 分块缩放 / 多帧视频并行解码）<br>• `SimpleCV` 编译 vs 链接外部 `OpenCV` 编译 | L0 / L2.2 / L3 |
| **3. 多模态图文/音文分离 Prefix Cache**<br>(`b2fc877`) | `MultimodalPrefixCache.hpp`<br>`KvSlotSelect.hpp`<br>`clear_kv_cache_tail_range`<br>`cached_im_chat_assistant_prompt` | • 跨图切换时是否 100% 在媒体起点截断（零跨图视觉污染）<br>• **尾部残余 KV 定点抹零**是否彻底消除 Pulsar2 动态量化漂移（冷启动 vs 热复用必须 100% 逐字一致）<br>• `Qwen3.5` 线性注意力快照回滚、`Gemma4` 滑动窗口 + 跨层共享 KV 回滚、单轮多图部分替换、完全相同请求重发（`tokens_diff.empty()`） | L0 / L1 / L2.3 / L4 |
| **4. 全词表 GBNF / JSON Schema 约束采样**<br>(`065065f`) | `GrammarSampler.hpp`<br>`LLMPostprocess.hpp`<br>`uncommitted_generated_tail_ids_`<br>`PromptOpensThinkingBlock` | • **不同分词器家族**（Byte-level BPE vs SentencePiece 26 万大词表 vs 多字节中文拆分 token vs 零字节特殊控制符）<br>• **思考模型门控**：`<think>...</think>`、`Gemma4` `<\|channel>thought...<channel\|>`，以及非思考模型被误传 `enable_thinking: true`<br>• **根 `}` 早停后的多轮追问**：未送入 NPU 的闭合 `}` 在下一轮增量 Prefill 中 KV 与 RoPE 位置是否严丝合缝<br>• 畸形 Schema / 极小 `max_tokens` 截断 / 客户端中途断连后状态机是否干净释放 | L0 / L2.4 / L3 / L4 |

---

## 二、测试模型选型矩阵（按底层架构正交选取）

不需要把同构的不同参数量模型重复测十遍，而是**按引擎内部走的不同代码分支**挑选代表模型。以下分为 **P0 必测核心矩阵（8 款，覆盖全部架构分支）** 与 **P1 扩展覆盖矩阵（6 款）**：

### 1. P0 必测代表模型矩阵（覆盖全部核心代码路径）

| 编号 | 架构类别（覆盖的独特代码路径） | 推荐代表模型 | 模型来源 | 重点验证目标 |
| :---: | --- | --- | --- | --- |
| **M1** | **主力全注意力 VLM + 3D mRoPE + Pillow u8 Patchify** | `Qwen3-VL-4B-Instruct` *(及 8bit 变体 / 2B 变体)* | 本地编译产物：<br>`Qwen3-VL-4B-Instruct-gptq-4bit-g128-mixed_conveu_ax`<br>`Qwen3-VL-4B-Instruct-gptq-8bit-g128_ax` | 4bit vs 8bit 量化下尾部 KV 清零精度、Pillow NEON 缩放、多图/视频、Prefix Cache、非思考模板 + JSON Schema |
| **M2** | **混合线性注意力 + 全注意力 VLM + `DeepStack` + 思考开关** | `Qwen3.5-4B` *(或 `Qwen3.5-2B`)* | HuggingFace `AXERA-TECH` ModelZoo：<br>`Qwen3.5-4B-AX650-GPTQ-Int4-C128-P1152-CTX2047` | 24 线性层 `LinearStateSnapshot` 快照回滚 + 8 全注意力层尾部清零、`<think>` 思考链透传 + JSON Schema、早停后多轮追问 |
| **M3** | **纯文本思考型 LLM（无视觉模块 `vision == nullptr`）** | `Qwen3-0.6B` *(或 `Qwen3-1.7B / 4B`)* | HuggingFace `AXERA-TECH` ModelZoo：<br>`AXERA-TECH/Qwen3-0.6B` | 纯文本 `kv_mgr_` 多槽位 token 级 Prefix Cache、`enable_thinking=true/false/默认` 三态与 JSON Schema 联动、`golden_runner` |
| **M4** | **滑动窗口注意力 + 跨层共享 KV + Per-Layer Input + `<\|channel>` 隐藏思考通道** | `gemma-4-E2B-it-GPTQ-INT4` *(或 `Gemma4-VL`)* | HuggingFace `AXERA-TECH` ModelZoo *(注：仅在 **AX650 片上后端**测，避开已知 AXCL issue #39)* | **极其关键的异构架构**：检验 `shared_kv_source_for_layer`、`sliding_window` 掩码、SentencePiece 26 万词表及 `<\|channel>thought...<channel\|>` 语法门控 |
| **M5** | **Pillow 双三次缩放 + 浮点归一化直写 `in0.pVirAddr` + `FP32→BF16` VLM** | `PaddleOCR-VL-1.5` *(或 `MiniCPM-V-4_6`)* | HuggingFace `AXERA-TECH` ModelZoo | 覆盖 `vision_module.cpp` 中 `encode_block_normalized_float` OpenMP 并行直写与 `MiniCPMV46` 特殊聊天缓存策略、OCR JSON 结构化抽取 |
| **M6** | **`stbir` 多线程分块 `axcv::resize` + 经典 NCHW 图像编码 VLM** | `InternVL3_5-1B-GPTQ-INT4` *(或 `FastVLM-1.5B`)* | HuggingFace `AXERA-TECH` ModelZoo | 覆盖非 Pillow 路径（`stbir_resize_extended_split` + NEON `cvtColorBGR2RGB` + `encode_classic_image`）与 `InternVL` 对话模板 |
| **M7** | **多帧视频理解 VLM（帧级 OpenMP 并行解码缩放 + 视频历史隔离）** | `SmolVLM2-500M-Video-Instruct` *(或 `Qwen3-VL` 视频输入)* | HuggingFace `AXERA-TECH` ModelZoo | 覆盖多帧视频并行解码、视频请求触发 `isolate_current_video` 后的 `ResetKVCache()` 隔离及后续图文请求恢复 |
| **M8** | **无状态向量特征模型（文本 / 多模态 Embedding）** | `Qwen3-VL-Embedding-2B` *(或纯文本 Embedding)* | HuggingFace `AXERA-TECH` ModelZoo | 覆盖 `/v1/embeddings`（`EmbedText` / `EmbedHistory` / `EmbedBatch`）中的 KV 清零状态机与 Jina 前缀注入，确保向量余弦相似度 `> 0.99999` |

### 2. P1 扩展覆盖模型矩阵（按业务排期选测）

- **M9 全模态音视频模型**：`Qwen3-Omni`（同时含 `IMAGE` + `VIDEO` + `AUDIO` 三种模态输入，验证音频 Span 指纹在 Prefix Cache 中的隔离与复用）。
- **M10 语音转写分段流式模型**：`MossTranscribeDiarize`（连续多次直接调用 `Run(embed)` 处理 Whisper-VQ 音频分段，检验 `device_kv_all_zero_` 与上下文累积溢出保护）。
- **M11 视觉定位专用模型**：`LocateAnything-3B`（专用图像处理器 `LocateAnythingImageProcessor` OpenMP 并行归一化路径 + BBox JSON 输出）。
- **M12 非 Qwen 系纯文本主流词表模型**：`Llama3` / `Phi4-Mini` / `SmolLM2` / `HY-MT1.5-1.8B` / `GLM5`（验证不同 BPE / TikToken 特殊 token 与 `im_sep` 等异构模板在 `VocabByteTable` 下的兼容性）。
- **M13 超大上下文 / 多 Group 模型（20~33 Group）**：`CTX4096` 或 `P2560+` 长上下文模型（验证多 Group 去重清零在大 Group 数下的耗时收益与 `max_prefill_history_cap` 截断回退）。
- **M14 动态按需加载层模型**：开启 `"dynamic_load_enable": true, "dynamic_load_pool_size": 4` 的大模型（验证层池换入换出与 KV 清零/语法采样的协同）。

---

## 三、五层递进式完备测试用例设计（L0 ~ L4）

### L0 层：双后端编译矩阵与离线单元测试（每次发版必跑，耗时 < 3 分钟）

#### 1. 四种编译配置全绿校验（零警告 `-Werror`、零子模块污染）
| 配置编号 | 编译目标 | 关键编译开关 | 验证目的 |
| :---: | --- | --- | --- |
| **B1** | AX650 片上默认版 (`SimpleCV`) | `-DBUILD_AX650=ON`（默认禁用 OpenCV，启用 `STBI_NEON`） | 板端标准交付形态 |
| **B2** | AX650 片上 OpenCV 版 | `-DBUILD_AX650=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenCV=FALSE` | 验证条件编译 `#ifdef AXLLM_USE_OPENCV` 分支无编译错误且与 `ax_cv.hpp` 兼容 |
| **B3** | AXCL PCIe x86_64 版 | `./build_axcl_x86.sh` (`-DBUILD_AXCL=ON -DBUILD_AX650=OFF`) | 验证宿主机 x86_64（无 ARM NEON 宏路径）及 PCIe `llm_h2d`/`llm_d2d`/`decode_io_share` 分支 |
| **B4** | AXCL PCIe aarch64 版 | `./build_axcl_aarch64.sh` (`-DBUILD_AXCL=ON` + ARM64 NEON) | 验证 ARM 宿主机插 AXCL 加速卡场景 |

#### 2. 仓库内置 8 个 C++ 单元测试二进制全跑（Host + 板端 ARM64）
在编译产物目录下逐一执行，要求退出码全为 `0`：
1. `./vision_preprocess_test`：校验 2K 图、奇素数尺寸 `517×349 → 225×195`、3 帧视频、`Qwen-VL`/`PaddleOCR-VL`/`LocateAnything`/`MiniCPM-V4.6`/`Gemma4`/`axcv::resize`/`cvtColorBGR2RGB` 在多线程 + NEON 下与原标量参考实现 **0-bit 字节级完全一致**。
2. `./mm_prefix_cache_test`：校验跨图截断、同图复用、`DeepStack` 差异拦截、`3D mRoPE` 坐标差异拦截、图文/纯文交叉防碰撞、Base64 不同临时文件同内容识别与篡改拒绝。
3. `./kv_slot_select_test`：校验多槽位 LRU 淘汰、文本前缀最长匹配、VLM 图前公共文本前缀槽位路由。
4. `./grammar_sampler_test`：校验 40 项 GBNF / JSON Schema / `oneOf` / `$ref` / 多行缩进 `\n}` / 20 位整数溢出拦截 / `<think>` 与 `<|channel>` 门控 / BF16 贪心与随机采样 / 确定性早停。
5. `./qwen3_5_runtime_test`：校验混合线性注意力运行时布局与 token 后缀计算。
6. `./media_history_test`：校验多轮视频隔离与历史裁剪逻辑。
7. `./tokenizer_smoke` & `third_party/tokenizer.axera` 下 `test_tokenizer` / `test_jinja_parity` / `test_hf_parity`：确保全部 33 类分词器编解码零回归。

---

### L1 层：数值零退化与多轮 Golden 对拍测试（证明“快了但一个字都没变”）

性能优化最怕引入隐蔽的精度退化。对无语法约束的常规请求，在贪心解码（`temperature = 0`）下，**新引擎必须与旧基线（或强制每轮 `ResetKVCache` 冷启动）达到 100% 逐字符一致**：

1. **T1.1 `golden_runner` 多轮对话 + 实时 KV Hash 逐轮比对**：
   - 使用仓库自带工具 `build_ax650/golden_runner` 搭配 `tools/golden_convos/basic_multiturn.json` 与 `multislot_interleaved.json`：
   - 先用基线二进制录制 `--save gold.json`，再用新二进制 `--compare gold.json`（不仅比对每轮输出文本、token 数，还比对底层 KV 缓冲指纹）。
2. **T1.2 多模态“每帧冷启动清零” vs “连续热 Prefix Cache” 逐字符对拍**：
   - 对选定的每一款 VLM（M1 `Qwen3-VL`、M2 `Qwen3.5`、M4 `Gemma4-VL`、M5 `PaddleOCR-VL`、M6 `InternVL3.5`）：
   - 准备 6 张不同场景图片 + 固定 300 字 System Prompt：
     - **对照组 A（冷算）**：每发一张图前先发一条完全无关的短请求或重启/重置清零；
     - **实验组 B（热复用）**：连续依次发送 6 张图 + 第 6 张图连续换 2 个问题；
   - **通过标准**：实验组 B 的第 2~7 次请求 `usage.prefill_tokens < usage.prompt_tokens`（确实命中了缓存），且 **7 次输出文本（含小数/坐标数字）与对照组 A 100% 逐字符相等**。

---

### L2 层：四大核心改动专项边界测试

#### L2.1 KV 清零状态机与多槽位（`KvSlotManager`）专项
- **T2.1.1 多槽位交错会话（Device 模式 & Host 模式）**：
  - 在 `config.json` 中分别配置 `"kv_cache_slots": 3, "kv_cache_mode": "device"`（显存够时）和 `"kv_cache_mode": "host"`（显存受限时）：
  - 交替发送 **会话 A（安防规则 + 图 1/图 2）** → **会话 B（OCR 规则 + 图 3）** → **会话 C（纯文本代码问答第 1 轮）** → **回到会话 A（安防规则 + 图 4）** → **会话 D（触发 LRU 淘汰最早槽位）** → **再回到被淘汰的会话**。
  - **预期**：命中槽位时零跨会话串味，淘汰重算时 `mark_device_kv_dirty()` 正常触发清零，输出与单会话独立运行 100% 一致。
- **T2.1.2 环境变量线程数切换一致性**：
  - 分别设置 `AXLLM_VISION_THREADS=1`、`2`、`4`、`8` 推理同一组高清图，输出 100% 一致，且 `THREADS=4` 较 `THREADS=1` 的 `ttft_prepare` 有明显加速。

#### L2.2 多模态图像/视频输入极端边界专项
- **T2.2.1 极端尺寸与色彩通道测试**：
  - 极小图（`16×16`、`63×65` 走单线程阈值分支）、奇素数宽高图（`517×349`、`1023×767` 覆盖全部 NEON 尾部余数像素）、超宽全景图（`3840×720`）、4K 大图（`3840×2160`）；
  - 格式覆盖：标准 RGB JPEG、渐进式（Progressive）JPEG、带 Alpha 透明通道的 RGBA PNG、单通道灰度图（Grayscale PNG/JPEG）。
- **T2.2.2 多种传图方式与异常图片容错**：
  - 本地文件路径、`data:image/jpeg;base64,...`、URL-safe Base64（含 `-`/`_` 与换行空白符）；
  - **负向用例**：传入截断损坏的 JPEG Base64、空字符串、不存在的文件路径 → 服务端必须优雅返回 `HTTP 400 invalid_request_error`，**严禁崩溃，且下一条正常图片请求立即可用**。
- **T2.2.3 单轮多图与部分换图测试**：
  - 请求 1：`System + [图 A, 图 B] + 提问`；
  - 请求 2：`System + [图 A, 图 C] + 提问`（前一张图相同、第二张图变化）→ 验证 Prefix Cache 能复用 `System + 图 A` 并在 `图 C` 起点准确截断重算！

#### L2.3 Prefix Cache 长度与模态切换边界专项
- **T2.3.1 前缀长度跨分块边界扫描**：
  - 分别构造长度为 `60 tokens`（`< 128`，预期 `keep=0`）、`128 tokens`（精确整块边界）、`129 tokens`（跨块 +1）、`256 tokens`、`max_prefill_history_cap + 100 tokens`（超过单次 Prefill 最大历史容量，如 `> 1152 tokens`）的 System Prompt：
  - **预期**：超长前缀在 `SetKVCache` 容量上限处自动按 `max_prefill_history_cap` 截断复用（或平滑回退全量分块重算），绝不误报 `"context exceeded"` 错误（验证 `LLM_decode.cpp:1796` 回退分支）。
- **T2.3.2 完全相同请求连续重发（`tokens_diff.empty()` 分支）**：
  - 连续 3 次发送一字不差的 `图像 + Prompt`（包括单 token 输出场景），验证 `identical re-query` 回退重算最后一块后输出 100% 稳定一致。
- **T2.3.3 单实例全模态大乱斗切换**：
  - 在**同一个不重启**的 `axllm serve` 进程内依次执行：
    `① 2K 图文请求` → `② 纯文本第 1 轮` → `③ 纯文本第 2 轮追加` → `④ 纯文本回退第 1 轮换问题` → `⑤ 视频请求（触发视频历史隔离）` → `⑥ 回到 2K 图文请求（带 System Prefix Cache）` → `⑦ /v1/completions 原生补全` → `⑧ 再次 2K 图文请求`。
  - **预期**：8 步全程无报错、无跨模态位置编码（`cached_mrope_next_pos`）错乱。

#### L2.4 Grammar / JSON Schema 约束采样深度与边界专项
- **T2.4.1 复杂 Schema 特性全覆盖测试**：
  - 必填 + 可选字段组合（省掉可选字段 vs 输出可选字段）；
  - 多类型联合 `{"score": {"type": ["integer", "null"]}}`；
  - 嵌套对象 + `$defs` / `$ref` 引用；
  - 中文 UTF-8 字符串 `minLength: 2, maxLength: 6`（验证含 3 字节中文字符和 `\"` 转义符时不出现半截乱码 UTF-8）；
  - 条件 `oneOf` 因果分支（`result="是"` 锁 4 整数框，`result="否"` 锁空数组 `[]`）；
  - 紧凑单行 JSON 与多行 2/4 空格缩进 pretty-print JSON（验证 `{\n  "a": 1\n}` 右括号前换行与 19 位 `int64` 位数保护）。
- **T2.4.2 采样策略正交测试**：
  - 贪心 `temperature: 0.0`；
  - 随机采样 `temperature: 0.8, top_k: 20, top_p: 0.9, min_p: 0.05, repetition_penalty: 1.1, seed: 12345`：验证固定 `seed` 连续两次输出完全一致、改变 `seed` 输出多样性变化但 **100 次采样 100% 通过 `jsonschema.validate()`**。
- **T2.4.3 思考模型四态正交测试（在 M2 `Qwen3.5`、M3 `Qwen3-0.6B`、M4 `Gemma4`、M1 `Qwen3-VL-Instruct` 上必跑）**：
  1. 思考模型 + `enable_thinking: true` + `json_schema` → `reasoning_content` 非空自由推理，`content` 为 100% 合法 JSON（无 ```` ```json ````）；
  2. 思考模型 + `enable_thinking: false` + `json_schema` → `reasoning_content` 为空，首 token 直接输出 `{`；
  3. 思考模型 + **不传 `enable_thinking`（默认 `Unspecified`）** + `json_schema` → `PromptOpensThinkingBlock()` 自动识别默认模板是否带 `<think>`，正常拆分并约束 JSON；
  4. **非思考 Instruct 模型（M1）+ 客户端误传 `enable_thinking: true`** + `json_schema` → 不误吞 `content`、不死等 `</think>`，正常直接输出合法 JSON。
- **T2.4.4 根 `}` 确定性早停后的多轮连续对话（重点盯防 `uncommitted_generated_tail_ids_`）**：
  - 第 1 轮：带图 + `response_format: json_schema`（在末尾 `}` 触发早停，省 1 步 NPU）；
  - 第 2 轮：携带第 1 轮历史追加纯文本追问 + `response_format: json_object`；
  - 第 3 轮：携带前两轮历史**再追加一张新图片**（走 `build_cached_im_chat_media_turn_tokens` 路径！）+ 无约束自由回答；
  - 第 4 轮：回滚到第 1 轮历史换一个新问题重问。
  - **预期**：4 轮全部准确引用前序上下文，KV 长度与 `last_tokens_ids` 无任何 mismatch 告警。
- **T2.4.5 语法约束负向与极端截断测试**：
  - 传入非法 JSON Schema（如 `"type": "unknown_type"`、悬空 `"$ref": "#/defs/Missing"`）、非法 GBNF（语法错误、缺少 `root` 规则）→ 立即返回 `HTTP 400 invalid_request_error`，耗时 `< 5 ms`；紧接着发一条不带 `response_format` 的普通请求，确认 `GrammarOverrideGuard` 已彻底清理状态机，不影响下一单。
  - `max_tokens: 5` 极小截断 + `json_schema` → 在第 5 个 token 正常停止并返回 `finish_reason: "length"`，不死循环、不越界。

---

### L3 层：双后端硬件、全接口协议与中断恢复测试

1. **T3.1 全接口协议覆盖**：
   - `POST /v1/chat/completions`（`stream: false` 与 **`stream: true` SSE 逐 chunk 拼接合法性校验**）；
   - `POST /v1/completions`（原生 Prompt 补全 + `guided_grammar` / `response_format`）；
   - `POST /v1/embeddings`（单条与批量 `input: ["...", "..."]`）；
   - `POST /tokenize` & `/detokenize` 工具端点；
   - **Function Calling (`tools`) 共存测试**：同一服务实例上一单用 `tools` 触发 `<tool_call>` 解析，下一单用 `response_format: json_schema`，互不干扰；
   - **CLI `axllm run` 交互测试**：通过管道喂入 `/image` → `/json` → 提问 → `/schema {...}` → 提问 → `/grammar off` → 提问 → `/reset` → `/exit`。
2. **T3.2 客户端中途断连（Abort）恢复测试**：
   - 客户端发起 `stream: true` + `max_tokens: 512` + `json_schema` 请求，在收到前 5 个流式 chunk 后**主动关闭 TCP 连接**（触发服务端 `llm.Stop()` 与 `finish_reason = "abort"`）；
   - 紧接着立刻发送下一条带 Prefix Cache + `json_schema` 的正常请求 → 验证 KV 状态、线性层快照及语法状态机无脏残留，输出 100% 正常。
3. **T3.3 AXCL PCIe 后端与多卡流水线并行专项**：
   - 在插有 AX650N / AX8850 PCIe 加速卡的 x86_64 或 ARM64 宿主机上，分别测试单卡 `"devices": [0]` 与双卡 `"devices": [0, 1]`：
   - 重点核验 AXCL 独有的 `decode_io_share_begin/end`、`decode_kv_bind_slot`、`llm_d2d` 跨设备拷贝与 `clear_kv_cache_tail_range` 下的输出一致性。

---

### L4 层：长时间混合流量烤机（Soak Test）与内存/显存零泄漏门禁

1. **T4.1 模型反复启停 CMM 显存泄漏门禁**：
   - 运行仓库 `tools/test_teardown_cmm_leak.sh`（或循环启停各代表模型 10 次）：
   - 每次退出时检查服务端日志 `[cmm-sentry] Deinit: CMM balanced (baseline XXXX MB, now XXXX MB)`，且 `/proc/ax_proc/mem_cmm_info` 的 `remain` 字节数与测试前**完全一致（0 KB 泄漏）**。
2. **T4.2 500 轮混合随机请求长稳烤机（建议跑 30~60 分钟）**：
   - 对单实例 `axllm serve` 连续压测 500 轮随机组合请求（混合：固定 System + 随机切换 2K 图 + 随机切换 40 种不同动态 `json_schema` 触发 32 路 `compiled_grammar_cache_` 淘汰更新 + 多轮追问 + 随机采样 + 10% 概率注入非法 Schema 400 请求 + 5% 概率客户端半途断连）：
   - **监控红线**：
     1. **CMM 显存**：500 轮运行期间 `/proc/ax_proc/mem_cmm_info` 的 `used` 保持恒定（0 增长）；
     2. **CPU 进程 RSS 内存**：`ps -o rss= -p <PID>` 在前 50 轮预热后趋于平稳（无持续线性上涨）；
     3. **`/tmp` 临时文件零残留**：每轮结束后 `ls /tmp/axllm_*` 文件数为 **0**（Base64 临时媒体文件 100% 自动清理）；
     4. **JSON 合规率**：全部正常 `json_schema` / `json_object` 请求的 `json.loads()` + Schema 校验通过率 = **100.00%**。

---

## 四、测试执行排期建议与发版准出红线（Release Gate）

如果时间有限，建议按以下 **3 个梯队**推进验证：

1. **第一梯队（板端现成模型即可立即跑完，约 30 分钟）**：
   - 跑通 L0 全部单测 + **M1 (`Qwen3-VL-4B` 4bit & 8bit)** + **M2 (`Qwen3.5-4B`)** + **M3 (`Qwen3-0.6B` 纯文本)** 的 L1 冷热对拍、L2 全边界（多图、极端尺寸、4 态 Thinking、早停 3 轮追问、客户端断连、40 种 Schema 缓存淘汰）及 200 轮短烤机。
2. **第二梯队（从 ModelZoo 拉取 4 款异构模型上板，约 1~2 小时）**：
   - 补齐 **M4 (`Gemma4`)**（滑动窗口 + 共享 KV + 26 万词表 + `<|channel>`）、**M5 (`PaddleOCR-VL-1.5` 或 `MiniCPM-V 4.6`)**（浮点视觉直写）、**M6 (`InternVL3.5-1B`)**（`stbir` 视觉缩放）、**M7 (`SmolVLM2-Video`)**（视频并行与隔离）、**M8 (`Qwen3-VL-Embedding-2B`)**（向量接口）。
3. **第三梯队（跨平台构建与长稳烤机）**：
   - 跑通 **B2（AX650 + OpenCV 编译）** 与 **B3/B4（AXCL PCIe 单卡/双卡）**，并挂机完成 500~1000 轮 L4 长稳压测。

### 准出红线（一票否决项）
- [ ] 任一后端编译出现 Warning/Error，或 `third_party/*` 子模块产生改动；
- [ ] 无语法约束 + `temperature=0` 下，Prefix Cache 热复用输出与冷启动基准出现哪怕 **1 个字符/数字差异**；
- [ ] 开启 `json_schema` / `json_object` 且未触及 `max_tokens` 长度上限时（`finish_reason == "stop"`），出现哪怕 **1 例** `json.loads` 解析失败或 Schema 字段违规；
- [ ] 畸形请求、损坏图片或客户端中途断连导致 `axllm` 进程 Crash / 死锁 / 污染下一条请求；
- [ ] 烤机或退出后出现 CMM 显存泄漏、Host RSS 持续泄漏或 `/tmp/axllm_*` 临时文件残留。

---

## 五、通用单模型自动化验收脚本模板（可直接用于新模型上板验机）

后续您在板端每拉取一个新模型（无论是纯文本 LLM 还是多模态 VLM），先在终端 1 启动 `AXLLM_VISION_CACHE=0 axllm serve <任意模型目录> --port 8080`，然后在终端 2 运行以下通用体检脚本，即可**自动探测该模型模态能力并一键跑完：冷热一致性、Prefix Cache 命中、JSON Schema 强约束、流式 SSE、早停多轮追问、非法语法 400 容错与客户端中途断连恢复 7 大项检查**：

```bash
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost http_proxy="" https_proxy=""

python3 - << 'EOF'
import base64, glob, json, os, time, urllib.request, urllib.error

PORT = 8080
BASE = f"http://127.0.0.1:{PORT}"
IMGS = sorted(glob.glob(os.environ.get("TEST_IMAGES_DIR", "./test_images") + "/*.jpg"))

info = json.loads(urllib.request.urlopen(f"{BASE}/v1/models", timeout=5).read().decode())["data"][0]
MODEL = info["id"]
HAS_VISION = "image" in info.get("input_modalities", [])
NEED_NO_THINK = ("Qwen3.5" in MODEL or "Thinking" in MODEL or "Qwen3-0" in MODEL or "Qwen3-1" in MODEL or "Qwen3-4" in MODEL)
print(f"=== 开始自动化体检: model={MODEL} | vision={HAS_VISION} | no_think_flag={NEED_NO_THINK} ===")

def chat(payload, timeout=180):
    if NEED_NO_THINK and "chat_template_kwargs" not in payload:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    res = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8"))
    return res, (time.perf_counter() - t0) * 1000.0

# 1. 非法语法 400 容错 & 状态零污染检查
try:
    chat({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "guided_grammar": "bad_rule_without_root"})
    raise AssertionError("非法 GBNF 应当返回 HTTP 400！")
except urllib.error.HTTPError as e:
    assert e.code == 400, f"预期 400，实际 {e.code}"
    print("[PASS 1/7] 非法 GBNF 快速拦截返回 HTTP 400")

# 2. 长 System Prompt Prefix Cache 冷热 100% 逐字符一致性检查
LONG_SYS = (
    "你是一个极其严谨的数据结构化分析引擎。请严格遵循以下规则回答用户问题："
    "第一，所有事实性判断必须客观准确、简明扼要，不要添加寒暄与客套话；"
    "第二，如果涉及数量、颜色、位置或算术结果，请直接给出明确结论；"
    "第三，保持回答确定性，相同问题始终给出相同表述；"
    "第四，仔细核对每一个细节，切勿编造输入中不存在的信息。" * 3
)

def make_user_msg(idx):
    if HAS_VISION and len(IMGS) >= 2:
        b64 = "data:image/jpeg;base64," + base64.b64encode(open(IMGS[idx], "rb").read()).decode("ascii")
        return {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": b64}},
            {"type": "text", "text": "请用一句话概括画面最核心的场景（20字以内）。"},
        ]}
    qs = ["请计算 25 + 37 等于多少？只答数字。", "中国的首都是哪座城市？只答城市名。"]
    return {"role": "user", "content": qs[idx]}

# 冷启动基准（每次先用无关短请求冲掉前缀）
cold_outs = []
for i in (0, 1):
    chat({"model": MODEL, "messages": [{"role": "user", "content": "重置"}], "temperature": 0.0, "max_tokens": 2})
    r, _ = chat({"model": MODEL, "messages": [{"role": "system", "content": LONG_SYS}, make_user_msg(i)], "temperature": 0.0, "max_tokens": 32})
    cold_outs.append(r["choices"][0]["message"]["content"])

# 连续热 Prefix Cache 运行
chat({"model": MODEL, "messages": [{"role": "user", "content": "重置"}], "temperature": 0.0, "max_tokens": 2})
r0, _ = chat({"model": MODEL, "messages": [{"role": "system", "content": LONG_SYS}, make_user_msg(0)], "temperature": 0.0, "max_tokens": 32})
r1, _ = chat({"model": MODEL, "messages": [{"role": "system", "content": LONG_SYS}, make_user_msg(1)], "temperature": 0.0, "max_tokens": 32})
assert r1["usage"]["prefill_tokens"] < r1["usage"]["prompt_tokens"], f"Prefix Cache 未命中: {r1['usage']}"
assert [r0["choices"][0]["message"]["content"], r1["choices"][0]["message"]["content"]] == cold_outs, \
    f"冷热输出不一致!\ncold={cold_outs}\nwarm={[r0['choices'][0]['message']['content'], r1['choices'][0]['message']['content']]}"
print(f"[PASS 2/7] Prefix Cache 命中 (prompt={r1['usage']['prompt_tokens']} -> prefill={r1['usage']['prefill_tokens']}, TTFT={r0['usage']['ttft_ms']:.1f}ms -> {r1['usage']['ttft_ms']:.1f}ms) 且冷热输出 100% 逐字一致")

# 3. OpenAI JSON Schema 强约束 + 确定性早停检查
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "calc_check",
        "strict": True,
        "schema": {
            "type": "object",
            "propertyOrdering": ["status", "value", "tags"],
            "properties": {
                "status": {"type": "string", "enum": ["ok", "err"]},
                "value": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
            },
            "required": ["status", "value", "tags"],
        },
    },
}
rs, es = chat({
    "model": MODEL,
    "messages": [{"role": "user", "content": "计算 15 * 6，返回JSON，status填ok，value填结果，tags填['math']。"}],
    "temperature": 0.0,
    "max_tokens": 96,
    "response_format": SCHEMA,
})
obj = json.loads(rs["choices"][0]["message"]["content"])
assert obj["status"] in ("ok", "err") and obj["value"] == 90 and isinstance(obj["tags"], list)
print(f"[PASS 3/7] JSON Schema 严格合规: {obj} ({es:.1f} ms)")

# 4. 早停后多轮对话连续性检查 (uncommitted_generated_tail_ids_)
msgs = [
    {"role": "user", "content": "计算 15 * 6，返回JSON，status填ok，value填结果，tags填['math']。"},
    {"role": "assistant", "content": rs["choices"][0]["message"]["content"]},
    {"role": "user", "content": "把上一轮的value乘以2放进{\"double_val\": 整数}输出。"},
]
r_f, _ = chat({"model": MODEL, "messages": msgs, "temperature": 0.0, "max_tokens": 64, "response_format": {"type": "json_object"}})
obj_f = json.loads(r_f["choices"][0]["message"]["content"])
assert obj_f.get("double_val") == 180, f"多轮追问异常: {obj_f}"
print(f"[PASS 4/7] 早停后多轮追问 KV 连续无损: {obj_f}")

# 5. 随机温度采样 + 自定义 GBNF 约束检查
for seed in (1, 2, 3):
    rg, _ = chat({
        "model": MODEL,
        "messages": [{"role": "user", "content": "2+2=4 对吗？回答 YES 或 NO。"}],
        "temperature": 0.8, "top_p": 0.9, "seed": seed, "max_tokens": 8,
        "guided_grammar": "root ::= (\"YES\" | \"NO\")",
    })
    assert rg["choices"][0]["message"]["content"] in ("YES", "NO")
print("[PASS 5/7] 随机采样 + 自定义 GBNF 3 次采样 100% 合规")

# 6. SSE 流式输出 + JSON Schema 检查
req_sse = urllib.request.Request(
    f"{BASE}/v1/chat/completions",
    data=json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "计算 9 * 9，返回JSON，status填ok，value填81，tags填['sse']。"}],
        "temperature": 0.0, "max_tokens": 96, "stream": True,
        "response_format": SCHEMA,
        **({"chat_template_kwargs": {"enable_thinking": False}} if NEED_NO_THINK else {}),
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
chunks = []
for raw in urllib.request.urlopen(req_sse, timeout=120):
    line = raw.decode("utf-8").strip()
    if line.startswith("data: ") and line != "data: [DONE]":
        d = json.loads(line[6:])["choices"][0].get("delta", {}).get("content")
        if d: chunks.append(d)
sse_obj = json.loads("".join(chunks))
assert sse_obj["value"] == 81
print(f"[PASS 6/7] SSE 流式 JSON Schema 拼接校验通过: {sse_obj}")

# 7. 客户端流式中途断连 (Abort) + 恢复检查 + /tmp 残留核查
req_abort = urllib.request.Request(
    f"{BASE}/v1/chat/completions",
    data=json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "请详细介绍人工智能的发展历史，写500字。"}],
        "temperature": 0.0, "max_tokens": 256, "stream": True,
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
resp_abort = urllib.request.urlopen(req_abort, timeout=60)
for _ in range(3):
    resp_abort.readline()
resp_abort.close()  # 模拟客户端中途掐断连接
time.sleep(0.3)

r_rec, _ = chat({
    "model": MODEL,
    "messages": [{"role": "user", "content": "10 + 20 等于几？输出{\"sum\": 30}"}],
    "temperature": 0.0, "max_tokens": 32,
    "response_format": {"type": "json_object"},
})
assert json.loads(r_rec["choices"][0]["message"]["content"]).get("sum") == 30
leftover = glob.glob("/tmp/axllm_*")
assert len(leftover) == 0, f"发现未清理的临时文件: {leftover}"
print(f"[PASS 7/7] 客户端断连恢复正常 & /tmp 零残留 -> 模型 {MODEL} 全部 7 项验收通过！")
EOF
```
