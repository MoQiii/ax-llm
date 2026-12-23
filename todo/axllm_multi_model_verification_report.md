# `ax-llm` 多架构模型矩阵与双硬件形态扩展验证报告

> **测试更新时间**：2026-12-23  
> **验证分支与提交栈**（`axllm` 分支，全部 `third_party/*` 子模块保持 `0` 改动）：
> - `ea06050`：`perf(runner): deduplicate multi-group KV cache zeroing and skip redundant clears`
> - `59f65e8`：`perf(vision,runner): parallelize multimodal preprocessing with NEON and unify Run TTFT timing`
> - `b2fc877`：`feat(runner): add engine-wide media-aware prefix KV cache and tail KV clearing`
> - `065065f`：`feat(runner,server): add engine-wide GBNF grammar and OpenAI JSON Schema constrained decoding`
> - `283d2ea`：`fix(grammar): block non-thinking '<' tag hijack and accept merged closing-brace+newline BPE tokens`
> - `11c7da4`：`fix(grammar): support atomic leading <think>/<|channel> tags and cap NPU-padded SentencePiece vocabs` *(第二波多架构实测捕获并闭环修复)*

---

## 一、双形态测试环境与部署配置台账

### 1. Box 形态 AX650（片上后端 `BUILD_AX650=ON`）
- **硬件规格**：ARM64 Cortex-A55，CMM 总显存 `10240 MB`，空闲基线 `used=268 MB, remain=9971 MB`
- **运行环境**：Python 3.10 虚拟环境
- **可执行文件与测试工具**：
  - 主程序：`axllm`（同步至最新提交 `11c7da4`）
  - 回归与单测工具：`golden_runner`、`vision_preprocess_test`、`mm_prefix_cache_test`、`kv_slot_select_test`、`grammar_sampler_test`、`qwen3_5_runtime_test`、`media_history_test`
  - 持久化测试图集：`test_images/*.jpg`（6 张 `2560×1440` 真实监控图）

### 2. 算力卡形态 AX650（PCIe 加速卡后端 `BUILD_AXCL=ON`）
- **宿主机规格**：Ubuntu 24.04 `x86_64`，内核 `6.8.0-155-generic`
- **驱动与加速卡状态**：已安装 `AXCL V3.17.0_20261211181452`，`/usr/bin/axcl/axcl-smi` 正常识别 `Card 0: AX650N (Firmware V3.17.0)`，卡端 CMM 总量 `7040 MiB`（空闲基线 `18 MiB / 7040 MiB`）
- **环境配置与构建产物**：
  - Python 虚拟环境：Python 3.12.3
  - 源码与基于 `AXCL V3.17.0` 全量重编产物：`build_axcl/axllm`（同步至最新提交 `11c7da4`）及全套 `x86_64` 单测、`golden_runner`
  - 算力卡部署验证的 5 款模型：`Qwen3-4B`、`SmolVLM2-500M-Video-Instruct`、`PaddleOCR-VL-1.5`、`MiniCPM-V-4.6-GPTQ-INT4-C256-P6K-CTX8K`、`Qwen3-VL-Embedding-2B-AX650-C128_P1280_CTX1407`

---

## 二、双架构编译与离线单元测试矩阵结果（L0 层）

在 **Box 650 (`ARM64` / `BUILD_AX650=ON`)** 与 **算力卡宿主机 (`x86_64` / `BUILD_AXCL=ON`)** 双平台全部执行通过：

| 单测套件 | 覆盖内容 | Box `ARM64` (`BUILD_AX650`) | Card `x86_64` (`BUILD_AXCL`) |
| --- | --- | :---: | :---: |
| `vision_preprocess_test` | Pillow 双三次 NEON/OpenMP、`stbir` 分块缩放、`cvtColorBGR2RGB`、奇素数 `517×349`、3 帧视频、5 类图像处理器 **0-bit 像素一致性** | **PASS** | **PASS** |
| `mm_prefix_cache_test` | 跨图截断、同图复用、`DeepStack` / `3D mRoPE` 差异拦截、图文/纯文防碰撞、Base64 临时文件字节哈希（7 项断言） | **PASS** | **PASS** |
| `kv_slot_select_test` | 多槽位 LRU 淘汰、纯文本最长前缀匹配、VLM 图前文本前缀槽位路由（12 项断言） | **PASS** | **PASS** |
| `grammar_sampler_test` | `json_object`、`oneOf` 条件 Schema、可选字段+`$ref`、单字节 `'<'` 防伪标签劫持、合并 `"\n}\n"` BPE 终态、19 位 `int64` 上限、原子 `<think>` / `<\|channel>` 门控、SentencePiece NPU 对齐填充越界防护、贪心与随机采样（**52 项断言**） | **PASS (52/52)** | **PASS (52/52)** |
| `qwen3_5_runtime_test` | 混合线性注意力层状态布局与后缀切片 | **PASS** | **PASS** |
| `media_history_test` | 多轮视频历史隔离与媒体索引重映射 | **PASS** | **PASS** |

---

## 三、Box 650 片上后端：14 款主线异构模型全矩阵实测 + 1 款定制分支包核验

> **全部新下载模型完整性核验结论**：`AXERA-TECH` 模型目录下全部 11 款新下载模型中：
> - **10 款主线兼容模型**（`gemma-4-E2B-it-GPTQ-INT4`、`PaddleOCR-VL-1.5`、`MiniCPM5-1B-C256-P12K-CTX16K`、`InternVL3_5-2B_GPTQ_INT4`、`MiniCPM-V-4.6-GPTQ-INT4-C256-P6K-CTX8K`、`SmolVLM2-500M-Video-Instruct`、`Qwen3-VL-Embedding-2B`、以及新增的 **`FastVLM-1.5B-GPTQ-Int4`**、**`LocateAnything-3B`**、**`HY-MT1.5-1.8B_GPTQ_INT4`**）连同原有 4 款模型**共计 14 款 Box 端模型（加上算力卡端 `Qwen3-4B` 共 15 款独立主线模型）全部完整无损、100% 通过实机推理、约束解码与显存回收校验**；
> - **1 款定制分支独立打包模型 `jina-embeddings-v5-omni-nano`**：模型权重、`lora/{retrieval,clustering,classification,text-matching}` 适配器与视觉/音频编码器 **100% 完好无损**（已通过其包内自带的定制版 `$MODEL_DIR/bin/axllm` 实测 `768` 维文本 `82.1 ms` / 2K 图文 `411.8 ms` 向量推理与 `L2=1.000001` 校验），详见本节末尾兼容性说明。

| 模型名称 | 覆盖的独特底层架构特征 | 核心验证项与实测指标 | 冷热一致性 / 合规率 | CMM 显存释放 |
| --- | --- | --- | :---: | :---: |
| **1. `gemma-4-E2B-it-GPTQ-INT4`**<br>*(35 层全模态：文+图+音+视)* | 28 滑动窗口 + 7 全局注意力 + **20 层跨层 shared-KV** + `Gemma4PerLayerHelper` + **26.2 万 SentencePiece 词表** + `<\|channel>thought...<channel\|>` 隐式通道 + 图像 (`480×336`) + 双档音频 (`5s/30s`) + 32 帧视频 | • 跨图 Prefix Cache（复用 256 tok）：TTFT **`2920.9 → 1270.2 ms (-56.5%)`**<br>• 默认思考 & `<\|think\|>` 显式思考 + `json_schema`：`{'product': 180, 'label': 'large'}`、`{'total_books': 72}`<br>• 同图换问 + `json_schema`（`TTFT=1226.4 ms`）<br>• **5s WAV 音频转写 + `json_schema`**、**32 帧 MP4 视频识别（`{'animal': 'Red Panda'}`）+ 视频后切回图像零污染**、SSE 中文 `json_object` 全过 | 冷热 **100% 逐字一致**<br>文/图/音/视 Schema **8/8 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **2. `PaddleOCR-VL-1.5`**<br>*(18 层专业 OCR VLM)* | `PaddleOCRVLImageProcessor` (`756×588` float32 patch 归一化) + `single_image_ocr_mode` 单图归一裁剪 + **SentencePiece 词表 NPU 对齐填充 (`101,316 → 103,424`)** | • 纯文本请求优雅拦截返回 `HTTP 400`<br>• JPG OCR 双次推理确定性 100% 一致（`TTFT=2161.1 ms`，`decode 39.3 tok/s`）<br>• 多轮多图请求自动裁剪至最新单图<br>• 修复对齐填充边界后 `json_schema` 结构化 OCR 与 SSE 流式全过 | 双次 OCR **100% 一致**<br>JSON **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **3. `MiniCPM5-1B-C256-P12K-CTX16K`**<br>*(24 层超长上下文思考模型)* | **`49` 个 Prefill Group（`C256`、`12K Prefill / 16K Context`，全模型 1200+ Group 绑定）** + 原生 `MiniCPM5` `enable_thinking` 思考开关 + 13 万词表 | • **24 层 `16K` 多 Group 全量物理地址去重清零仅耗时 `67 ms`**<br>• **`3,325` tok 长文档 Prefix Cache（复用 `3,072` tok）**：TTFT **`6398.9 → 958.7 ms (-85.0%，提速 6.67 倍)`**<br>• 长文复用 + `json_schema`（`{'module': 'M20', 'clock_mhz': 200, 'irq': 'IRQ_52'}`，`TTFT=1055.7 ms`）<br>• `3,384` tok 处早停后原地多轮追加、`Think ON` (`347` 字符思考链 + `{'sum': 3}`) 及 SSE 全过 | 冷热 **100% 逐字一致**<br>JSON **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **4. `InternVL3_5-2B_GPTQ_INT4`**<br>*(28 层经典 NCHW VLM)* | `InternVL3Adapter` (`1×3×448×448` NCHW float 视觉编码) + `InternVL3_5` **用户文本前置、`<IMG_CONTEXT>` 后置模板** | • 跨图 Prefix Cache（自动复用 `<IMG_CONTEXT>` 前的 `system + user` 文本 256 tok）：TTFT **`3248.5 → 2433.3 ms (-25.1%)`**<br>• 同图多轮复用（复用 512 tok 图+文）+ 条件 `oneOf` `json_schema`：**`TTFT=1399.1 ms (-56.9%)`**<br>• 早停后多轮 + `guided_grammar` (`'DAY'`)、SSE 中文 `json_object` 全过 | 冷热 **100% 逐字一致**<br>JSON **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **5. `Qwen3-VL-Embedding-2B`**<br>*(28 层多模态向量模型)* | `is_embedding=true` + 多模态图文向量 `/v1/embeddings`（2048 维） | • 文本 Batch(3) `1021.5 ms`：同义余弦 **`0.7591`** vs 无关 **`0.1830`**<br>• 单条/批量与 2K 图文多模态向量重复余弦相似度：**`1.00000000`** | **100% 确定性一致** | `9971 → 9971 MB`<br>**0 泄漏** |
| **6. `SmolVLM2-500M-Video-Instruct`**<br>*(32 层轻量视频 VLM)* | Llama 结构 + 4.9 万 GPT-2 BPE 词表 + `stbir` 多线程缩放 + 多帧视频并行解码与隔离 | • 跨图 Prefix Cache：`prefill 849 → 465`，TTFT **`2977.2 → 2348.4 ms`**；同图换问 **`1162.6 ms`**<br>• 多帧视频 + `json_schema` 隔离后切回单图输出 100% 一致；提交 `11c7da4` 后回归通过 | 冷热 **100% 逐字一致**<br>JSON **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **7. `MiniCPM-V-4.6-GPTQ-INT4-C256-P6K-CTX8K`**<br>*(24 层混合注意力 VLM)* | 18 线性 + 6 全注意力 + `C256 / CTX8K` + 24.8 万词表 + Pillow `448×448` 浮点归一化并行直写 | • 跨图线性快照 Prefix Cache：TTFT **`1402.5 → 1073.4 ms (-23.5%)`**；同图换问 **`772.1 ms (-45.0%)`**<br>• `json_schema`、SSE `{"sum": 35}`、随机 `guided_grammar` 全过 | 冷热 **100% 逐字一致**<br>JSON **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **8. `Qwen3-0.6B`**<br>*(28 层纯文本思考模型)* | `vision==nullptr` 纯文本路径 + `kv_cache_slots=3` + `<think>` 三态开关 + `/v1/completions` + CLI | • `golden_runner` 5 轮输出与 KV 指纹 100% 匹配；3 槽交错命中与 LRU 淘汰零串味<br>• **60 轮 40 种动态 Schema 缓存淘汰烤机 60/60 通过**；**8 线程 × 16 路并发压测 16/16 通过** | Golden KV 指纹 **100% 匹配**<br>并发/烤机 **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **9. `Qwen3-VL-4B-Instruct` (8-bit)** | W8A16/8-bit 权重 + 极端图像尺寸/通道 + 单轮双图部分换图复用 | • 奇素数 `517×349`、极小 `32×32`、RGBA、灰度图、损坏 JPEG `400` 容错、双图 `[图0,图1]→[图0,图2]` 部分复用全过 | 冷热 **100% 逐字一致** | `9971 → 9971 MB`<br>**0 泄漏** |
| **10. `Qwen3-VL-4B-Instruct` (4-bit)** | 客户主力 36 层全注意力 VLM + 3D mRoPE + Pillow u8 Patchify | • 6 张 2K 监控图稳态 TTFT **`2081 → 1171 ms`**，同图换问 **`760 ms`**；条件 `oneOf` 合规率 `0/6 → 6/6`，阳性帧 E2E `-24.6%`；`11c7da4` 回归通过 | 18 组冷热 **100% 一致**<br>Schema **6/6 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **11. `Qwen3.5-4B`** | 24 线性 + 8 全注意力混合 VLM + `DeepStack` + 长思考链 | • 6 张 2K 图稳态 TTFT **`3320 → 1785 ms`**，条件 `oneOf` 合规率 `0/6 → 6/6`，稳态平均 E2E **`9.01s → 5.29s (-41.3%)`**，最慢帧 `-63.7%` | 冷热 **100% 一致**<br>Schema **6/6 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **12. `FastVLM-1.5B-GPTQ-Int4`**<br>*(28 层 `1024×1024` 高清 VLM)* | `FastVLM` 视觉编码 (`image_encoder_1024x1024.axmodel`) + `FastVLMTokenizer`（**`system + user` 文本前置、`<image>` 后置**）+ 15.1 万 BPE 词表（驻留 CMM `1384 MB`） | • `1024×1024` 样张推理 `TTFT=673.0 ms`（准确识别森林中三名宇航员）<br>• 2K 监控图跨图 Prefix Cache（自动复用 `<image>` 前的 `system + user` 文本）：服务端 `TTFT 896.3 → 792.5 ms (-11.6%)`，客户端 Wall-Clock 较原版 **`1200.0 → 882.9 ms (-26.4%)`**，首帧冷启动 **`1347.1 → 949.0 ms (-29.5%)`**<br>• 同图多轮复用 (`384` tok) + `json_schema`：**`TTFT=638.1 ms (-28.8%)`**；早停后第 3 轮 `guided_grammar` (`'VERDICT: ALERT \| CONFIDENCE: 90%'`) 与 SSE `json_object` 全过 | 冷热 **100% 逐字一致**<br>Schema/GBNF **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **13. `LocateAnything-3B`**<br>*(36 层零样本检测/Grounding VLM)* | `LocateAnythingVL` (`560×560` Pillow 双三次 + float patchify → `400` 视觉 token) + **`152,681` BPE 词表（含 `1,038` 个 `<box>`/`<ref>`/`<0>..<1000>` 几何坐标特殊 token）**（驻留 CMM `2776 MB`） | • 零样本人体检测 (`person.jpg` 检出 20+ 合法归一化框)、场景文字 OCR 检测 (`ocr.jpg` 检出 `<ref>AMETHYST</ref><box>...</box>` 等 6 处)、客户 2K 阳性帧零样本检出人体与手机框 `<ref>phone</ref><box><594><565><617><595></box>`<br>• 跨图 Prefix Cache 冷/热 100% 逐坐标一致（客户端 TTFT 较原版 **`2814.4 → 2394.8 ms, -14.9%`**）<br>• **同图跨类别多目标检测（WebUI 多类别芯片模式，复用 `system` + `400` 个 `<IMG_CONTEXT>` 视觉 token，零 ViT 重跑）**：客户端 TTFT 较原版 **`2814.8 → 1655.1 ms (-41.2%)`**，E2E **`3539.0 → 2382.2 ms (-32.7%)`**<br>• **自定义 GBNF 直接约束原生 `<0>..<1000>` 特殊坐标 token 语法** (`<box><67><449><152><688></box>...`) 与带图 SSE `json_schema` 全过 | 冷热 **100% 逐字一致**<br>原生 `<box>` GBNF & Schema **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |
| **14. `HY-MT1.5-1.8B_GPTQ_INT4`**<br>*(32 层混元多语种机器翻译模型)* | `HunYuanTokenizer` + **`430 1` Tiktoken `120,818` 词表** + `hymt_translation_mode`（`target_language` 自动模板构建 + 每次请求前无状态 `ResetKVCache()`）（驻留 CMM `1594 MB`） | • `zh→en`、`en→zh`、`en→ja`（SSE 流式）翻译准确流畅，双次运行 100% 确定性一致（`decode 14.3 tok/s`）<br>• **消除 `ResetKVCache() + SetKVCache()` 32 层多 Group 双重清零后**：客户端无状态单句翻译平均 TTFT 较原版 **`331.2 → 184.5 ms (-44.3%)`**<br>• 空文本与图像输入均优雅返回 `HTTP 400`<br>• **Tiktoken 12 万词表 `json_schema` 结构化翻译**与自定义 GBNF (`'[EN] Model loading succeeded.'`) 全过 | 双次 **100% 确定性一致**<br>Tiktoken Schema/GBNF **100% 合规** | `9971 → 9971 MB`<br>**0 泄漏** |

### 附：`jina-embeddings-v5-omni-nano` 模型包完整性与分支兼容性核查
- **模型包文件完整性（100% 完好）**：使用模型目录内随包附带的定制版可执行程序 `jina-embeddings-v5-omni-nano/bin/axllm`（即其 `start_axllm.sh` 默认入口）启动验证，驻留 CMM `471 MB`，`/v1/embeddings` 文本请求（`82.1 ms`）与 2K 图文多模态请求（`411.8 ms`）均正常输出 `768` 维 L2 归一化向量（`L2_norm = 1.000001`），退出后 CMM `9971 → 9971 MB` 零泄漏——证明下载的 `.axmodel`、分词器与 `lora/*` 适配器权重全部完整可用。
- **与当前 `axllm` 主线分支差异说明**：该模型包依赖尚未合入 `axllm` 主线分支的 Jina 多任务热切换定制特性（`config.json` 中的 `"lora_mode": "matrix_input"`、`"shared_weight_adapters"`、`"filename_image_mapper_axmodel"`、`"filename_audio_projector_axmodel_5s"`、`"prefill_mask_mode": "bidirectional"` 及定制 `128,260` 词表 `<|image_pad|>` ID 映射）。用主线 `axllm` 加载时会在 `vision.Init` 阶段安全拦截退出，且 `[cmm-sentry]` 校验 `CMM 9971 → 9971 MB` 零显存泄漏。部署该模型时直接执行其目录内的 `./start_axllm.sh` 即可。

---

## 四、算力卡形态 AX650（`BUILD_AXCL=ON`，`AXCL V3.17.0`）：5 款模型实卡验证总览

> 注：按仓库 `README.md:49`（issue #39）已知限制，`gemma-4` 因 AXCL 运行时执行跨层 shared-KV 存在数值发散仅支持片上 AX650，故算力卡端验证其余全部代表性架构（含第 15 款独立主线模型 **`Qwen3-4B`**）。

| 算力卡验证模型 / 专项 | 驻留卡端 CMM | 实测核心指标与验证结论 | 卡端 CMM 回收 (`axcl-smi`) |
| --- | :---: | --- | :---: |
| **1. `Qwen3-4B`** *(第 15 款独立主线模型，36 层纯文本)* | `5139 MiB` | • **Prefix Cache 冷/热 100% 逐字一致**：TTFT **`1903.0 → 626.7 ms (-67.1%)`**<br>• `No-Think` + `json_schema`：`{'expression': '24 * 7', 'answer': 168, 'is_even': True}` (`TTFT=680.6 ms`)<br>• **早停后原地多轮 KV 追加** (`'170'`)、**`Think ON` 原子 `<think>` 透传 (`530` 字符 `reasoning_content` + `{'total': 42}`)**、SSE `json_object`、非法 GBNF `HTTP 400` 全过 | `18 → 18 MiB`<br>**0 泄漏** |
| **2. `SmolVLM2-500M-Video-Instruct`** *(32 层 VLM)* | `689 MiB` | • 跨图 Prefix Cache 冷/热 100% 一致：TTFT **`3010.5 → 2383.4 ms (-20.8%)`**<br>• 同图图文复用 + `json_schema`：`{'location': 'indoors'}` (**`TTFT=1571.5 ms, -47.8%`**)<br>• VLM `guided_grammar` (`'YES'`) 通过 | `18 → 18 MiB`<br>**0 泄漏** |
| **3. `PaddleOCR-VL-1.5`** *(18 层 OCR VLM)* | `1244 MiB` | • 实卡 OCR 输出与 Box 片上完全一致（`'Sept.13-17, Zhangjiajie 张家昱\nMSRA FY12 KICKOFF'`，`TTFT=2402.5 ms`）<br>• SentencePiece `101,316 → 103,424` 对齐填充词表 + `json_schema` 结构化提取一次通过 | `18 → 18 MiB`<br>**0 泄漏** |
| **4. `MiniCPM-V-4.6` (`C256`, `CTX8K`, 248k 词表)** | `1629 MiB` | • **PCIe 卡端混合线性+全局注意力跨图快照回滚 Prefix Cache**：冷/热 100% 一致，TTFT **`1373.6 → 675.1 ms (-50.9%)`**<br>• 同图复用 + 24.8 万词表 `json_schema`：`{'scene': 'outdoor'}` (`TTFT=701.3 ms`) | `18 → 18 MiB`<br>**0 泄漏** |
| **5. `Qwen3-VL-Embedding-2B`** *(2048 维多模态向量)* | `2866 MiB` | • 文本 Batch(3) 同义余弦 **`0.7841`** vs 无关 **`0.2594`**<br>• 2K 图像+文本多模态向量双次重复确定性：**`cos = 1.00000000`** | `18 → 18 MiB`<br>**0 泄漏** |
| **6. `golden_runner` & 3 槽 Device KV 切换专项** | `~770 MiB` | • `golden_runner` 5 轮多轮对话：**输出文本与 PCIe 卡端实时 KV Hash 指纹 5/5 逐字节匹配**<br>• **`kv_cache_slots=3, location=device` 三会话 (`A→B→C→A`) 零拷贝槽位切换**：`chosen=0→1→2→0 (reuse=1)`，TTFT **`1182.8 → 389.2 ms (-67.1%)`**，冷/热 100% 一致 | `18 → 18 MiB`<br>**0 泄漏** |

---

## 五、深度 QA 并发压测与系统边界验证结果

针对服务端高并发锁竞争、流式异常断连、特殊多字节编码、动态层加载与极限上下文边界，在实机上完成了以下专项验证：

1. **8 线程 × 16 路混合并发抢占 + 流式客户端中途断连压测 (`g_llm_mutex` & RAII Guard 校验)**：
   - 8 个并发工作线程同时混发 `json_schema`、`guided_grammar`、普通文本请求，以及 **读取 2 个 chunk 后主动关闭 TCP 连接的 SSE 流式中断请求**。
   - **结果**：`16/16` 全部符合预期返回，无死锁、无崩溃；`GrammarOverrideGuard`、`SamplingOverrideGuard`、`ThinkingModeGuard` 在请求结束/中断时严格自动复位，零跨线程状态污染。
2. **4 字节 UTF-8 Emoji 与转义序列定长约束 (`minLength` / `maxLength`)**：
   - 验证含 4 字节 Emoji（`🚀`）的字符串在 `{"minLength": 2, "maxLength": 10}` JSON Schema 下精确按 JSON Unicode 字符计数匹配（输出 `{"tag": "🚀OK!"}`），无半字符截断乱码。
3. **超 `prefill_max_token_num` 上下文溢出防护与即时自愈**：
   - 输入 `3,613` tokens（超出模型 `prefill_max_token_num = 2,176`）时，`SetKVCache` 安全拦截并返回中文提示，**紧接着下一条 `json_schema` 请求 100% 正常恢复推理**。
4. **`tools` 工具调用与 `response_format` 共存验证**：
   - `tools` + `tool_choice: "none"` + `response_format: json_schema` 正常输出严格 JSON；`tools` + `tool_choice: "required"` 正常触发原生 `<tool_call>` 工具调用。
5. **动态层加载模式 (`dynamic_load_enable: true, dynamic_load_pool_size: 2`) 联动验证**：
   - 常驻 CMM 占用降至约 `486 MB`，与 Prefix Cache 尾部清零及 `json_schema` 约束解码协同工作 100% 正常（输出 `{"ans": 42}`，退出后 CMM `9971 → 9971 MB`）。
6. **临时媒体文件清理核验**：
   - 全部 15 款主线模型与并发/异常断连压测结束后，检查 Box 与算力卡双端 `/tmp/axllm_media*`，**残留临时文件数均为 `0`**。

---

## 六、本次全矩阵测试捕获并闭环修复的引擎问题与存量观察记录

### 1. 已闭环修复的跨架构语法状态机问题（提交 `283d2ea` & `11c7da4`）
1. **原子特殊标签门控（修复 `Gemma-4` 单字节 `'<'` 伪标签吞字与 `Qwen3` 显式思考模式透传，提交 `11c7da4`）**：
   - **根因**：① `Qwen3Tokenizer`（不同于预置 `<think>\n` 的 `Qwen3.5`）在 `enable_thinking: true` 时不在 Prompt 末尾预写 `<think>`，而是由模型首步生成单 token `<think>` (`id=151667`)；② `Gemma-4` 的 `<|channel>` (`id=100`) 同样是原子特殊 token，若状态机允许单字节 `'<'` 走 `NeedMore` 前缀试探，26 万词表中的普通 ASCII 子词可能拼出伪 `<|channel>` 文本触发 `ChannelSectionFilter` 吞字而模型自身未进入真实通道状态。
   - **修复**：彻底移除 `GateProbe::NeedMore` 单字节前缀试探，仅接纳完整原子 `<|channel>`（`Gemma4`）或完整原子 `<think>`（当 `active_thinking_mode_ == Think` 或原生默认思考分词器未关闭思考时），彻底兼顾 `SmolVLM2` 防 `<` 劫持、`Gemma-4` 通道透传与 `Qwen3` 思考透传。
2. **SentencePiece 词表 NPU 对齐填充越界保护（修复 `PaddleOCR-VL-1.5` 等模型 `VocabByteTable` 构建崩溃，提交 `11c7da4`）**：
   - **根因**：NPU 编译常将 `tokens_embed_num` 向上对齐至硬件倍数（如 `PaddleOCR-VL-1.5` 真实词表 `101,316`，`tokens_embed_num` 为 `103,424`）；`Tiktoken::decode` 与 `HuggingfaceTokenizer::decode` 均有越界保护，唯独子模块 `Sentencepiece::decode(id)` 直接访问 `sentence_pieces_[id]` 无边界检查。
   - **修复**：在不改动 `third_party/tokenizer.axera` 子模块的前提下，`VocabByteTable::ProbeTokenizerFileVocabLimit()` 直接解析 `430` 分词器文件头的真实词表长度限制 `decode(id)` 循环上限，同时保持对齐填充区 `[101316..103423]` 的 `is_usable = 0`（采样时自动屏蔽无效填充 ID）。
3. **合并尾换行闭合 BPE Token (`"\n}\n"`) 终态接纳（提交 `283d2ea`）**：
   - 允许 JSON 根闭合 token 携带尾部 ASCII 空白并立即进入唯一终态早停，兼容 GPT-2 / Llama / Qwen 系多行缩进闭合 token。

### 2. 测试中观察到的仓库存量行为记录（非本次改动引入，供后续维护参考）
1. **`LLMImpl::mem_preflight` 对 `Gemma-4` `mmap` per-layer 权重的主机 DDR 预估偏保守**（`src/runner/LLMImpl.hpp:2280-2285`）：
   - `Gemma4PerLayerHelper` 实际始终通过 `MMap` 按需映射 `model.embed_tokens_per_layer.weight.npy`（`4480 MB`，实际常驻物理内存仅数十 MB），但 `mem_preflight` 将其完整文件大小计入了主机 DDR 需求（`~4532 MB`）。在 6GB 总内存的 Box 上，当其他进程占用几百 MB 内存导致 `MemAvailable < 4660 MB` 时，无 TTY 的 `serve` 模式会触发 `mem-guard aborted host load`（可通过在 `config.json` 中设置 `"mem_guard_on_unsafe": "warn"` 绕过）。
2. **`init_kv_slots` 的 `kv_cache_slot_location: "host"` 空闲内存统计口径**：
   - Linux 加载数 GB 模型文件后页缓存（`buff/cache`）会占满空闲页，导致 `free_ram`（`MemFree`）仅剩几十到两百 MB（而实际可回收的 `MemAvailable` 仍有数 GB）。`init_kv_slots` 在 `host` 模式下会因此打印告警并安全退化为 1 槽（不会崩溃，但若后续希望在页缓存高占用下启用 `host` 多槽，可参照 `MemGuard` 改为读取 `MemAvailable`）。
3. **调用端注意事项汇总**：
   - **非思考模型（如 `Qwen3-VL-4B-Instruct`）请勿传 `"enable_thinking": false`**（避免 `Qwen3Tokenizer` 注入空 `<think>\n\n</think>\n\n` 干扰 1-token 极简指令）；
   - **`Gemma-4` 因自带 `<|channel>thought...<channel|>` 隐式思考链**，请求 `max_tokens` 建议设为 `>= 256`（避免思考链未闭合即耗尽预算导致过滤后为空响应）；
   - **`SmolVLM2` 不支持 `role: "system"`**，需缓存长前缀时请置于首轮 `user` + `assistant` 消息对中；
   - **`LocateAnything-3B` 为纯视觉 Grounding 微调模型（仅针对带图像的 `<ref>...</ref><box><x1><y1><x2><y2></box>` 输出训练）**，做语法约束时推荐直接用 `guided_grammar` 约束其原生 `<box>` 坐标特殊 token，或在带图像的 `json_schema` 中对字符串字段设置 `maxLength` 上限（避免纯文本无图输入时模型在自由字符串内连续刷 `<ref>/<box>` 直至 `max_tokens`）。

---

## 七、原版基底（`c4cb2e2`）vs 新版引擎（`11c7da4`）同口径双二进制 A/B 对照实测

为彻底消除不同版本服务端内部日志计时口径的差异，并严格证明全部优化未引入任何精度漂移，使用改动前基底提交 **`c4cb2e2`**（相同子模块版本与编译参数）编译原版 `axllm_baseline` 与 `golden_runner_baseline`，在 **Box 片上 (`BUILD_AX650`)** 与 **PCIe 算力卡 (`BUILD_AXCL`, `AXCL V3.17.0`)** 双端使用**同一套客户端 SSE 流式 `time.perf_counter()` 真实 Wall-Clock 计时脚本**（从客户端发出 HTTP 请求起，至收到首个非空生成 delta 记为 `Client TTFT`，至收到 `[DONE]` 记为 `Client E2E`），完成了 **12 款 Box 模型 + 5 项算力卡模型（共 17 组）**的逐版本 A/B 对比：

### 1. 跨版本零精度退化铁证（17 / 17 组 100% 逐字 / 逐比特一致）
- **跨版本 `golden_runner` 5 轮实时 NPU KV 哈希校验**：由原版 `c4cb2e2` 运行 5 轮多轮对话导出 `--save` 参考基准，再用新版 `11c7da4` 执行 `--compare`：
  - Box 端 `Qwen3-0.6B`：**5 轮生成文本 + 每轮 NPU KV Cache 64 位哈希指纹 100% 逐字节匹配**；
  - 算力卡端 `SmolVLM2-500M`：**5 轮生成文本 + 每轮卡端 KV Cache 64 位哈希指纹 100% 逐字节匹配**。
- **跨版本无约束推理逐字一致性**：在 `temperature=0` 下，Box 端与算力卡端全部生成式测试请求（共 42 条文本、多语种翻译、2K 图文问答与零样本 `<box>` 检测坐标请求）在原版 `c4cb2e2` 与新版 `11c7da4` 上的输出字符串 **100% 逐字符完全相同（0 字符差异）**。
- **跨版本 2048 维多模态 Embedding 逐比特零误差**：`Qwen3-VL-Embedding-2B` 输入 `2560×1440` 2K 图像 + 文本，在 Box 端与算力卡端与原版 `c4cb2e2` 输出向量的余弦相似度均为 **`1.00000000`**，最大绝对误差 **`max_abs_diff = 0.00e+00`（全部 2048 个 float32 分量逐比特零差异）**。

### 2. 双端客户端真实 Wall-Clock 同口径性能对比总表（`c4cb2e2` 原版 vs `11c7da4` 新版）

| 硬件平台 | 模型名称 | 测试负载 | 原版 `c4cb2e2`<br>首帧冷启动 TTFT | **新版 `11c7da4`<br>首帧冷启动 TTFT** | 原版 `c4cb2e2`<br>连续帧稳态 TTFT | **新版 `11c7da4`<br>连续帧稳态 TTFT** | 无约束输出 / 向量一致性 |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Box `AX650`** | **`MiniCPM5-1B-C256-P12K-CTX16K`** | `49` Group `16K`，`3,325` tok 长文档 3 问 *(原版已有纯文本前缀复用)* | `7685.3 ms` | **`6507.2 ms`<br>(-15.3% / -1.18s)** | `960.5 ms` | **`961.7 ms`** | **3/3 逐字一致** |
| **Box `AX650`** | **`Qwen3-VL-4B-Instruct` (4-bit)** | 客户手机检测规则 + 3 张 `2560×1440` 2K 图 *(稳态 E2E: `6318.6 → 4914.2 ms, -22.2%`)* | `2608.6 ms` | **`2270.3 ms`<br>(-13.0%)** | `2429.8 ms` | **`1194.8 ms`<br>(-50.8%)** | **3/3 逐字一致** |
| **Box `AX650`** | **`Qwen3.5-4B`** *(混合线性 VLM)* | 客户手机检测规则 + 3 张 `2560×1440` 2K 图 *(Schema 合规: `0/3 → 3/3`)* | `3727.0 ms` | **`3686.9 ms`<br>(-1.1%)** | `3592.1 ms` | **`1823.3 ms`<br>(-49.2%)** | **3/3 逐字一致** |
| **Box `AX650`** | **`gemma-4-E2B-it-GPTQ-INT4`** | 35 层滑窗 + 20 层 shared-KV + 3 张 2K 图 | `4872.1 ms` | **`4631.8 ms`<br>(-4.9%)** | `3973.1 ms` | **`2090.5 ms`<br>(-47.4%)** | **3/3 逐字一致** |
| **Box `AX650`** | **`MiniCPM-V-4.6` (`C256`, `CTX8K`)** | 24 层混合线性 + Pillow float + 3 张 2K 图 | `1551.5 ms` | **`1097.5 ms`<br>(-29.3%)** | `1597.0 ms` | **`767.7 ms`<br>(-51.9%)** | **3/3 逐字一致** |
| **Box `AX650`** | **`InternVL3_5-2B_GPTQ_INT4`** | NCHW float + `<IMG_CONTEXT>` + 3 张 2K 图 | `3557.6 ms` | **`3326.6 ms`<br>(-6.5%)** | `3532.3 ms` | **`2479.7 ms`<br>(-29.8%)** | **3/3 逐字一致** |
| **Box `AX650`** | **`FastVLM-1.5B-GPTQ-Int4`** | `1024×1024` ViT + 3 张 2K/高清图 *(稳态 E2E: `2675.4 → 2350.1 ms, -12.2%`)* | `1347.1 ms` | **`949.0 ms`<br>(-29.5%)** | `1200.0 ms` | **`882.9 ms`<br>(-26.4%)** | **3/3 逐字一致** |
| **Box `AX650`** | **`LocateAnything-3B`** *(零样本检测)* | 2K 监控图跨图检测 / **同图多类别检测 (`person→chair→phone`)** | `2977.6 ms` | **`2620.9 ms`<br>(-12.0%)** | `2814.4 ms` *(跨图)*<br>`2814.8 ms` *(同图多类)* | **`2394.8 ms` (-14.9%)**<br>**`1655.1 ms` (-41.2%)** | **4/4 逐字一致** |
| **Box `AX650`** | **`HY-MT1.5-1.8B_GPTQ_INT4`** *(机器翻译)* | `zh→en` / `en→zh` / `en→ja` 单句强制 `ResetKVCache` 模式 *(无前缀缓存)* | `331.2 ms` *(3 句均值)* | **`184.5 ms`<br>(-44.3%)** | — | — | **3/3 逐字一致** |
| **Box `AX650`** | **`PaddleOCR-VL-1.5`** *(单图重置模式)* | 样张 JPG / `2560×1440` 2K 图 *(纯前处理+KV去重，无前缀缓存)* | `2405.7 ms` *(样张)*<br>`2523.1 ms` *(2K)* | **`2177.1 ms` (-9.5%)**<br>**`2243.5 ms` (-11.1%)** | — | — | **2/2 逐字一致** |
| **Box `AX650`** | **`Qwen3-VL-Embedding-2B`** | `2560×1440` 2K 图+文 2048 维 Embedding *(Client E2E)* | `2043.5 ms` | **`1033.3 ms`<br>(-49.4% / 1.98×)** | — | — | **`cos=1.00000000`**<br>**`diff=0.00e+00`** |
| **Card `AXCL`** | **`Qwen3-4B`** *(PCIe V3.17.0)* | 36 层纯文本固定 System 3 问 *(原版已有纯文本前缀复用)* | `2230.1 ms` | **`1870.2 ms`<br>(-16.1%)** | `603.0 ms` | **`632.9 ms`** | **3/3 逐字一致** |
| **Card `AXCL`** | **`MiniCPM-V-4.6` (`C256`, `CTX8K`)** | PCIe 卡端混合线性 VLM + 3 张 2K 图 | `1401.4 ms` | **`1028.4 ms`<br>(-26.6%)** | `1798.3 ms` | **`679.8 ms`<br>(-62.2%)** | **3/3 逐字一致** |
| **Card `AXCL`** | **`SmolVLM2-500M-Video-Instruct`** | PCIe 卡端 `stbir` 缩放 VLM + 3 张 2K 图 | `2539.7 ms` | **`2395.4 ms`<br>(-5.7%)** | `2662.1 ms` | **`1828.2 ms`<br>(-31.3%)** | **3/3 逐字一致** |
| **Card `AXCL`** | **`Qwen3-VL-Embedding-2B`** | PCIe 卡端 `2560×1440` 2K 图+文 Embedding *(Client E2E)* | `2005.2 ms` | **`1004.4 ms`<br>(-49.9% / 2.00×)** | — | — | **`cos=1.00000000`**<br>**`diff=0.00e+00`** |

**对比结论清晰拆解**：
1. **首帧 / 无前缀复用场景（纯 KV 多 Group 物理地址去重 + 双清消除 + OpenMP/NEON 并行前处理收益）**：在完全不依赖 Prefix Cache 的第 1 次冷请求或单句/单图强制重置模式下，`HY-MT1.5-1.8B` 无状态机器翻译因消除 `ResetKVCache + SetKVCache` 32 层多 Group 双重清零，单句平均 TTFT 从 **`331.2 ms` 骤降至 `184.5 ms (-44.3%)`**；`Qwen3-VL-Embedding-2B` 2K 图文向量直接提速 **`~50% (2.0×)`**；`FastVLM-1.5B` (`1024×1024` ViT) 2K 首帧从 **`1347.1 ms` 降至 `949.0 ms (-29.5%)`**；`MiniCPM-V-4.6` 2K 首帧缩短 **`26.6% ~ 29.3%`**；超多 Group 模型（`MiniCPM5-1B-16K`）首帧缩短 **`1.18s (-15.3%)`**；`Qwen3-VL-4B` 与 `LocateAnything-3B` 2K 首帧缩短 **`12.0% ~ 13.0%`**。
2. **多模态连续流与同图多目标稳态场景（叠加 VLM 图文分离 Prefix Cache 收益）**：原版 `c4cb2e2` 仅纯文本支持前缀复用，一旦请求带图片（VLM）每次查询都会整表清空重算；新版在保证与原版输出 **100% 逐字一致** 的前提下，将各架构 VLM 的连续 2K 帧稳态客户端首字耗时普遍压降 **`26% ~ 62%`**（主力 `Qwen3-VL-4B` **`-50.8%`**、`Qwen3.5-4B` **`-49.2%`**、`Gemma-4-E2B` **`-47.4%`**、`MiniCPM-V-4.6` **`-51.9% ~ -62.2%`**、`LocateAnything-3B` WebUI 同图多类别检测 **`2814.8 → 1655.1 ms, -41.2%`**）。
3. **结构化生成场景（再叠加 GBNF / JSON Schema 状态机与 `}` 确定性早停）**：严格 Schema 合规率达到 **100%**，并进一步消除 Markdown 围栏、解释废话及末尾 EOS 空跑步，显著压低端到端（E2E）长尾耗时。

