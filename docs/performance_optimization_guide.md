# 性能优化特性与使用指南

本文档汇总 `axllm` 推理引擎内置及可配置的性能优化特性，说明各项特性的适用场景、配置参数、输入条件与最佳实践。

> 模型目录 `config.json` 与 `post_config.json` 的全量基础字段参考见 [configuration.md](configuration.md)；多槽前缀缓存设计细节见 [multi_slot_kv_cache.md](multi_slot_kv_cache.md)。

---

## 速查总表

| 特性名称 | 主要收益阶段 | 默认状态 / 开关方式 | 典型效果与适用场景 |
| :--- | :---: | :--- | :--- |
| **1. HTTP `serve` 锁外异步图像预处理流水线** | 多路并发吞吐 / 异常快拒 | **默认开启**（`server_max_concurrency = 4`；设为 `1` 关闭） | 下一帧的 Base64 解码与 CPU 图像缩放与当前帧 NPU 推理并行重叠，每请求掩盖 `95 ~ 390 ms` CPU 耗时；NPU 忙时非法请求 `< 3 ms` 返回 HTTP 400 |
| **2. 多模态图文/音文分离 Prefix Cache** | Prefill（显著降低 `TTFT`） | **默认自动生效**（需满足前置固定前缀 `>= 1` 个 Prefill 分块） | 换新图片时自动保留并复用前置 `system` 提示词 KV；同图追问时连同 `system` + 图像视觉 KV 一并复用；配合 `kv_cache_slots > 1` 支持多业务混跑 |
| **3. GBNF Grammar / OpenAI JSON Schema 约束解码** | Decode（缩短总耗时 + 100% 格式合规） | **按需开启**（HTTP `response_format` / `guided_*`；CLI `/json`、`/schema`） | 物理屏蔽 ```` ```json ```` 围栏、寒暄废话与非法字段，并在根结构闭合瞬间触发 **确定性早停（Early-Stop）** |
| **4. 视觉特征缓存控制（`AXLLM_VISION_CACHE`）** | 图像编码（ViT）与磁盘 I/O | **默认开启 `1`**（实时流/单帧不重复场景推荐设 `AXLLM_VISION_CACHE=0`） | `=1` 时同图重复请求免跑 ViT；`=0` 时在每帧均为新图的实时流场景跳过哈希计算与磁盘缓存读写开销 |
| **5. 大词表 `top_p` / `min_p` 预筛与零分配采样** | Decode（随机采样 `tok/s`） | **默认自动生效** | 在 `49k ~ 262k` 词表模型上开启自由 `top_p`（无需强绑小 `top_k`）解码吞吐提升 `1.4x ~ 4.3x`，稳态零动态堆分配，支持 `seed` 精确复现 |
| **6. 多核 NEON 图像缩放 + 高水位按需 `ResetKVCache`** | 图像前处理 + 无状态/发散重置 | **默认自动生效** | OpenMP + ARM NEON 加速图像缩放；全量重置时仅清零实际写脏的 KV 高水位区间（长上下文无状态短请求每次省 `30 ~ 67 ms`） |

---

## 一、HTTP `serve` 锁外异步图像预处理流水线

### 1. 作用原理

在多路摄像头轮询或并发调用 `axllm serve` 时，多模态请求包含 **纯 CPU 前处理阶段**（JSON/Grammar 预检、Base64 解码落盘、JPEG/PNG 解码、图像 Resize 与归一化 Patchify）与 **NPU 推理阶段**（ViT + LLM Prefill/Decode）。

开启本特性（`server_max_concurrency > 1`）后：
- 当前请求持有全局推理锁执行 NPU 计算期间，后续并发到达的请求会在**锁外提前完成参数校验、Base64 解码与 CPU 图像预处理**，并将结果放入有界引用计数暂存池；
- 内部通过独立限流锁保证任意时刻至多 **1 个** 4 线程 OpenMP 图像预处理任务与 **1 个** NPU 推理任务并行重叠，既消除请求切换间的 CPU 空泡，又防止多线程争抢 CPU 核或撑大 DDR 峰值；
- 多轮对话中位于历史 `assistant` 回复之前的旧图片会自动跳过锁外重复解码；当单客户端串行请求时无额外拷贝开销。

### 2. 配置方式与优先级

优先级从高到低为：**环境变量 `AXLLM_SERVER_MAX_CONCURRENCY` > CLI `--server_max_concurrency` > 模型 `config.json` `"server_max_concurrency"`**。

- **默认值**：`4`（取值范围 `1 ~ 16`；SD1.5 图像生成模式固定为 `1`）。
- **回退纯串行模式**：设为 `1` 时完全关闭锁外并发预取，退化为单请求串行准入。

```shell
# 1. 默认启动（自动生效 server_max_concurrency=4）
axllm serve <model_dir> --port 8000

# 2. 通过 CLI 参数指定并发准入上限
axllm serve <model_dir> --port 8000 --server_max_concurrency 4

# 3. 通过环境变量覆盖（如压测对比纯串行基线时设为 1）
AXLLM_SERVER_MAX_CONCURRENCY=1 axllm serve <model_dir> --port 8000
```

或在 `<model_dir>/config.json` 中持久化配置：

```json
{
  "port": 8000,
  "server_max_concurrency": 4
}
```

### 3. 调优建议

- **多路并发抽帧推荐保持默认 `4`**：由于单颗 NPU 为串行硬件队列，1 个在途预处理请求即可填满 NPU 间隙，`4` 同时兼顾多路健康检查/参数快检与较低的进程内存增量（约 `20 ~ 50 MB`），无需盲目调大到 `8` 或 `16`。
- **单客户端调用建议**：若上游业务本身只有一个单线程循环发请求，建议上游改为 `2 ~ 3` 个并发工作线程（或异步流水线发包），才能让下一帧的 CPU 解码缩放与上一帧的 NPU 推理真正重叠。

---

## 二、多模态图文/音文分离 Prefix Cache（前缀缓存）

### 1. 作用原理

引擎对缓存中的每个 token 同时记录 token ID 与 **64 位媒体内容特征指纹**（纯文本指纹为 `0`；图像/视频/音频指纹由视觉嵌入、`DeepStack` 特征与空间位置编码共同生成）：
- **换图不换规则**：当下一帧换了新图片但前面的 `system` 规则相同时，引擎在首个图像占位符处精准截断，**直接复用前置 `system` 文本块的全部 KV Cache**，并对截断点后的旧尾部 KV 定点清零以保持与冷启动 100% 一致的量化精度；
- **同图换问题**：当连续两次请求传入相同图片（即便通过 Base64 重新上传）且前缀相同时，**连同 `system` + 整张图片的视觉 KV 一并复用**。

### 2. 触发加速的 3 个必要条件

Prefix Cache 无需配置开关，但**必须满足以下输入结构**才会生效：

#### 条件 ①：固定不变的规则放在最前（`system`），变化的图片和短指令放在后面（`user`）

前缀匹配只能从第 1 个 token 向后连续进行；一旦先遇到新图片，排在图片后面的文字即使完全相同也无法跨图复用。

- **推荐写法（跨图 100% 命中 `system` 前缀缓存）**：
  ```json
  {
    "model": "<model_name>",
    "messages": [
      {
        "role": "system",
        "content": "你是一名边缘视觉巡检员……（将数百字固定不变的判定标准、输出规范全部放在 system 中）"
      },
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<NEW_FRAME_BASE64>"}},
          {"type": "text", "text": "请按系统规则分析当前画面。"}
        ]
      }
    ]
  }
  ```
- **不生效写法（应避免）**：不传 `system`，将图片与几百字固定规则混在同一个 `user` 消息内（在绝大多数 VLM 模板中，`user` 内的图片会排在文字前面，导致第 10 余个 token 即遇到新图片而打断前缀复用）。
  > 例外说明：`SmolVLM2` 的聊天模板不支持 `role: "system"`（会忽略该角色）；在 `SmolVLM2` 上可将固定长文本作为 `user` `content` 数组的第 1 个 `{"type": "text", ...}` 元素排在 `{"type": "image_url", ...}` 之前。

#### 条件 ②：公共前缀长度至少达到 1 个 Prefill 分块（通常 `>= 128 tokens`）

NPU `.axmodel` 按固定分块（绝大多数模型 `prefill_token_num = 128`）执行 Prefill，因此可复用的前缀长度按整块向下取整：$\lfloor L / 128 \rfloor \times 128$。
- 若 `system` 仅二三十字（`< 128 tokens`），整块对齐后为 `0`，不会触发跨请求复用；
- 若 `system` 达到 `260+ tokens`，每次请求可直接跳过 `256 tokens`（2 个整块）的 NPU Prefill 计算。

#### 条件 ③：多套不同 `system` 提示词交替请求时开启多槽位 `kv_cache_slots`

默认单槽位（`kv_cache_slots = 1`）下，两套完全不同的 `system` 提示词交替请求会互相覆盖缓存。多租户或多任务共用同一 `axllm serve` 实例时，可在 `<model_dir>/config.json` 中开启多槽位（详见 [multi_slot_kv_cache.md](multi_slot_kv_cache.md)）：

```json
{
  "kv_cache_slots": 3,
  "kv_cache_slot_location": "device"
}
```

### 3. 如何确认 Prefix Cache 已命中

1. **查看 HTTP 响应 `usage`**：对比 `usage.prompt_tokens`（总输入 token 数）与 `usage.prefill_tokens`（实际送入 NPU Prefill 的 token 数）。若 `prefill_tokens < prompt_tokens`，差值即为本次复用的前缀 token 数。
2. **查看服务端日志**：命中时会输出 `token prefix reuse: reuse KV prefix tokens=256 ... recompute_suffix=...`（多轮纯文本追问命中时输出 `reuse cached KV for text-only turn`）。

---

## 三、GBNF Grammar / OpenAI JSON Schema 约束采样

### 1. 作用与性能价值

在结构化输出、视觉告警 JSON、分类判定等场景中，开启语法状态机约束解码可同时获得两方面收益：
1. **100% 消除格式错误与冗余废话**：每步采样前由字节级下推自动机屏蔽违反语法的词元，彻底杜绝 ```` ```json ```` Markdown 围栏、前置解释寒暄、缺漏字段或非法枚举值；
2. **确定性闭合早停（Early-Stop）缩短 Decode 耗时**：一旦输出闭合根右括号 `}`（或自定义语法终结态），引擎立即结束生成，既不浪费多余缩进/换行 token，也省去最后一步采样 `<eos>` 的 NPU 前向耗时。相同 Schema 编译出的状态机会自动缓存，后续请求编译开销为 `0 ms`。

> 支持模型与模式：对引擎支持的全部文本 LLM 与多模态 VLM 通用；同时兼容非流式与 `stream: true` SSE 流式、Greedy（`temperature: 0`）与随机核采样（`top_p` / `top_k` / `min_p`），以及 Thinking 思考模型（允许先在 `<think>...</think>` 内自由推理，闭合思考标签后自动切入严格语法约束）。不传约束参数时零额外开销。

### 2. HTTP `serve` 调用方式（支持 `/v1/chat/completions` 与 `/v1/completions`）

#### 方式 A：标准 OpenAI `json_schema`（推荐用于严格字段、类型与条件联动）

```json
{
  "model": "<model_name>",
  "temperature": 0.0,
  "max_tokens": 128,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [
    {"role": "system", "content": "判断画面是否有人使用手机，只输出符合 Schema 的 JSON。"},
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<IMAGE_BASE64>"}},
      {"type": "text", "text": "请检测当前画面。"}
    ]}
  ],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "detection_result",
      "strict": true,
      "schema": {
        "oneOf": [
          {
            "type": "object",
            "propertyOrdering": ["result", "confidence", "description", "bbox"],
            "properties": {
              "result": {"type": "string", "const": "是"},
              "confidence": {"type": "integer"},
              "description": {"type": "string", "maxLength": 12},
              "bbox": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}
            },
            "required": ["result", "confidence", "description", "bbox"],
            "additionalProperties": false
          },
          {
            "type": "object",
            "propertyOrdering": ["result", "confidence", "description", "bbox"],
            "properties": {
              "result": {"type": "string", "const": "否"},
              "confidence": {"type": "integer"},
              "description": {"type": "string", "maxLength": 12},
              "bbox": {"type": "array", "maxItems": 0}
            },
            "required": ["result", "confidence", "description", "bbox"],
            "additionalProperties": false
          }
        ]
      }
    }
  }
}
```

- **已支持的 JSON Schema 关键字**：`type`（`object` / `array` / `string` / `integer` / `number` / `boolean` / `null` 及多类型数组）、`const`、`enum`、`properties`、`required`、`propertyOrdering`、`additionalProperties`、`minLength` / `maxLength`、`items`、`prefixItems`、`minItems` / `maxItems`、`oneOf` / `anyOf` / `allOf`、`$defs` / `definitions` / `$ref`。

#### 方式 B：标准 OpenAI `json_object`（无需编写 Schema，保证输出合法 JSON 对象）

```json
"response_format": { "type": "json_object" }
```

#### 方式 C：vLLM 兼容字段 `guided_json` / `guided_grammar` / `grammar`

- 直接传入 JSON Schema 对象：
  ```json
  "guided_json": {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": ["normal", "alert"]}},
    "required": ["label"],
    "additionalProperties": false
  }
  ```
- 传入自定义 GBNF 语法（极简判别场景最快方案——强制模型仅输出 `"是"` 或 `"否"` 单个词并立即早停，达到近似纯 TTFT 的极限响应速度）：
  ```json
  "guided_grammar": "root ::= (\"是\" | \"否\")"
  ```

### 3. CLI 交互模式（`axllm run`）用法

在 `axllm run <model_dir>` 的 `prompt >>` 提示符下，可使用以下斜杠命令动态开启或关闭语法约束：

```text
# 开启通用合法 JSON 对象约束
/json

# 开启指定 JSON Schema 约束（单行 JSON）
/schema {"type":"object","properties":{"result":{"enum":["是","否"]}},"required":["result"],"additionalProperties":false}

# 关闭语法约束，恢复自由文本生成
/grammar off
```

### 4. 使用注意事项

1. **条件联动字段的因果顺序**：自回归生成从左到右进行。使用 `oneOf` 让判定结果（如 `result`）决定后续字段格式（如 `bbox` 为 4 个整数还是空数组 `[]`）时，请通过 `"propertyOrdering"`（或 `"required"` 顺序）把决定分支的字段排在前面。
2. **`max_tokens` 留足闭合余量**：语法状态机在 JSON 闭合 `}` 时会自动立即停止，不会浪费多余步数；但若 `max_tokens` 过小导致未写完 `}` 就触发长度截断（`finish_reason: "length"`），输出将是不完整前缀。建议结构化 JSON 设 `max_tokens: 64 ~ 256`；若同时开启 `enable_thinking: true`，`max_tokens` 需覆盖思考文本 + 最终 JSON（建议 `512 ~ 1024`）。

---

## 四、视觉特征缓存控制（`AXLLM_VISION_CACHE`）

`VisionModule` 默认开启图像视觉编码结果缓存（内存 LRU + 可选 `vision_cache_dir` 磁盘缓存）。不同业务形态下建议按需开关：

| 业务场景 | 推荐配置 | 原因说明 |
| :--- | :--- | :--- |
| **实时摄像头抽帧 / 视频流单帧巡检 / 基准压测**（每帧都是不重复的新图片） | **`AXLLM_VISION_CACHE=0`** | 每帧图像内容均不相同，缓存命中率为 0；关闭后可直接省去每帧文件哈希计算与缓存查找/写盘开销，并避免压测时重复测图失真 |
| **同一图片多轮独立请求 / 固定图库检索问答** | 保持默认（`AXLLM_VISION_CACHE=1`） | 相同图片第二次请求直接命中内存/磁盘中的 ViT 输出特征，跳过整个图像预处理与 ViT NPU 推理 |

```shell
# 实时监控流抽帧服务推荐启动方式：关闭视觉特征缓存
AXLLM_VISION_CACHE=0 axllm serve <model_dir> --port 8000
```

相关精细化容量控制环境变量（仅在启用缓存时生效）：
- `AXLLM_VISION_MEM_CACHE_SIZE=<N>`：内存缓存图片条数上限（默认 `8`，LRU 淘汰）；
- `AXLLM_VISION_DISK_CACHE_MAX_MB=<MB>`：`vision_cache_dir` 磁盘缓存总大小上限（默认 `1024` MB）；
- `AXLLM_VISION_DISK_CACHE_MIN_FREE_MB=<MB>`：磁盘剩余空间安全阈值（默认 `300` MB，低于该值时自动跳过写盘仅保留内存缓存）。

---

## 五、默认自动生效的底层推理加速特性

以下优化已在引擎内部全局生效，**无需修改任何配置文件、启动参数或 `.axmodel` 模型文件**：

1. **大词表自由/约束核采样 `top_p` / `min_p` 对数阈值预筛与零分配解码**：
   - 在请求中使用 OpenAI 标准随机核采样（如 `"temperature": 0.7, "top_p": 0.85` 或 `"min_p": 0.05`，即使不传 `top_k` 或设 `"top_k": 0`）时，引擎通过带精确尾质量上界校验的两级对数阈值预筛、ARM64 NEON 向量化 `BF16 -> FP32` 温度融合缩放与持久化工作缓冲区，消除全词表 `std::sort` 与逐步堆内存分配；
   - 支持在请求体传入 `"seed": <整数>` 获得跨请求 100% 确定可复现的随机采样结果。
2. **多核 OpenMP + ARM NEON 图像前处理**：
   - 图像解码后的双三次/双线性缩放、通道转换与归一化自动通过多线程与 NEON SIMD 并行执行。
3. **多 Group KV 缓冲区去重与高水位按需 `ResetKVCache`**：
   - 在 `/v1/completions`、`/v1/embeddings`、无状态翻译（`HY-MT`）、单图 OCR（`PaddleOCR-VL`）以及对话历史发散自动重置时，引擎自动追踪设备端实际写脏的 token 高水位并仅清零脏区间，同时对混合线性注意力状态层（如 `Qwen3.5`、`MiniCPM-V-4.6`）与跨层 Shared-KV 层（如 `Gemma-4`）自动执行全容量安全清零。

---

## 六、典型业务场景推荐配置配方

### 场景 1：边缘盒子多路实时监控图像巡检（结构化告警输出）

1. **启动命令**：关闭单帧无收益的视觉缓存，保持默认 `4` 路锁外异步图像预处理，支持思考的模型关闭思考模式以省去思维链耗时：
   ```shell
   AXLLM_VISION_CACHE=0 axllm serve <model_dir> --port 8000 --server_max_concurrency 4
   ```
2. **请求体构造要点**：
   - 将固定业务判定规则（建议 `>= 128 tokens`）放入 `messages[0]` (`role: "system"`) 以持续命中 **Prefix Cache**；
   - 若支持思考开关（如 `Qwen3` / `Qwen3-VL` / `Qwen3.5` / `MiniCPM5`），传入 `"chat_template_kwargs": {"enable_thinking": false}`；
   - 二分类判别使用 `"guided_grammar": "root ::= (\"是\" | \"否\")"`，结构化坐标/属性输出使用 `"response_format": {"type": "json_schema", ...}`；
   - 上游客户端使用 `2 ~ 3` 个并发请求线程推送 Base64 或本地图片路径，充分利用锁外异步 CPU 图像预处理掩盖解码缩放耗时。

### 场景 2：多业务共用单模型实例（多套不同 System Prompt 混合请求）

在场景 1 基础上，于 `<model_dir>/config.json` 中增加多槽位设备 KV 缓存（槽数建议等于常用固定 `system` 模板套数，引擎会自动按剩余 CMM 核算安全上限）：

```json
{
  "kv_cache_slots": 3,
  "kv_cache_slot_location": "device",
  "server_max_concurrency": 4
}
```
