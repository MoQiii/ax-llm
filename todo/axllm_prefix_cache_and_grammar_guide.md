# `ax-llm` 多模态 Prefix Cache 与全词表 Grammar / JSON Schema 约束采样详解指南

> **文档目的**：用通俗易懂的语言讲清楚本次合入 `ax-llm` 推理引擎的两项核心特性——**① 多模态图文/音文分离 Prefix Cache** 与 **② 全词表通用 GBNF Grammar / OpenAI JSON Schema 约束采样** 到底是什么、为什么能同时提速和解决幻觉，以及**在实际调用时满足什么输入条件才会起作用（什么写法不会起作用）**。

---

## 〇、一图看懂：这两项特性分别解决推理的哪一半问题？

任何一次大模型（含多模态 VLM）请求，在 NPU 上的执行都分为前后两个阶段：

```text
收到请求 ──▶ [阶段 1：Prefill 读题阶段] ──(吐出第 1 个字 = TTFT)──▶ [阶段 2：Decode 答题阶段] ──▶ 返回完整结果 (E2E)
             • 一次性把系统规则、图片、问题读进大脑                    • 一个词一个词往外蹦（4B 模型每蹦 1 个词约 140ms）
             • 产出一份“记忆草稿”（即 KV Cache）                     • 蹦得越长越慢；一旦格式跑偏，业务代码就解析报错
```

这两项特性正好**一前一后、互补分工**：

| 特性名称 | 作用阶段 | 核心解决什么痛点 | 带来的直接收益 |
| --- | :---: | --- | --- |
| **1. 多模态 Prefix Cache**<br>*(前缀缓存)* | **阶段 1：Prefill**<br>*(降低首字延迟 TTFT)* | 每次请求前面都有几百字一模一样的业务规则（或同一张图问多个问题），以前每帧都要把这套规则在 NPU 上重新读一遍 | 读过一次的前缀直接留存在显存里复用，**跳过重复的 NPU Prefill 分块计算**（客户场景实测 TTFT 直降 **`800 ms ~ 2200 ms`**） |
| **2. GBNF Grammar / JSON Schema**<br>*(语法状态机约束采样)* | **阶段 2：Decode**<br>*(降低总耗时 E2E + 保证 100% 格式正确)* | 模型爱加 ```` ```json ```` 围栏、多行缩进、开头闲聊解释（多蹦几十个词白耗几秒钟），还会漏字段、括号写错、判“否”时胡乱编造 `[0,0,1000,1000]` 假框 | 每一步选词前用“语法红绿灯”屏蔽一切违规词，且在根 `}` 闭合瞬间**立即交卷早停**（**100% 合法 JSON**，实测 E2E 最高缩短 **`2.4s ~ 8.0s`**） |

---

## 一、多模态图文/音文分离 Prefix Cache（前缀缓存）

### 1. 它到底是什么？（通俗原理）

#### （1）什么是 KV Cache，为什么“开头一样”就能复用？
大模型阅读输入文字和图片时，内部注意力机制遵循严格的**从左往右单向阅读（因果注意力 Causal Attention）**：
- 第 10 个词只能看见第 `1 ~ 10` 个词，**绝对看不见第 11 个词往后的任何内容**。
- 因此，只要两次请求的**前 $N$ 个 token 完全一模一样**，这前 $N$ 个 token 在 36 层神经网络里算出来的中间记忆（Key 和 Value，简称 **KV Cache**）在数学上就 **100% 分毫不差**——完全没必要再让 NPU 重算一遍！

#### （2）为什么以前一遇到图片（多模态 VLM）就不敢复用？
在多模态模型里，一张图片经过视觉编码器（ViT）后，会在文本序列里占 `192` 个（或更多）特殊占位符 `<|image_pad|>`：
- **难题**：无论是监控图 A 还是监控图 B，它们在文字 token 列表里的 ID **全都叫 `<|image_pad|>`**！如果引擎只比对 token ID，就会误以为两张不同的图“前缀一样”，把上一张图的画面记忆张冠李戴到下一张图上，造成严重识别错误。
- **旧做法**：为了安全，以前只要发现不是多轮连续追加对话，一换新请求就干脆把显存 KV 全部清零，导致图片前面的几百字固定规则每次都跟着陪葬重算。
- **现在的新做法（图文/音文特征指纹分离）**：
  引擎在缓存每个 token 的同时，给它打上一枚 **64 位媒体内容指纹**（代码见 [MultimodalPrefixCache.hpp](../src/runner/MultimodalPrefixCache.hpp)）：
  - **纯文字 token**：指纹为 `0`，只要文字 token ID 一样就能放心复用；
  - **图像 / 视频 / 音频 token**：指纹由该媒体块的**真实视觉特征向量 + `DeepStack` 多层特征 + `3D mRoPE` 空间坐标**共同计算得出。
    - 如果**换了一张新图片**：引擎在扫描到第 1 个 `<|image_pad|>` 时发现新旧指纹不同，**自动在图片起点处精准刹车**——完美保留并复用图片前面的全部纯文字（System Prompt）记忆，只对新图片和末尾问题做推理！
    - 如果**还是同一张图片**（即使是通过 Base64 重新上传、落在了不同的临时文件名）：引擎算出视觉指纹完全相同，**连同 System Prompt + 整张图片的视觉 KV 全部一起复用**，只算最后新换的那句提问！
  - 此外，引擎会自动把截断点之后残留的旧尾部 KV 定点抹零（仅耗时 `~6 ms`），确保 AX650 Pulsar2 NPU 动态量化精度与冷启动全算 **100% 逐字一致**。

---

### 2. Prefix Cache 在什么输入条件下起作用？（必读）

Prefix Cache **不需要任何额外开关**（引擎默认自动生效），但它受严格的数学与硬件分块规律支配，**必须同时满足以下 3 个输入条件**才会产生加速：

#### 条件 ①：【位置顺序】固定不变的内容必须排在最前面，变化的图片/问题排在后面！

> **核心铁律**：前缀缓存只能从第 1 个 token 开始往后连续匹配；**一旦在某个位置遇到不同的内容（比如换了一张图），该位置往后的所有文字即使一字不差，也必须全部重算**（因为排在图片后面的文字在注意力计算时需要“看着这张新图片”去理解，算出来的 KV 已经变了）。

- **✅ 100% 生效的标准推荐写法（固定规则放 `system`，变化图片放 `user`）**：
  ```json
  {
    "messages": [
      {
        "role": "system",
        "content": "任务：判定画面中是否有人正在使用手机……（此处放 300~800 字固定不变的业务规则与输出说明）"
      },
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<每帧变化的新图片>"}},
          {"type": "text", "text": "请按系统规则分析当前画面。"}
        ]
      }
    ]
  }
  ```
  *执行轨迹*：`[<|im_start|>system ... 固定长规则 ... <|im_end|>\n<|im_start|>user\n<|vision_start|>]` 这一整段在所有帧之间 100% 相同 → **全部命中 Prefix Cache！**

- **❌ 不会跨图生效的常见错误写法（没有 `system`，把图片和长规则混在同一个 `user` 里且图片在前）**：
  ```json
  {
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<每帧变化的新图片>"}},
          {"type": "text", "text": "任务：判定画面中是否有人正在使用手机……（400 字固定规则放在图片后面）"}
        ]
      }
    ]
  }
  ```
  *为什么不生效*：第 15 个 token 就遇到了新图片，公共前缀只有开头的 `<|im_start|>user\n<|vision_start|>`（不到 20 个 token），后面的 400 字规则因为排在新图片后面，无法跨图复用！
  *(注：在 `Qwen` 系列分词器中，同一个 `user` 消息内部如果先传 `image_url` 再传 `text`，图片永远排在文字前面；所以**把固定规则独立放到 `role: "system"` 是对绝大多数模型最稳妥、最通用的做法**。唯一例外是 `SmolVLM2`，其分词器不支持 `role: "system"` 会直接忽略该角色，在 `SmolVLM2` 上请把固定规则放到首轮 `user` + `assistant: "OK"` 对话对中即可触发 Prefix Cache。)*

#### 条件 ②：【长度门槛】公共前缀的长度必须达到至少 1 个 Prefill 分块（通常 `>= 128 tokens`）

- **为什么有长度门槛？**
  AX650 NPU 的 `.axmodel` 是静态图分块计算的，绝大多数模型的 Prefill 块大小 `prefill_token_num = 128`（即 NPU 每次按 128 个 token 为一整块送入计算，历史 KV 档位也是 `128, 256, 384, 512...` 整块对齐；`Qwen3.5` 的线性注意力状态快照同样在每个 128 块边界保存）。
- **向下整块对齐规则**：
  假设公共前缀有 $L$ 个 token，引擎实际能复用的 token 数是 $\lfloor L / 128 \rfloor \times 128$：
  - 若 `system` 提示词很短，只有 30 个汉字（连同模板标签共约 `35 tokens < 128`）→ $\lfloor 35 / 128 \rfloor \times 128 = 0$ → **不触发跨请求复用**（本来只有 1 块，重算也很快）。
  - 若 `system` 提示词有 `135 tokens` → 复用 **`128 tokens`**（省掉 1 整块 NPU Prefill，约省 `350 ~ 700 ms`）。
  - 若客户手机检测规则 `system` 有 `261 tokens` → 复用 **`256 tokens`**（总输入从 `453` 降到只算 `197`，从 4 块降到 2 块，**`Qwen3-VL-4B` 立省 `802 ms`，`Qwen3.5-4B` 立省 `1400 ms`**）。
  - 若是**同一张图换不同问题**，`system (261) + 图片 (192)` 公共前缀达 `453 tokens` → 复用 **`384 tokens`**（只剩最后 `58 tokens` 跑 1 块 Prefill，**`Qwen3-VL-4B` 立省 `1324 ms`，`Qwen3.5-4B` 立省 `2205 ms`**）。

#### 条件 ③：【会话连续性】缓存中存在可匹配的上一轮请求（非首帧冷启动）

| 调用场景 | Prefix Cache 是否生效？ | 说明 |
| --- | :---: | --- |
| 服务刚启动后的**第 1 次请求**（或刚执行过 `/reset`） | ❌ 首帧建缓存 | 显存还是空的，第 1 帧正常计算并自动把 KV 和媒体指纹留在显存中 |
| **第 2、3、4... $N$ 次请求**（固定 `system` + 不断换新图） | **✅ 帧帧生效** | 每次自动与上一帧比对并复用前置 `system` 块的 KV |
| **同一张图连续发第 2 个不同问题**（路径相同或 Base64 图片字节相同） | **✅ 图+文双重复用** | 自动识别图片内容未变，连同 `system` + 图像视觉 KV 一并复用 |
| 常规**多轮追加对话**（保留上一轮 `messages` 往后追加新 `user` 提问） | **✅ 全量增量复用** | 不仅复用前置 KV，连 ViT 视觉编码也直接跳过（`TTFT` 仅 `460 ~ 790 ms`） |
| 多个**不同 System Prompt** 的业务交替并发请求 | 默认单槽位会被互相覆盖；<br>**配置 `kv_cache_slots > 1` 后 ✅ 生效** | 若多路不同业务共用同一个 `axllm serve`，可在配置中调大 `kv_cache_slots`（如设为 `2` 或 `4`），引擎会自动把请求路由到前缀匹配最长的槽位 |
| 调用了 `/v1/completions` 原生文本补全接口，或传入了**多轮视频（Video）** | ❌ 自动清空隔离 | `/v1/completions` 结束后与视频请求隔离策略会主动调用 `ResetKVCache()` 保护上下文 |

#### 如何一眼确认 Prefix Cache 已经生效？
1. **看 HTTP 返回 JSON 里的 `usage` 字段**：
   - `prompt_tokens` 是本次请求的总输入长度（如 `453`），**`prefill_tokens` 是本次真正送进 NPU 计算的长度（如 `197`）**。只要看到 `prefill_tokens < prompt_tokens`，差值（`453 - 197 = 256`）就是 Prefix Cache 帮您白省掉的 token 数！
2. **看 `axllm serve` 终端日志**：
   - 会打印：`token prefix reuse: reuse KV prefix tokens=256 (prev_tokens=498 prev_kv=497) recompute_suffix=197`。

---

## 二、全词表通用 GBNF Grammar / OpenAI JSON Schema 约束采样

### 1. 这串名字里的每个词到底是什么意思？

#### （1）什么是“约束采样”（Constrained Decoding）？为什么光靠写 Prompt 没用？
在没有约束采样时，哪怕您在 Prompt 里反复强调 *“只输出 JSON！禁止输出 Markdown 代码块！判‘否’时 bbox 必须输出 `[]`！”*：
- 模型在 Decode 阶段每吐一个词，本质上是在词表（比如 151,936 个词）里看谁的概率分（Logit）最高。
- 只要模型训练语料里习惯了写 ```` ```json ````，或者 `Qwen3.5-4B` 习惯先解释一句 *“虽然画面中有一个人……”*，又或者在判 `"否"` 时 `[0, 0, 1000, 1000]` 的概率比 `[]` 高了一丁点，模型就会立刻违规！结果不仅多吐几十个废话 token（多花 `3 ~ 7 秒` NPU 时间），还经常导致下游业务 `json.loads()` 直接崩溃或误报假框。

**约束采样的做法**：在 NPU 算出 15 万个词的分数后、真正选词之前，放一台**“实时语法状态机”**：
- 当前处在回答开头第 1 个字？语法规定只能以 `{` 开头 → ```` ```json ````、`"好的"`、`"虽然"` 全部被直接屏蔽（红灯），哪怕 `{` 原本排第 2 名也会被立刻选中（绿灯）！
- 前面刚输出了 `"result": "否", ..., "bbox": `？语法里的条件分支规定此时 `bbox` 只能是空数组 `[]` → 一切数字 `[0...`、`[694...` 全部红灯屏蔽，模型**物理上只可能输出 `[]`**！
- 最后一个根右括号 `}` 刚刚吐出？状态机发现整棵语法树已经彻底闭合、后面不可能再有任何合法字符 → **当场触发确定性早停（Early Stop）**，连原本用来采样 `<|im_end|>` 结束符的最后一步 36 层 NPU Decode（约 `144 ms`）也直接省掉！

#### （2）`GBNF` 和 `OpenAI JSON Schema` 分别是什么关系？
- **`GBNF`（GGML BNF 语法规则）**：是一种通用的底层文本语法描述语言（类似“能处理嵌套括号的超级正则表达式”）。它极其灵活——不仅能限制 JSON，还能限制模型只能回答 `"是"` 或 `"否"`、只能输出特定 CSV 格式、特定控制指令等。
- **`OpenAI JSON Schema`**：是业界标准的 JSON 结构说明书（用 JSON 来规定目标 JSON 有哪些字段、各是什么类型、取值范围、条件关系）。您在实际业务中**完全不需要手写 GBNF**，只需按 OpenAI 标准传 `json_schema`，`ax-llm` 内置的编译器（[GrammarSampler.hpp](../src/runner/GrammarSampler.hpp)）会自动把它翻译成底层 GBNF 状态机并缓存起来（相同 Schema 第二次请求编译耗时为 **`0.0 ms`**）。

#### （3）什么叫“全词表通用”？
`ax-llm` 是一个支持 **33 种不同模型架构**（`Qwen2.5/3/3.5`、`Qwen3-VL`、`Qwen3-Omni`、`Gemma3/4`、`InternVL3`、`MiniCPM-V`、`PaddleOCR-VL`、`GLM5`、`Kimi`、`Phi4` 等）的通用引擎。不同模型的词表大小、编码规则完全不同，而且大模型的一个 token 往往包含多个字符（如一个 token 直接是 `{"result":`）甚至半个中文字符（UTF-8 拆分的单字节）。
- 我们的实现不绑定任何特定模型词表：在某模型首次收到语法约束请求时，自动调用通用接口 `BaseTokenizer::decode(id)` 构建该模型的**字节级词表映射（`VocabByteTable`）**，按底层 UTF-8 字节逐字节驱动下推自动机，因此 **`ax-llm` 支持的所有文本与多模态模型全部原生可用**。

---

### 2. Grammar / JSON Schema 在什么输入条件下起作用？

与 Prefix Cache 不同，**语法约束采样是“显式按需开启”的**：
- **不传约束参数时**：**完全不起作用（0 开销、0 行为改变）**，模型保持原有的自由对话能力。
- **传入以下任一参数时**：**立即对该次请求（或 CLI 当前会话）起作用**，同时支持非流式与 SSE 流式（`stream: true`）、贪心采样（`temperature: 0`）与随机采样（`temperature > 0`、`top_p`、`top_k`、`min_p`），以及思考模型（`<think>...</think>` 思考完自动切入严格语法约束）。

#### 触发方式一：HTTP `serve` 模式（在请求 JSON 中任选以下 3 种字段之一）

##### 1. 标准 OpenAI `json_schema` 模式（业务生产最推荐：锁死字段、类型与条件逻辑）
当请求体包含 `"response_format": {"type": "json_schema", "json_schema": {"schema": {...}}}` 时生效：
```json
{
  "model": "Qwen3-VL-4B-Instruct-gptq-4bit-g128-mixed_ax",
  "messages": [...],
  "max_tokens": 128,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "phone_detection",
      "strict": true,
      "schema": {
        "oneOf": [
          {
            "type": "object",
            "propertyOrdering": ["result", "confidence", "description", "bbox"],
            "properties": {
              "result": {"type": "string", "const": "是"},
              "confidence": {"type": "integer"},
              "description": {"type": "string", "maxLength": 10},
              "bbox": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}
            },
            "required": ["result", "confidence", "description", "bbox"]
          },
          {
            "type": "object",
            "propertyOrdering": ["result", "confidence", "description", "bbox"],
            "properties": {
              "result": {"type": "string", "const": "否"},
              "confidence": {"type": "integer"},
              "description": {"type": "string", "maxLength": 10},
              "bbox": {"type": "array", "maxItems": 0}
            },
            "required": ["result", "confidence", "description", "bbox"]
          }
        ]
      }
    }
  }
}
```

> **💡 编写 JSON Schema 的重要实战技巧（因果字段顺序）**：
> 大模型是从左往右生成的。像上面这样用 `oneOf` 做条件联动（`result` 决定 `bbox` 是 4 个数还是空数组 `[]`）时，**一定要通过 `"propertyOrdering"`（或 `"required"` 数组顺序）把决定分支的字段 `"result"` 排在 `"bbox"` 前面**，让模型先做出“是/否”判断，再顺理成章地被语法锁定对应的 `bbox` 格式！

当前引擎支持的 JSON Schema 关键字清单：
- **基础类型**：`"object"`、`"array"`、`"string"`、`"integer"`、`"number"`、`"boolean"`、`"null"` 及多类型数组（如 `["integer", "null"]`）
- **取值与枚举**：`"const"`（固定常量值）、`"enum"`（指定枚举列表）
- **对象约束**：`"properties"`、`"required"`（支持必填与可选字段混用）、`"propertyOrdering"`、`"additionalProperties"`（字典映射 Schema）
- **字符串与数组长度**：字符串 `"minLength"` / `"maxLength"`（如限制 `"description"` 不超过 10 个字符）；数组 `"items"`、`"prefixItems"`（元组）、`"minItems"` / `"maxItems"`（如限制 `"bbox"` 精确为 4 个整数或 `maxItems: 0` 空数组）
- **组合与引用**：`"oneOf"`、`"anyOf"`、`"allOf"`，以及内部定义引用 `"$defs"` / `"definitions"` + `"$ref"`（如 `"#/definitions/Box"`）

##### 2. 标准 OpenAI `json_object` 模式（懒人通用合法 JSON 模式）
当请求体包含以下字段时生效（无需编写具体 Schema，保证输出一定是可以被 `json.loads()` 直接解析的合法 JSON 对象，绝不出现 ```` ```json ```` 围栏和多余解释）：
```json
"response_format": {"type": "json_object"}
```

##### 3. vLLM 兼容字段：`guided_json` / `guided_grammar` / `grammar`
- 传 JSON Schema（等价于 `json_schema`）：
  ```json
  "guided_json": {"type": "object", "properties": {"ans": {"type": "integer"}}, "required": ["ans"]}
  ```
- 传自定义 GBNF 语法（适合**非 JSON 的极简分类任务**，比如强制模型只能吐 `"是"` 或 `"否"` 1 个词并立刻早停）：
  ```json
  "guided_grammar": "root ::= (\"是\" | \"否\")"
  ```

---

#### 触发方式二：CLI 命令行交互模式（`axllm run`）

在 `axllm run <模型目录>` 的 `prompt >>` 交互界面中，输入以下斜杠命令即对后续每轮提问生效：
1. 开启通用 `json_object` 约束：
   ```text
   /json
   ```
2. 开启指定 `json_schema` 约束（单行 JSON）：
   ```text
   /schema {"type":"object","properties":{"result":{"enum":["是","否"]}},"required":["result"]}
   ```
3. 关闭语法约束（恢复普通自由对话）：
   ```text
   /grammar off
   ```

---

#### 使用 Grammar / JSON Schema 时的 2 个注意事项

1. **`max_tokens` 不要设得过小**：
   语法状态机保证模型每一步都不走错路，但如果把 `max_tokens` 设成了 `10`，而一个完整合法的 JSON 至少需要 `30` 个 token 才能写完右括号 `}`，生成就会在第 10 个 token 被长度硬截断（此时响应里 `finish_reason` 为 `"length"`，JSON 未闭合）。
   - **建议**：简单分类（如 `guided_grammar: "root ::= (\"是\" | \"否\")"`）设 `max_tokens: 8~16` 即可；带坐标与描述的 JSON 对象建议设 `max_tokens: 64 ~ 256`（反正写完 `}` 就会立刻自动早停，设大一点不会多跑哪怕 1 步 NPU）。
   - **思考模型注意**：若开启了 `enable_thinking: true`，`max_tokens` 会同时包含 `<think>...</think>` 思考过程和最终 JSON，建议设为 `384 ~ 1024`。
2. **语法规则本身不要写错**：
   如果您传入了非法的 JSON Schema 或拼写错误的 GBNF（比如漏写了 `root ::=` 规则），`axllm serve` 不会崩溃也不会乱跑，而是立即快速返回 `HTTP 400 invalid_request_error` 并提示具体哪条语法规则有误。

---

## 三、最佳实践总结：在客户盒子场景如何把两者威力拉满？

在类似“监控画面手机违规检测 / 安全帽检测 / 电子围栏告警”的边缘盒子业务中，**把两项特性组合在一起使用**即可获得最大收益：

1. **输入结构上（喂给 Prefix Cache）**：
   把长达几百字的判定细则放进 `messages[0]`（`role: "system"`），每帧新抓拍的画面放进 `messages[1]`（`role: "user"`）——**让第 2 帧起的几百字规则 Prefill 耗时直接归零**。
2. **输出约束上（交给 JSON Schema / GBNF）**：
   - 如果该帧只需要先做**高速初筛（有没有人玩手机）**：传 `"guided_grammar": "root ::= (\"是\" | \"否\")"` —— 首字一出即刻早停，单帧总耗时仅 **`~1.1s ~ 1.2s`**；
   - 如果需要直接输出**带置信度、简短描述和条件 BBox 的完整告警 JSON**：传 `"response_format": PHONE_SCHEMA`（`oneOf` 条件约束）—— 既消灭 ```` ```json ```` 围栏和多余废话缩短数秒 Decode 耗时，又从数学上保证 **100% 合法 JSON、判“否”绝不幻觉出假坐标框**。
