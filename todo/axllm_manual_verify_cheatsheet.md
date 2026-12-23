# AX650 板端 `axllm` 手动验证速查手册（直接复制粘贴）

> **前置约定**：在板端终端先设置工作目录环境变量 `export WORK_DIR=/path/to/board_workspace`（指向存放测试模型、`axllm` 可执行文件及 `test_images/` 的根目录），以下所有命令均可直接复制粘贴运行。

---

## 一、可执行文件、模型与测试图片路径速查

### 1. 三个版本的 `axllm` 可执行文件（用于 A/B 对照）

```bash
# 1) 最新版（含优化 01 KV 去重单清 + 优化 02 视觉多核/NEON + 优化 03 多模态 Prefix Cache + 优化 04 Grammar/JSON Schema 约束采样）
$WORK_DIR/ax_llm_qwen3_vl_4b_perf/axllm

# 2) 优化 01 基线版（仅含 KV 去重单清，commit ea06050af8a3）
$WORK_DIR/ax_llm_qwen3_vl_4b_perf/axllm.opt01_ea06050

# 3) 板端系统原始版（未做任何优化）
/usr/bin/axllm
```

### 2. 测试模型路径

```bash
# 模型 A：客户测试同款 Qwen3-VL-4B-Instruct（36 层全注意力，384x384 ViT）
$WORK_DIR/llm/Qwen3-VL-4B-Instruct-gptq-4bit-g128-mixed_conveu_ax

# 模型 B：Qwen3.5-4B 多模态（24 层线性注意力 + 8 层全注意力）
$WORK_DIR/llm/Qwen3.5-4B-AX650-GPTQ-Int4-C128-P1152-CTX2047
```

### 3. 测试图片路径（均在板端本地）

| 编号 | 分辨率 / 格式 | 预期手机判断结果 | 板端持久化绝对路径（可直接复制） |
| :---: | :---: | :---: | --- |
| 图 0 | `2560×1440` JPEG | **`是`** | `$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/04fe319f-5e50-4c4d-b40e-3aa057360b78.jpg` |
| 图 1 | `2560×1440` JPEG | **`否`** | `$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/0e903798-be24-4dd0-b592-069fd1d6e296.jpg` |
| 图 2 | `2560×1440` JPEG | **`否`** | `$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/1422ef7b-301a-423f-9cc3-6fb57b8ea445.jpg` |
| 图 3 | `2560×1440` JPEG | **`否`** | `$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/6d47d630-6d96-481b-9b88-7acd4bc0f08f.jpg` |
| 图 4 | `2560×1440` JPEG | **`是`** | `$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/a1733bdf-6121-4da4-95ef-bca02446c5b5.jpg` |
| 图 5 | `2560×1440` JPEG | **`否`** | `$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/d3d7dc6a-95ad-4b5c-9fea-0c1939a29fff.jpg` |
| 宇航员图 | PNG | 森林中三位宇航员 | `$WORK_DIR/llm/Qwen3.5-4B-AX650-GPTQ-Int4-C128-P1152-CTX2047/image.png` |

---

## 二、测试 Prompt 纯文本清单（直接复制）

### 1. 单帧简单判断 Prompt（只输出“是/否”）
```text
请判断图中是否有人正在使用手机？只回答“是”或“否”，不要输出其他任何内容。
```

### 2. 单帧复杂 BBox 检测 JSON Prompt
```text
请检测图中所有人员及手机，输出JSON数组，每项包含label和bbox_2d坐标。
```

### 3. 双图联合判断 Prompt
```text
这两张监控画面中是否有人出现？只回答“是”或“否”。
```

### 4. 图文一句话描述 Prompt（搭配宇航员 PNG）
```text
请用一句话简述这张图片里的主要内容。
```

### 5. 多轮对话与分支回退验证 Prompt（纯文本 3 步）
- **第 1 轮**：
  ```text
  请记住口令：青山7392。只需回复“已记住”三个字。
  ```
- **第 2 轮（正常追加，验证 KV 增量复用）**：
  ```text
  我刚才让你记住的口令是什么？里面的四位数字乘以2等于多少？简短回答。
  ```
- **第 2 轮替换问题（回退到第 1 轮重问，验证分支回滚重算）**：
  ```text
  把刚才口令里的两个汉字倒过来写是什么？只输出两个汉字。
  ```

---

## 三、HTTP `serve` 模式一键粘贴验证（最贴近客户真实调用）

> 建议在开发板上打开 **两个终端**：**终端 1** 跑服务端看实时日志，**终端 2** 粘贴测试请求。

### 终端 1：启动 `axllm serve` 服务端

#### 启动 `Qwen3-VL-4B-Instruct`（推荐开启 `AXLLM_VISION_CACHE=0`）
```bash
source /etc/profile
AXLLM_VISION_CACHE=0 $WORK_DIR/ax_llm_qwen3_vl_4b_perf/axllm serve \
  $WORK_DIR/llm/Qwen3-VL-4B-Instruct-gptq-4bit-g128-mixed_conveu_ax \
  --port 8080
```
*(注：若想对比原版，只需把上面的二进制路径换成 `/usr/bin/axllm` 或 `.../axllm.opt01_ea06050` 即可；停止服务按 `Ctrl+C`。)*

#### 或启动 `Qwen3.5-4B`
```bash
source /etc/profile
AXLLM_VISION_CACHE=0 $WORK_DIR/ax_llm_qwen3_vl_4b_perf/axllm serve \
  $WORK_DIR/llm/Qwen3.5-4B-AX650-GPTQ-Int4-C128-P1152-CTX2047 \
  --port 8080
```

---

### 终端 2：粘贴客户端请求（注意先执行一次免代理设置）

> 板端 `/etc/profile` 默认配了 `http_proxy`，访问本机 `127.0.0.1` 前先粘贴下面这行（当前终端只需执行一次）：

```bash
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost http_proxy="" https_proxy=""
```

#### 用例 1：单张 2K 图简单判断（测 Base64 全链路 TTFT 与 E2E）
```bash
$WORK_DIR/venv1/bin/python - << 'EOF'
import base64, json, time, urllib.request

PORT = 8080
IMG = "$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/04fe319f-5e50-4c4d-b40e-3aa057360b78.jpg"
PROMPT = "请判断图中是否有人正在使用手机？只回答“是”或“否”，不要输出其他任何内容。"

model_id = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read().decode())["data"][0]["id"]
b64 = "data:image/jpeg;base64," + base64.b64encode(open(IMG, "rb").read()).decode("ascii")
payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64}},
        {"type": "text", "text": PROMPT},
    ]}],
    "temperature": 0.0,
    "max_tokens": 16,
}
# 仅对带思考模式的模型（如 Qwen3.5 / *-Thinking）显式关闭思考；非思考 Instruct 模型无需注入 <think></think>
if "Qwen3.5" in model_id or "Thinking" in model_id:
    payload["chat_template_kwargs"] = {"enable_thinking": False}
req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
t0 = time.perf_counter()
res = json.loads(urllib.request.urlopen(req, timeout=120).read().decode("utf-8"))
e2e = (time.perf_counter() - t0) * 1000.0
print("TTFT: %.2f ms | E2E: %.2f ms | 输出: %r" % (
    res.get("usage", {}).get("ttft_ms", -1), e2e, res["choices"][0]["message"]["content"]))
EOF
```

#### 用例 2：6 张客户 2K 图连续跑 + 自动算稳态平均耗时
```bash
$WORK_DIR/venv1/bin/python - << 'EOF'
import base64, glob, json, time, urllib.request

PORT = 8080
IMGS = sorted(glob.glob("$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/*.jpg"))
PROMPT = "请判断图中是否有人正在使用手机？只回答“是”或“否”，不要输出其他任何内容。"

model_id = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read().decode())["data"][0]["id"]
need_no_think = ("Qwen3.5" in model_id or "Thinking" in model_id)
ttfts, e2es = [], []
for idx, p in enumerate(IMGS):
    b64 = "data:image/jpeg;base64," + base64.b64encode(open(p, "rb").read()).decode("ascii")
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": b64}},
            {"type": "text", "text": PROMPT},
        ]}],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    if need_no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    res = json.loads(urllib.request.urlopen(req, timeout=120).read().decode("utf-8"))
    e2e = (time.perf_counter() - t0) * 1000.0
    ttft = res.get("usage", {}).get("ttft_ms", -1.0)
    ttfts.append(ttft)
    e2es.append(e2e)
    print("[%d] %s -> TTFT=%.2f ms | E2E=%.2f ms | out=%r" % (
        idx, p.split("/")[-1][:8], ttft, e2e, res["choices"][0]["message"]["content"]))

print("稳态均值 (第2~6张): TTFT=%.2f ms | E2E=%.2f ms" % (
    sum(ttfts[1:]) / len(ttfts[1:]), sum(e2es[1:]) / len(e2es[1:])))
EOF
```

#### 用例 3：单张 2K 图复杂人员/手机 BBox JSON 检测
```bash
$WORK_DIR/venv1/bin/python - << 'EOF'
import base64, json, time, urllib.request

PORT = 8080
IMG = "$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/04fe319f-5e50-4c4d-b40e-3aa057360b78.jpg"
PROMPT = "请检测图中所有人员及手机，输出JSON数组，每项包含label和bbox_2d坐标。"

model_id = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read().decode())["data"][0]["id"]
b64 = "data:image/jpeg;base64," + base64.b64encode(open(IMG, "rb").read()).decode("ascii")
payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": b64}},
        {"type": "text", "text": PROMPT},
    ]}],
    "temperature": 0.0,
    "max_tokens": 160,
}
if "Qwen3.5" in model_id or "Thinking" in model_id:
    payload["chat_template_kwargs"] = {"enable_thinking": False}
req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
t0 = time.perf_counter()
res = json.loads(urllib.request.urlopen(req, timeout=180).read().decode("utf-8"))
e2e = (time.perf_counter() - t0) * 1000.0
print("TTFT: %.2f ms | E2E: %.2f ms\n输出:\n%s" % (
    res.get("usage", {}).get("ttft_ms", -1), e2e, res["choices"][0]["message"]["content"]))
EOF
```

#### 用例 4：`Qwen3.5-4B` 一键跑 7 组全套验证（PNG + 2K JPEG + 多轮追问 + 分支回退）
*(当终端 1 启动的是 `Qwen3.5-4B` 且端口为 `8080` 时，直接跑板端现成脚本：)*
```bash
$WORK_DIR/venv1/bin/python \
  $WORK_DIR/ax_llm_qwen3_5_4b_verify/verify_qwen35.py \
  8080 /tmp/manual_qwen35_out.json
```

#### 用例 5：【客户场景推荐】System Prompt Prefix Cache + 条件 `oneOf` JSON Schema 联合加速（6 张 2K 图）
> **关键用法**：把固定不变的长段业务规则放在 `{"role": "system", ...}`，每帧变化的图片放在 `{"role": "user", ...}`，并通过 `response_format` 传入条件 `oneOf` JSON Schema（强制 `"是"` 必输出 4 个整数坐标、`"否"` 必输出 `[]`、禁止 ```` ```json ```` 围栏并在 `}` 处立即早停）。`Qwen3-VL-4B` 与 `Qwen3.5-4B` 均可直接粘贴运行：

```bash
$WORK_DIR/venv1/bin/python - << 'EOF'
import base64, glob, json, time, urllib.request

PORT = 8080
IMGS = sorted(glob.glob("$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/*.jpg"))

SYSTEM_PROMPT = (
    "任务：判定画面中是否有人正在使用手机。只依据画面可见内容判断，不假设画面外。"
    "判\"是\"必须同时满足三条：①能看清一个具体、完整的人；②此人身上有明确手机证据（亮起的屏幕、可辨认的手机机身、手机贴耳通话、举着手机看）；"
    "③能框出这个人，bbox 必须框住该人（含手机），且 bbox 与 description 描述的是同一目标。"
    "以下一律判\"否\"并把 bbox 输出为 []：只见低头或抬手但看不到手机；人太小太远或只露出局部；"
    "玻璃幕墙、窗户、防盗网、栏杆、金属条、反光光斑、车身、树影、墙面纹理等都不是人或手机；"
    "手持相机/平板/对讲机/工具等非手机物品；无法框出具体的人；描述里出现\"未发现/无人/无法确认\"等否定结论。"
    "宁可漏报，不可误报，禁止编造坐标或目标。"
    "只输出JSON：{\"result\":\"是/否\",\"confidence\":0-100,\"description\":\"不超过10字\",\"bbox\":[x1,y1,x2,y2]}。"
    "bbox为0-1000归一化坐标，非像素值，不要输出区域顶点坐标。"
)

PHONE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "phone_detection",
        "strict": True,
        "schema": {
            "oneOf": [
                {
                    "type": "object",
                    "propertyOrdering": ["result", "confidence", "description", "bbox"],
                    "properties": {
                        "result": {"type": "string", "const": "是"},
                        "confidence": {"type": "integer"},
                        "description": {"type": "string", "maxLength": 10},
                        "bbox": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                    },
                    "required": ["result", "confidence", "description", "bbox"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "propertyOrdering": ["result", "confidence", "description", "bbox"],
                    "properties": {
                        "result": {"type": "string", "const": "否"},
                        "confidence": {"type": "integer"},
                        "description": {"type": "string", "maxLength": 10},
                        "bbox": {"type": "array", "maxItems": 0},
                    },
                    "required": ["result", "confidence", "description", "bbox"],
                    "additionalProperties": False,
                },
            ]
        },
    },
}

model_id = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read().decode())["data"][0]["id"]
need_no_think = ("Qwen3.5" in model_id or "Thinking" in model_id)
ttfts, e2es = [], []
for idx, p in enumerate(IMGS):
    b64 = "data:image/jpeg;base64," + base64.b64encode(open(p, "rb").read()).decode("ascii")
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": b64}},
                {"type": "text", "text": "请根据系统规则分析当前画面并输出JSON。"},
            ]},
        ],
        "temperature": 0.0,
        "max_tokens": 128,
        "response_format": PHONE_SCHEMA,
    }
    if need_no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    res = json.loads(urllib.request.urlopen(req, timeout=180).read().decode("utf-8"))
    e2e = (time.perf_counter() - t0) * 1000.0
    ttft = res["usage"]["ttft_ms"]
    ptok = res["usage"].get("prefill_tokens", -1)
    ctok = res["usage"].get("completion_tokens", -1)
    out = res["choices"][0]["message"]["content"]
    json.loads(out)  # 100% 合法 JSON 校验
    ttfts.append(ttft)
    e2es.append(e2e)
    print("[%d] %s | prefill=%3d | gen=%2d | TTFT=%7.2f ms | E2E=%7.2f ms | %s" % (
        idx, p.split("/")[-1][:8], ptok, ctok, ttft, e2e, out))

print("\n首帧冷启动 TTFT=%.2f ms -> 第2~6帧 Prefix Cache 稳态均值: TTFT=%.2f ms | E2E=%.2f ms" % (
    ttfts[0], sum(ttfts[1:]) / 5.0, sum(e2es[1:]) / 5.0))
EOF
```

#### 用例 6：同一张 2K 图连续换不同问题（验证 System + Image 视觉 KV 全量复用）
```bash
$WORK_DIR/venv1/bin/python - << 'EOF'
import base64, json, time, urllib.request

PORT = 8080
IMG = "$WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/a1733bdf-6121-4da4-95ef-bca02446c5b5.jpg"
SYS = "你是一个智能安防视觉分析助手，请严格依据画面如实作答，输出JSON对象。"

model_id = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models").read().decode())["data"][0]["id"]
need_no_think = ("Qwen3.5" in model_id or "Thinking" in model_id)
b64 = "data:image/jpeg;base64," + base64.b64encode(open(IMG, "rb").read()).decode("ascii")

for i, q in enumerate([
    "画面中有人在使用手机吗？输出{\"phone\": true或false}",
    "画面中总共有几个人？输出{\"person_count\": 整数}",
]):
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": b64}},
                {"type": "text", "text": q},
            ]},
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "response_format": {"type": "json_object"},
    }
    if need_no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    res = json.loads(urllib.request.urlopen(req, timeout=120).read().decode("utf-8"))
    e2e = (time.perf_counter() - t0) * 1000.0
    print("Q%d: prefill_tokens=%s | TTFT=%.2f ms | E2E=%.2f ms | out=%s" % (
        i + 1, res["usage"].get("prefill_tokens"), res["usage"]["ttft_ms"], e2e,
        res["choices"][0]["message"]["content"]))
EOF
```

---

## 四、命令行交互模式 `axllm run` 手动验证（无需开双终端）

如果您只想单终端交互式输入图片与 Prompt：

```bash
source /etc/profile
AXLLM_VISION_CACHE=0 $WORK_DIR/ax_llm_qwen3_vl_4b_perf/axllm run \
  $WORK_DIR/llm/Qwen3-VL-4B-Instruct-gptq-4bit-g128-mixed_conveu_ax
```

进入 `prompt >>` 交互提示符后，依次按提示粘贴：
1. 输入 `/image`（或按界面提示输入图片路径）：
   ```text
   $WORK_DIR/ax_llm_qwen3_vl_4b_perf/test_images/04fe319f-5e50-4c4d-b40e-3aa057360b78.jpg
   ```
2. 输入 Prompt：
   ```text
   请判断图中是否有人正在使用手机？只回答“是”或“否”，不要输出其他任何内容。
   ```
3. **在 CLI 交互模式中开启 JSON / JSON Schema 约束采样**（可选）：
   - 开启通用合法 JSON 对象约束：
     ```text
     /json
     ```
   - 或开启自定义单行 JSON Schema 约束：
     ```text
     /schema {"type":"object","properties":{"result":{"enum":["是","否"]}},"required":["result"]}
     ```
   - 关闭语法约束：
     ```text
     /grammar off
     ```
4. 输入 `/reset` 可清空对话历史，输入 `/exit` 或 `Ctrl+C` 退出。

---

## 五、服务端日志关键指标与 CMM 显存核查速查

1. **看服务端单次请求耗时拆分**（终端 1 日志中每次请求结尾会打印）：
   - `ttft: 1084.09 ms (prepare=372.33 ms, text=711.16 ms)`
     - **`prepare`（即 `ttft_prepare`）**：KV 清零 + CPU 图像解码/缩放/Patchify + ViT NPU 编码耗时（原版 `~920 ms` → 优化 01 `~530 ms` → **优化 01+02 `~372 ms`**）。
     - **`text`（即 `ttft_text`）**：LLM 文本/视觉融合 Prefill NPU 耗时（179 tokens 稳定约 `711 ms`）。
2. **随时检查板端 CMM 显存是否干净释放**：
   ```bash
   grep -E "total size|used|remain" /proc/ax_proc/mem_cmm_info
   ```
   *(无 `axllm` 运行时的空闲基线应为 `used=268MB, remain=9971MB`。)*
