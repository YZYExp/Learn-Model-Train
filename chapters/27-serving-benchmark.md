# 部署实践：怎样设计可信的推理压测

「模型每秒多少 token」不是完整的性能结论。用户等待首字出现、后续生成和任务完成；运营者关心目标成功率下，多少请求能在时限内完成、每次成功花多少钱。这里的数字均为假设，**本书环境没有运行 GPU 服务压测**。

## 固定比较合同

比较部署方案时记录权重与量化版本、tokenizer 和聊天模板、system prompt、工具定义、输入集合、输出上限、采样参数、请求到达方式及可用硬件。记录引擎版本、驱动、GPU、网络拓扑、启动参数和模型哈希。量化改变权重时要同时验证质量；引擎对 EOS 或 tokenizer 的处理不同，输出 token 数也可能变化。

构造代表性请求集：例如 60% 为 2k 输入/256 输出、30% 为 8k/512、10% 为 32k/1024。**这只是教学分布，实际分布来自业务统计。**混合平均值可能掩盖长请求的尾延迟，应分别报告各桶和整体的样本数、成功率及延迟分位数；系统提示和工具 schema 也要计入 token。

## 四种时间，两种吞吐

- **TTFT**：客户端发出请求到收到第一个生成 token；包含网络、排队和 prefill。要明确第一个事件的定义。服务端 prefill 时间不是客户端 TTFT。
- **后续 token 延迟**：相邻生成 token 间隔；代理把多个 token 打包到一个事件时，客户端观测值会受到影响。
- **端到端延迟**：提交到结束，包括排队、生成和网络；HTTP 成功还需结合生成终止原因判断。
- **排队等待**：服务端接收至调度开始的时间，应分别观察长短请求与 p50/p95/p99。
- **输出 token/s**：整个观测区间输出 token 总量除以区间长度，不能把时间窗口不同的每请求速度简单相加。
- **goodput**：可定义为每秒既成功又满足预设延迟及质量门槛的请求数；分子、分母与门槛必须明确。

vLLM 提供 Prometheus 指标，其名称和定义可能随版本变化；应用端 TTFT 仍需客户端测量。[vLLM 指标](https://docs.vllm.ai/en/latest/design/metrics/)

## 闭环、开环与缓存

闭环压测固定客户端数，每个客户端等响应后才发下一条；服务变慢时请求产生速度也下降。开环压测按预设到达率发送，较易暴露队列堆积，但需要设置超时和停止条件，避免无界积压。两种方法都要记录实际到达率，不能只写「并发 16」。

从低负载逐步增加请求率；每档包含预热、稳定观察和排空。记录成功率、超时、队列、TTFT、端到端时延、KV 缓存和 GPU 利用情况。按长度分桶报告；p99 基于很少请求时会大幅波动。发生 OOM、错误率超标或 p95 超过门槛时停止加压。分别测试冷启动、模型热启动、前缀缓存冷和缓存热。

前缀缓存需要可复用的相同 token 前缀；模板、工具 schema 或 tokenizer 变化都可能影响命中。对照冷缓存和预热后同分布负载，记录命中率、缓存占用和 TTFT；租户隔离需按引擎及网关配置核验。[vLLM 前缀缓存](https://docs.vllm.ai/en/latest/design/prefix_caching/)

## 成本与质量一起看

假设方案 A 每小时 4 美元，在时限内成功处理 800 个任务，服务成本为 `4 / 800 = 0.005` 美元/成功任务；方案 B 每小时 3 美元，只成功 450 个，成本约 `0.0067` 美元/成功任务。此例忽略闲置、重试和网关成本，只说明为什么不能单看每小时价格。

在代码 Agent 场景，格式合法率只衡量接口；还要用隔离测试与副作用检查评估实际任务。比较量化前后结果时保存每题成功、失败原因、token 和延迟，按同一任务配对分析回归。最终归档硬件、软件、模型与数据版本、负载分布、采样、缓存状态、原始结果、成本和失败样本；不要只保存一张最高吞吐截图。

## 6. 从一次压测走完整个流程

假设团队的服务接受 OpenAI 兼容的聊天请求，目标是在 95% 的请求上首个可见文本不超过 2 秒、完整回答不超过 20 秒。这里的阈值只是例子，不代表任何模型或 GPU 的能力。先定义成功：HTTP 请求成功、SSE 正常结束、回答非空、满足结构约束且独立验证通过。没有通过质量验证的回答，即使延迟再低，也不能算达标。

```mermaid
flowchart TD
 A[固定模型和请求集] --> B[连通性及输出验证]
 B --> C[预热并记录缓存状态]
 C --> D[逐档增加到达率]
 D --> E[记录所有请求和失败]
 E --> F[按负载桶分析分位数]
 F --> G[质量校验与成本]
 G --> H{满足服务门槛}
 H -->|是| I[复测并确定容量]
 H -->|否| J[定位队列或计算瓶颈]
 J --> D
```

准备阶段应把客户端和服务端放在固定位置，记录连接是否经过网关、TLS、重试、负载均衡；客户端所在机器的 CPU 或网络不足，也可能是瓶颈。先用小流量检查请求格式、服务模型名称、`finish_reason` 和输出；之后预热，明确从第几个请求开始统计。压力结束时等待在途请求完成，或者把未完成请求记为超时/截断；不能直接丢弃这些慢请求，否则尾延迟会虚假地变好。

每档至少记录计划到达率、实际发出速率、成功与失败数、客户端限流等待、服务端队列、TTFT、输出间隔和端到端延迟。为了避免「到达率过高时，负载生成器自己排队但计时只从真正发送开始」造成偏差，**同时记录计划发送时间、真正发送时间和完成时间**。计划时刻到真正发送的差是客户端排队；真正发送到结束是服务侧及网络时延；计划时刻到结束包含客户端积压。限并发的负载生成器在高压下不再严格等价于无限并发的开环到达过程，应报告其上限与实际发出率。[vLLM 基准工具对请求率、并发上限及客户端排队的说明](https://docs.vllm.ai/en/v0.31.0/benchmarking/cli/)

### 6.1 用成熟工具先得到可复核基线

下面是官方 `vllm bench serve` 接口风格的示例：在**单独的压测客户端**运行，服务事先已启动并确认能接受对应请求。变量中的模型必须与服务端的 model alias 一致；若基准工具需要下载或读取 tokenizer，应预先准备相同版本。命令为教学示例，**未在本书环境进行 GPU 服务实测**，参数请先按所用 vLLM 版本的 `vllm bench serve --help` 核验。[vLLM v0.31 基准说明](https://docs.vllm.ai/en/v0.31.0/benchmarking/cli/)

```bash
# 指向自己的服务和模型；先确认 curl 可访问且服务返回正确模型名。
BASE_URL=http://127.0.0.1:8000
MODEL=/path/to/the/same-model

# 只用于验证工具、容量轮廓和参数；随机数据不代表真实业务质量。
vllm bench serve \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 128 \
  --num-prompts 200 \
  --request-rate 1 \
  --max-concurrency 16 \
  --seed 42 \
  --save-result
```

有限 `--request-rate` 控制计划到达率；`--max-concurrency` 控制客户端在途上限。实际到达率会受客户端积压和系统资源影响，不应把参数值当成实际吞吐。重复运行不同到达率，例如 0.5、1、2、4 请求/秒，期间不改模型和数据分布；随机数据只用于可控压力，生产结论需换成脱敏、授权且按业务分层的请求集。随机输入也可能改变缓存命中和生成长度，因而无法替代真实工作负载。结果存档要包含命令、版本、原始输出和错误；具体结果文件名和数据集格式以所用版本为准。

### 6.2 用一条请求校验计时边界

不同服务的第一个流式事件可能只包含角色、空字符串或工具调用信息。以下是**客户端首个可见文本事件时间**的最小探针，不把它声称为服务端首 token，更不把事件数当成 token 数。只依赖 Python 标准库。它面向本机、OpenAI 兼容、以 SSE 推送 `choices[].delta.content` 的服务；其他协议、reasoning 字段或工具调用需要单独适配。[OpenAI streaming 事件格式说明](https://platform.openai.com/docs/guides/streaming-responses)；[vLLM 指标口径](https://docs.vllm.ai/en/latest/design/metrics/)。

```python
# 保存为 first_content.py。运行前设置 MODEL 为服务端实际的 model alias。
import json
import os
import time
import urllib.request

url = os.environ.get("URL", "http://127.0.0.1:8000/v1/chat/completions")
model = os.environ["MODEL"]
body = json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "请用一句话说明 KV cache。"}],
    "stream": True,
    "max_tokens": 64,
}).encode("utf-8")
req = urllib.request.Request(url, data=body,
                             headers={"Content-Type": "application/json"})
start = time.monotonic()  # 包含连接、请求与网络；先于 HTTP 发送
first_content = None
completed = False
with urllib.request.urlopen(req, timeout=60) as response:
    event_data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith(":"):  # SSE 注释/心跳
            continue
        if line.startswith("data:"):
            event_data.append(line[5:].lstrip())
            continue
        if line or not event_data:
            continue
        payload = "\n".join(event_data)
        event_data = []
        if payload == "[DONE]":
            completed = True
            break
        obj = json.loads(payload)
        for choice in obj.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if isinstance(content, str) and content and first_content is None:
                first_content = time.monotonic()
end = time.monotonic()
print(json.dumps({
    "first_content_ms": None if first_content is None else round(1000*(first_content-start), 1),
    "end_to_end_ms": round(1000*(end-start), 1),
    "done_received": completed,
}, ensure_ascii=False))
```

运行：`MODEL=实际模型名 python first_content.py`。这里 HTTP 错误、超时或断流应由压测框架作为**失败结果**记录；示例为了突出计时边界让异常直接报出。`[DONE]` 未收到时不能算完整成功；空回答可能是合法工具调用，也可能是错误，需要按任务合同判断。`urlopen` 的 timeout 不是严格的整个请求墙钟 deadline；生产压测还需要独立的总时限、并发管理、响应大小限制和认证，不能把此探针误认为完整基准客户端。每个输出事件可能包含零个或多个 token，服务端使用了缓冲或代理合包时更是如此，因此不能用事件数量计算 token/s 或精确 ITL。

### 6.3 分位数和失败率应同时报告

假设 100 个请求中 10 个超时，剩余 90 个成功且都在 1 秒以内。如果只对成功请求计算 p95，读者会看到很好看的值，但这不是「95% 的所有请求在 1 秒内完成」。必须同时报 `90/100` 成功、10% 超时，给出成功子集的延迟分位数并说明其条件；判断「所有请求中多少比例在阈值内完成」应把超时和失败纳入分母。超时请求的真实完成时间未知，不能随意用 timeout 值代替完整延迟再宣布准确的 p99。

样本量和波动同样重要。100 个请求的 p99 由尾部极少数样本决定；多次独立运行并报告每次结果、持续时间、流量稳定性和失败原因，比只挑最好的一次更可靠。不要对各个副本的 p95 求平均冒充全局 p95：应聚合原始样本或使用适合聚合的直方图，再计算；Prometheus 对摘要和直方图的聚合语义也不同。[Prometheus histograms](https://prometheus.io/docs/practices/histograms/)

为了让报告可以复算，建议为每个请求保存至少如下字段：`request_id`、计划时刻、发送时刻、首个可见内容时刻、完成或超时时刻、输入/输出 token 计数来源、HTTP 状态、终止原因、质量验证结果、负载桶和缓存组。不要默认记录原始敏感 prompt；必要时保存脱敏后的样本 ID 和可追踪版本。所有时间戳应注明时钟与时区，计算耗时优先使用同一进程的单调时钟；跨机器绝对时间不能直接相减，除非明确评估过时钟同步误差。

## 7. 三次常见的错误诊断

**吞吐看起来提高，成功率却下降。** 先检查限流、超时、服务端 429/503、输出长度和生成终止原因。丢弃失败或将较短输出计作成功，都可能让 token/s 或成功子集延迟看起来变好。查看每档实际发出、完成、失败和在途请求数量，确认是否已进入不稳定积压区。

**热缓存首字很快，换一批请求就变慢。** 对比 token 化后的共同前缀、缓存命中率和预热状态；压测时相同问题反复出现，可能产生线上并不具备的共享前缀。即使同一条请求内无显式缓存，基准运行中的不同请求也可能互相复用前缀；冷测试需确认对应引擎实际的清理方式，而不是简单重启客户端。[vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)

**GPU 利用率高，但 p95 一直变差。** 利用率不是模型质量或单请求延迟。对齐时间线，查看请求排队、输入长度、KV cache 容量、输出长度和缓存回收；若到达率超过完成率，排队会不断增加。适度降低到达率或增加副本是容量验证手段，不等同于已经找到了内核性能瓶颈。训练和部署时同样要防止用单个数字替代完整目标。
