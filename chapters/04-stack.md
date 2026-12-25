# 04 训练工程栈：一次任务穿过哪些系统

当团队说「用某个框架训练」，经常把训练算法、模型实现、分布式通信和资源调度混成一个名称。实际一次训练要把数据转成 batch，加载模型，计算损失与梯度，更新和保存参数；多卡还要对齐不同进程的计算。框架可以组合使用，但组合后仍要为数据、版本和恢复负责。

## 4.1 跟随一次监督微调

假设任务是让代码助手按问题和检索结果选取待读文件。我们已有一批分仓库划分的数据，以及基础模型权重。一次单卡训练的真实路径如下：

```mermaid
flowchart TD
 A[样本与版本清单] --> B[模板和 tokenizer]
 B --> C[labels 与 collator]
 C --> D[模型前向与 loss]
 D --> E[反向与优化器]
 E --> F[检查点]
 F --> G[独立任务评测]
 G -->|错误分析| A
```

图 4-1：原创示意。每个箭头都代表一份合同：输入格式、版本、掩码和可恢复状态要能追溯。

样本经过聊天模板与 tokenizer 后，得到 `input_ids`、注意力掩码和目标 `labels`；collator 将变长样本组批并为不参与损失的位置填入忽略标记。模型产生 logits，训练器计算目标位置上的损失，反向传播，再由优化器更新权重。以上任何环节都能在程序不报错时产生错误结果：例如模板多加一轮助手标记、把所有标签屏蔽，或让 padding 参与损失。训练前应打印实际 token 和有效标签，训练后用目标模板做独立生成评估。

Transformers 提供模型、tokenizer 和训练基础组件；PEFT 管理 LoRA 等参数高效适配；TRL 为 SFT、偏好与 RL 方法提供训练器。它们不是互斥的方案：例如 TRL 的训练器可以使用 Transformers 模型，再通过 PEFT 训练适配器。[Transformers 训练指南](https://huggingface.co/docs/transformers/training)；[PEFT](https://huggingface.co/docs/peft/index)；[TRL](https://huggingface.co/docs/trl/index)。

## 4.2 数据、目标、执行器与服务引擎分层

| 层 | 主要责任 | 典型组件或产物 | 不能代替什么 |
| --- | --- | --- | --- |
| 数据 | 来源、清洗、分组、token 与目标 mask | JSONL/Parquet、tokenizer、数据清单 | 数据数量不能证明标签正确 |
| 模型与方法 | 前向、loss、SFT/DPO/RL 目标、适配器 | Transformers、PEFT、TRL | 方法名称不能保证模型质量 |
| 分布式 | 数据或模型状态跨设备放置与同步 | PyTorch DDP/FSDP、DeepSpeed | 分片不自动保证数据和损失语义正确 |
| 资源与编排 | 启动进程、选择节点、分配存储与网络 | `torchrun`、作业调度器、容器 | 启动成功不等于恢复状态完整 |
| 生成与环境 | 在线生成候选，运行任务并计算反馈 | vLLM 等生成引擎、任务执行器 | 生成引擎不是 RL 优化器或验证器 |
| 评估与交付 | 独立评估、导出、上线监控 | 任务测试集、适配器、推理服务 | 训练 loss 不等于产品成功率 |

例如在线 RL 中，vLLM 可以生成候选，verl 等框架组织训练及与生成组件的配合；测试环境计算结果。三者分别回答「生成了什么」「如何更新策略」「行为结果如何」，需要确认模型版本同步和生成 token 的一致性。[vLLM 的 RLHF 集成说明](https://docs.vllm.ai/en/latest/training/rlhf/)；[verl 文档](https://verl.readthedocs.io/en/latest/)。具体接口按固定版本核对。

## 4.3 从一张卡到多张卡：先算内存，再选拆分方式

训练显存包括基础权重、可训练参数的梯度与优化器状态、激活和工作区。假设一个 7B 模型的全部参数和梯度各用 2 字节，Adam 两个矩各用 4 字节，忽略其他状态，静态部分约 `7 × 10^9 × (2+2+4+4) = 84 × 10^9` 字节，约 78.2 GiB；若实现保留 FP32 主权重，还会增加。这个示例**不是实际显存预测**：激活、量化、参数冻结、临时 buffer、optimizer 实现和分片都会改变结果。

| 场景 | 先检查 | 候选方案 | 主要权衡 |
| --- | --- | --- | --- |
| 单卡 | 权重能否加载、最长样本的峰值内存 | LoRA、降低 micro-batch、激活重计算 | 可能增加计算或限制可训练参数 |
| 模型能放入每张卡 | 有效 batch 与数据分片 | DDP 数据并行 | 每卡保留副本，需要同步梯度 |
| 模型状态放不下 | 参数、梯度和 optimizer 哪部分占用大 | FSDP 或 ZeRO 状态分片 | 减少常驻状态，增加通信及临时聚合峰值 |
| 单层或总模型仍过大 | 模型实现、GPU 间网络、层与序列分布 | TP、PP、CP、MoE 的 EP | 通信、空泡和实现复杂度增加 |

DDP 各副本处理不同样本并同步梯度；FSDP 在数据并行组内分片参数、梯度和优化器状态，计算相应模块时收集所需参数，梯度再归约并分片。分片粒度影响峰值显存和通信次数，预取和是否在前向后重新分片也影响时间和内存。[PyTorch FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)；[fully_shard API](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)。

ZeRO 的不同阶段依次对优化器状态、梯度和参数进行分片；不要把某个阶段数字当作吞吐保证。具体组合还可能使用 CPU 或其他存储卸载，必须衡量带宽与同步代价。[DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)。Megatron Core 与 TorchTitan 则提供不同的模型实现和多维并行设施；其模型支持、权重转换和恢复流程应按照版本与实际硬件检查。[Megatron 并行指南](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)；[TorchTitan](https://github.com/pytorch/torchtitan)。

## 4.4 有效 batch 的一个常见误判

假设单机 4 GPU 采用纯数据并行，每个副本一次处理 2 条样本，每 8 个 micro-batch 更新一次，那么有效全局样本批量为 `4 × 2 × 8 = 64`。若同样的 4 张卡改成 2 路张量并行、2 个数据并行副本，其余条件相同，则全局样本批量为 `2 × 2 × 8 = 32`，因为张量并行的两张卡共同处理同一个副本的样本，而不是两份不同样本。框架可以采用不同的进程布局，但计算时必须使用真正的数据并行副本数。[Megatron 并行指南](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)

样本长度不等时，相同的样本 batch 不等于相同的有效目标 token 数。若各 rank 各自对有效 token 求平均，再对 rank 等权平均，长短不同的 rank 权重可能不正确。见[底层计算的可运行练习](17-computation-depth.md)和 [Accelerate 关于 token 归一化的说明](https://huggingface.co/docs/accelerate/main/usage_guides/gradient_accumulation)。迁移到另一个训练框架时，先比较模板、labels、packing 与 loss 归一化，再比较速度。

## 4.5 产物、恢复与工程验收

训练完成时至少区分三类产物：**基础模型与配置**；**LoRA 等适配器或完整模型权重**；**完整训练检查点**。仅有适配器或导出的推理权重通常不包含优化器、学习率、随机数和数据读取位置，因此不能假设它可以原样续训。反过来，分片训练检查点可能需要转换才可交给目标推理引擎。[PEFT 检查点说明](https://huggingface.co/docs/peft/developer_guides/checkpoint)；[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)。

先执行小规模恢复演练：固定数据和种子，训练若干步，保存，停止，再恢复；核对更新步数、学习率、优化器状态、数据位置及合理的 loss 连续性。多卡浮点归约与非确定性操作可能使结果不逐位一致，出现明显偏差时应排查是否漏加载状态。正式长任务应记录模型和数据版本、环境镜像、训练 token、峰值显存、有效吞吐、检查点与评测结果。

最后用目标引擎做独立任务评估，并保留 tokenizer、模板和生成设置。工具链选择不是一次性决定：单卡小模型把合同调正确后，再依据瓶颈扩到多卡；迁移方案时先验证同一问题和语义，再讨论速度。相关可操作示例分别见 [Hugging Face 工作流](18-hf-workflow.md)、[单卡、多卡和集群](21-scale-recipes.md)、[NeMo/Megatron](19-nemo-megatron-workflow.md) 和 [verl](20-verl-workflow.md)。以上计算是教学估算，未在本书环境实测 GPU 训练。
