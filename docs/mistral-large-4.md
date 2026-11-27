# Mistral Large 4 适配说明

适配对象：`mistralai/Mistral-Large-4-1T-A52B` 官方 FP8 检查点。校验日期：2026-11-27。

## 数据来源

- [官方模型卡](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)。
- [ModelScope config.json](https://modelscope.cn/models/mistralai/Mistral-Large-4-1T-A52B/resolve/master/config.json)：语言模型维度、MLA、KV source、indexer 类型。
- [ModelScope params.json](https://modelscope.cn/models/mistralai/Mistral-Large-4-1T-A52B/resolve/master/params.json)：DSpark 的 3 层 backbone、depth=3 与每层 2048-token 窗口。
- [原生 consolidated 索引](https://modelscope.cn/models/mistralai/Mistral-Large-4-1T-A52B/resolve/master/consolidated.safetensors.index.json)及其中的 54 个 safetensors 分片头。
- vLLM 提交 `28a4495de85c64050b3aad39e946d02791710579`：[Mistral MLA](https://github.com/vllm-project/vllm/blob/28a4495de85c64050b3aad39e946d02791710579/vllm/models/mistral/nvidia/attention.py)、[Indexer](https://github.com/vllm-project/vllm/blob/28a4495de85c64050b3aad39e946d02791710579/vllm/models/mistral/nvidia/indexer.py)、[MLA cache spec](https://github.com/vllm-project/vllm/blob/28a4495de85c64050b3aad39e946d02791710579/vllm/model_executor/layers/attention/mla_attention.py)、[DSpark](https://github.com/vllm-project/vllm/blob/28a4495de85c64050b3aad39e946d02791710579/vllm/models/mistral/mistral_large4/nvidia/dspark.py)。

运行时仍从 ModelScope 动态读取参数和张量，不用测试快照代替网络数据。测试中的官方配置与 79 组 header 聚合快照用于离线回归；每组保留代表名称、dtype、shape、单张量 bytes 和 count，可重建全部张量的字节统计。

## 权重与切分

72 层，hidden size 6144，64 个 attention heads，128 个路由专家，TopK=4，共享专家 1 个。首层为 dense，后续 71 层为 MoE。视觉塔与多模态投影的权重全部计入并复制。

| 项目 | 精确字节数 |
|---|---:|
| 完整检查点（含 DSpark） | 1,060,548,427,328 |
| DSpark 权重 | 4,199,938,048 |
| 关闭 DSpark 的主模型 | 1,056,348,489,280 |
| 主模型单卡（TP=4、DP=8、EP=32、Shared Expert TP=1） | 48,797,506,624 |
| 启用 DSpark 后的同配置单卡 | 50,477,716,544 |

完整检查点有 56,563 个张量；逐张量 `numel × dtypeBytes` 与官方索引 `metadata.total_size` 完全一致，包含 FP8 payload、FP32 scale、BF16 非量化张量、视觉权重与 DSpark。

支持 `tok_embeddings`、`output`、`feed_forward`、`attention.wo` 等 Mistral 原生名称。路由专家按 EP 切分，Q 与 KV-B 按 Attention TP、O 按 O-Proj TP、dense MLP 按主 TP、Embedding / LM Head / Shared Expert 按各自独立 TP。MLA 输入压缩投影 KV-A、整个 DSA indexer、DSpark 的辅助 head 与 target projection 复制。独立 TP 是容量规划选项；实际运行时能否独立配置由具体引擎决定。

界面要求 EP 整除专家数，Attention / O-Proj TP 整除 head 数，Embedding / LM Head TP 整除词表，Shared Expert TP 整除专家中间维度。无效组合显示错误并停止输出总量。

## KV 与 Index Cache

采用上面链接的 vLLM 存储口径进行本地计算，不依赖上游 `kv-cache-calculator` 新版本。

- MLA 的 latent 是单份 KV，不是 GQA 的两份 K/V。所有 TP rank 复制 latent cache，不随 TP 相除；本次不建模 DCP/PCP。
- `kv_source_layers` 有 63 个独立拥有层，其余 9 层引用第 35 层。NoPE 仍保留 RoPE 槽位，因此每个 source 的 BF16 stride 是 `(512 + 64) × 2 = 1152 B/token`。
- FP8 使用 `fp8_ds_mla` packed 布局：`512 + 64 × 2 + (512 / 128) × 4 = 656 B/token`，含 BF16 RoPE 和 FP32 scale。
- 44 个 `full` indexer 各自存 key cache，`shared` 层只复用 top-k。每个 index stride 为 `128 FP8 + 4 scale bytes = 132 B/token`，在 TP 间复制，页面固定其精度。
- 稀疏注意力 top-k=2048 限制每次读取的 key 数，不限制主干 KV/Index 保留的上下文长度。
- 主缓存支持 BF16 与上述 FP8 布局。没有把通用 FP4 理想位宽当作已经验证的 Mistral cache 格式。

例如 `tokens=1024、sequences=2、DSpark=关闭`：

| 缓存 | 字节数 |
|---|---:|
| BF16 KV | 148,635,648 |
| FP8 packed KV | 84,639,744 |
| 固定 FP8 Index（含 scale） | 11,894,784 |

默认 `131072 tokens × 8 sequences`、FP8 KV 时，主缓存加 Index 为 **49,425,678,336 B**，不随普通 TP 改变。

## DSpark

DSpark 的 depth 是一次提议的 token 数，不能将 backbone 任意裁为 1/2 层。页面只提供关闭／完整启用两种状态；启用时计入完整 3 层、辅助 head、mask embedding 和 target projection。

Draft 每层窗口计为 `min(tokens, 2048 + depth 3)`，无额外 Index。Draft 缓存按 BF16 stride 1152 B/token 保守预留，与主干 KV 精度分开说明。例如 2 个序列、足够长上下文时新增 `2 × 3 × 2051 × 1152 = 14,176,512 B`。引擎若对 drafter 使用其他存储格式，实际字节数可能不同。

## 验证与范围

- `npm run lint`：通过。
- `npm test`：56 项通过，含生产构建、Pages 构建及既有模型回归。
- 前端 `app/` 范围 TypeScript 检查：通过。全仓 `npx tsc --noEmit` 仍报告原始版本已有的 `cloudflare:workers`、`Fetcher`、`D1Database` 类型缺失；对原始提交也复现了同样的三个错误。
- `node scripts/verify-mistral4.mjs`：真实网络链路读取 54 个 header，56,563 个张量精确对账；没有下载完整模型权重。
- Chrome 实际页面验证：1440px 桌面与 390px 窄屏均完成真实官方权重加载；DSpark 开关、非法 TP 报错正常，页面无 JavaScript 异常，窄屏无横向溢出。

缓存值是所选存储布局的 token payload 估算，不含页对齐、页表、缓存池空闲预留、临时 top-k 工作区。权重切分仍是框架布局估算，未在 GPU/NPU 上加载 1T 模型实测。

当前覆盖文本推理容量；视觉塔常驻权重已包含，图片输入的额外激活未专项建模。激活、HCCL、ACLGraph、CANN/PTA 与 Device OS 仍沿用原工具的 Ascend 估算，不能据此把总量视为 NVIDIA vLLM 实测值。NVFP4 官方权重版本尚未登记。
