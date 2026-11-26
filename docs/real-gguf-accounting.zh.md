# 本期交付：真实 GGUF 解析与张量级内存核算

## 核对结论

原主线 `bc61cdb` 已经实现了单文件 GGUF v2/v3 目录读取、按真实张量类型核算 payload，以及固定 llama.cpp 后端规则下的单 GPU + CPU 规划。它不是只按参数量乘以平均 bit 数的计算器。缺的是分片完整性校验、跨文件核算、与真实混合量化/混合架构模型的新增对照，以及能直接回答「这些字节在哪里」的汇总账本。

## 现在可以怎么用

```sh
# 单文件或任意一个标准命名分片；其他分片放在同目录
moon run src/cmd/llmcalc --target native -- inspect /models/model-00002-of-00003.gguf --json

# 仅对受支持的 dense llama / qwen2 生成单 GPU + CPU 规划
moon run src/cmd/llmcalc --target native -- plan /models/model-00001-of-00003.gguf \
  --vram 16GiB --ram 64GiB --context 8K --json
```

- **解析**：只读元数据和张量目录，不加载权重内容。分片按文件名及 `split.*` 元数据组装，核对编号、文件版本、声明的总张量数和跨分片重名；任一分片缺失、截断或编号不符就报错，不生成半套账本。
- **核算**：对每个张量按实际 GGML 类型的块长度与块字节数计算，不拿模型标签（如 Q4_K_M）统一估整模。输出全模型、各分片、各存储类型和各 `blk.N` 名前缀的张量数、存储元素数和 payload。没有 `blk.N` 前缀的张量归 `non_block`，不猜它是 embedding 还是其他组件。
- **对账**：文件字节 = 文件头及数据段对齐 + 张量 payload + 数据段其他字节（空隙/填充/尾部数据）。不能识别的类型保留为未知，整模 payload 和数据段其他字节不报假精度。每个张量的 `file_index` 指定偏移所属文件；分片没有全局 `data_offset`。
- **规划**：可用完整的分片账本复用原来的单 GPU + CPU 路径。GPU/CPU 权重与 tied-output 副本是按张量计算；KV、运行时预留、启动峰值是另外的预算。不能把文件大小、权重 payload、后端缓冲和进程整体占用混成一个数。

## 实测证据

| 模型 | 真实张量 | 精确 payload | 单文件实际读入目录字节 | 验证范围 |
| --- | ---: | ---: | ---: | --- |
| 官方 Qwen2.5-0.5B-Instruct Q4_K_M | 291 | 485,452,288 B | 2,446,787 B | 单文件和 3 分片逐项核对；3 种放置请求输出完全一致 |
| Unsloth Qwen3.5-0.8B Q4_K_M | 320 | 521,555,200 B | 3,996,169 B | 单文件和 3 分片逐项核对；仅权重盘点，不生成运行规划 |

两份原始文件和其分片各核对一遍，合计 **1,222 次张量描述符对照**（611 个不同张量）。名称、形状、实际类型、元素数、payload 与文件内偏移均和固定版本上游 GGUFReader 一致。分片由固定版本的官方 `llama-gguf-split` 从原始 GGUF 生成，不是另两个额外模型。Qwen2.5 的三个放置请求是 CPU-only、仅卸载输出和自动选最大可卸载层数；这些是计算结果，不是假装在 GPU 上实际运行了三次。同一固定版本的 llama.cpp 对 Qwen2.5 单文件和分片各运行两个 context（128、512），共 **4/4 次**通过：权重与已分配 FP16 KV 预期在后端两位小数 MiB 日志的舍入范围内。

- [Qwen2.5 目录对照](../examples/validation/real-gguf/qwen25-split.json)
- [Qwen3.5 目录对照](../examples/validation/real-gguf/qwen35-split.json)
- [Qwen2.5 单文件 CPU 后端](../examples/validation/real-gguf/qwen25-cpu.json) · [分片 CPU 后端](../examples/validation/real-gguf/qwen25-split-cpu.json)。后者记录的是入口分片哈希；其余分片哈希见目录对照报告。

## 复现

1. 按 [工具链说明](toolchain.md) 构建项目，得到 `_build/native/release/build/cmd/llmcalc/llmcalc.exe`。
2. 从 [Qwen 官方固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) 或 [Unsloth 固定版本](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf) 下载，按报告中的 SHA-256 核验。仓库不分发权重。
3. 用本项目[固定的 llama.cpp 提交](https://github.com/ggml-org/llama.cpp/tree/88aaf325a7026ac1127d0897394b0a3d6413dc2a) 构建 `llama-gguf-split`；Python 对照环境参见 [backend-validation](backend-validation.md)。以 Qwen2.5 为例：

```sh
llama-gguf-split --split-max-tensors 120 qwen2.5-0.5b-instruct-q4_k_m.gguf qwen2.5
python3 scripts/compare_split_gguf.py \
  --calculator _build/native/release/build/cmd/llmcalc/llmcalc.exe \
  --gguf-python /path/to/llama.cpp/gguf-py \
  --original qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --shard qwen2.5-00001-of-00003.gguf \
  --shard qwen2.5-00002-of-00003.gguf \
  --shard qwen2.5-00003-of-00003.gguf \
  --verify-plan --output qwen25-split-new.json
```

Qwen3.5 用相同流程但不加 `--verify-plan`。合成测试额外覆盖未知类型、分片缺失、跨文件重名、截断、分片元数据冲突、文件空隙和 tied-output，见 `scripts/verify_gguf.py`。

## 本期明确不做

- **多 GPU**（包括 layer/tensor split、每卡预算、跨卡通信）和统一内存规划。**磁盘分片不等于多 GPU。**
- Qwen3.5、MoE、MLA、滑窗或混合注意力的 KV / 运行放置；已知 GGML 类型的**存储账本**仍可检查。
- 通用显存峰值预测、27B 能否装进具体一张显卡、吞吐与模型输出质量验证。未重新测现有 RTX 5060 Ti CUDA 案例。
- 非 GGUF 格式、读取/校验全部权重内容、哈希自动验证模型来源、大端和任意命名的分片。

后续如增加架构覆盖，优先在一张显卡上把代表性大模型的混合 KV/状态与实际缓冲分开对照，而不是先加入多 GPU。
