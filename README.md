# Ninfer for Qwen3.8-27B-QSA (English below)

# 中文

本仓库为ninfer-all新增Qwen3.8-27B-QSA的支持，该模型给Qwen3.8-27B嫁接了原属于Qwen4系列的QSA注意力，因此可以使用KV stream：由于QSA注意力每token默认只需看到2048个历史token（本fork中可用 --qsa-top-blocks 扩大），可以将KV缓存放在系统内存中，按需流式传输到VRAM中计算，极大缓解显存容量不足的问题。此外，由于prefill阶段通常为算力受限，即使是dense注意力仍可通过kv stream流式计算，QSA注意力窗口筛选反而带来额外开销，由于上游的QSA宽T内核性能尚未优化，以及扩大注意力窗口会大幅降低prefill速度，因此本fork允许在prefill阶段使用dense注意力，decode阶段才改用QSA稀疏注意力，且注意力窗口可调；需要稀疏 prefill 路径时用 `--qsa-prefill` 把 prefill 切到 QSA 分支，dense注意力prefill则删除该flag。用户可自行比对两种路径的差异。

支持Qwen3.8-27B的ViT和MTP，允许使用YaRN扩展上下文到1M。把任意 GGUF 格式的 Qwen3.8-27B 嫁接QSA注意力并转成 ninfer 格式的脚本位于本仓库 `tools/convert/`，一键入口是 `tools/convert/convert_qsa27b.py`。

引擎以 BF16 存储 GDN A/B controls，上游的格式转换器对较低精度的模型会反量化成 BF16，这对一些量化精度（如Q4_K\Q8等）不仅会额外占用空间，还会造成损失。转换时按模型预检全部 96 个控制矩阵：Q8_0 比较重新编码后的缩放系数和整数码。统一 head 顺序后全部字节相同，才使用原生 BF16 donor；缺少 donor、其他格式或任一不匹配时，静默使用 GGUF 自身的权重。可用 `NINFER_GDN_CONTROLS_BF16` 指定 donor 文件或 HF 目录，设为 `off` 可直接使用 GGUF。QSA注意力的 indexer 张量也见release，上游对QSA indexer会自动转换成FP32+BF16混合精度，且没有完整的FP32内核，因此本fork直接提供FP32+BF16混合精度版本。转换张量文件默认路径为`tools\convert\assets`。

优化了KV缓存前缀复用的策略，并修复了几个相关的bug。

现提供经过了16k~1M上下文、约352M数据集训练的QSA indexer张量（训练时冻结Qwen3.8-27B权重，因此理论上可嫁接于任意Qwen3.8-27B模型），极大改善上下文信息召回能力，大幅降低了工具调用失败的频率，该张量现为默认选项。新版QSA indexer张量提供者原仓库在：https://github.com/Prefrontal-AI/latent-sparse-attention

旧版 indexer 张量仍提供，但不再推荐，该张量仅经过16~64k上下文、约43.6M数据集训练，在工具调用等需要精确schema的场景下会有较高频率出错的问题。旧版QSA indexer张量提供者原仓库在：https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp

开箱即用的模型文件可在 [ModelScope](https://www.modelscope.cn/models/thirteenthblade/Qwen3.8-27B-QSA-Ninfer) 下载。
已嫁接好新版张量，kuraneko1/higa2515仓库的旧版模型不建议直接使用，无论v1或v2版本，由于训练尚不充分，在工具调用等需精确复述的场景下出错概率较高。

用户可自行对照版本差异。

后续计划：
1. 使多并发支持CUDA graph；
2. 提供Ngram/Dflash2/Dspine草稿的支持。

## 旗标

四个旗标分别决定「是否启用 QSA」「prefill 是否也走稀疏」「每个 token 能看多远」「KV 放在哪里」。

| 旗标 | 作用 | 取值 | 默认 |
| --- | --- | --- | --- |
| `--qwen38-27b-qsa` | 打开 QSA 分支：decode/verify 时 16 个全注意力层改为每个 token 只对 indexer 选出的块做注意力（prefill 默认对该层完整 KV 做 dense 因果注意力，可用 `--qsa-prefill` 切到稀疏分支）。要求 artifact 自带 indexer；只能用单卡、不开张量并行，投机后端只能是模型自带的 MTP。并发解码支持到 `--max-concurrency 8`（每条序列各自持有索引器状态与流式 KV；并发 > 1 时关闭 CUDA graphs，decode 走非捕获路径）。不开则全程走原生 dense 全注意力。 | 布尔开关 | 关 |
| `--qsa-prefill` | prefill 阶段也改走 QSA 稀疏分支。上游宽 T 的 QSA 内核尚未优化、扩大窗口会明显拖慢 prefill。必须同时给 `--qwen38-27b-qsa`，单独出现会在启动时报错。环境变量 `NINFER_QSA_DENSE_PREFILL=0` 是同一开关的历史写法，显式旗标优先。 | 布尔开关 | 关 |
| `--qsa-top-blocks N` | decode/verify 时每个 token 可见的历史块数，1 块 = 4 token；prefill 走 dense 时不受它影响，开 `--qsa-prefill` 后稀疏 prefill 也按它取窗口。值越大越接近 dense。启动时固定，进程内不可变。 | 512~65536；`0` 表示用 artifact 原生值 | 512 块（2,048 token） |
| `--kv-resident N\|all\|auto` | 每个稀疏注意力层、每条序列在显存中常驻多少位置；超出部分留在 pinned host 内存，按 4-token 块按需流式搬进显存。`0`/`all` 等于全驻留。 | 位置数、`all`、`auto` | `auto`：device KV（本模型即如此）为 `all`，也就是默认不流式 |

`--kv-resident` 取非`0`/`all`时的自动下限是 `(qsa-top-blocks + T) × 4` 个token。开启MTP时，连续草稿的块选区高度重合，因此绝大部分情况下不必为每个草稿都预留一份注意力窗口；当注意力窗口并集偶发超出resident时，流式 resolve 保住 column 0 的选区与本次写入的块、丢弃草稿列的块，等价于当前verify轮次接受度为0。显式给更大的 `--kv-resident` 仍生效；当取值不小于上下文时流式关闭、整段历史全驻留。典型用法：

```bash
# 启用QSA + 2048 token 注意力窗口 + KV 全驻留
ninfer-serve model.ninfer --qwen38-27b-qsa --qsa-prefill

# 2 倍注意力窗口（4,096 token），开启 MTP 草稿（ngram 关闭），并把 KV 的 16,384 个位置留在显存、其余流式传输
ninfer-serve model.ninfer --max-context 262144\
  --qwen38-27b-qsa --qsa-prefill --qsa-top-blocks 1024 --kv-resident 16384 \
  --spec mtp --draft-tokens 3 --ngram-draft-tokens 0
```

QSA 配合 MTP 时，每条请求为完整验证批次留出尾部位置数，取 MTP 与已启用的 n-gram 草稿窗口中的较大值。接近上下文上限时会提前正常结束生成。合法提示词仍可取得 prefill 生成的首个 token。

## 实测

单卡 RTX 3090 Ti 24 GB、`Qwen3.8-27B-QSA-UD-Q4_K_M.ninfer`、int8 KV、`--qwen38-27b-qsa`、`--qsa-prefill`、`--max-context 262144`、`--qsa-top-blocks 512`、`--kv-resident 8192`、**MTP 草稿开启（draft-tokens 3）、ngram 草稿关闭**、贪心解码；`--wddm-evictable-budget` 开启、`--vision-residency overlay`、`--prefill-chunk 1024`、`--kv-headroom-mib 0`、`--kv-capacity auto`（显式设置--kv-headroom-mib时须显式设置--kv-capacity auto）。Decode速度基于真实代码任务测试得出。

| 服务并发度 | 单请求 decode (tok/s) | 端到端吞吐 (tok/s) | 服务端 batch | MTP 接受率 | runtime / CUDA graph |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 104.4 | 96.9 | 1.00 | 64.1% | 2.49 GiB / 开 |
| 2 | 66.2 / 60.8 | 113.7 | 1.95 | 49.6–59.7% | 3.98 GiB / 关 |
| 4 | 49.9–59.9 | 182.0 | 3.85 | 44.6–64.4% | 7.13 GiB / 关 |

prefill 速度单独测（32,940-token 源码上下文，跨文件回答三个问题，答案全部正确）：prefill 共用一份 staging 层、逐 lane 串行，所以每请求速率不随并发变化。

| prefill 分支 | 单请求 prefill (tok/s) | 说明 |
| --- | ---: | --- |
| QSA 稀疏（`--qsa-prefill`） | 1,490 | 稀疏窗口过滤有额外开销 |
| dense（去掉 `--qsa-prefill`） | 1,743 | 快约 17%，TTFT 少约 3 s |

两条路径的 decode 走同一分支，prefill 选择不影响上表的 decode 吞吐。

本 fork 新增与改动的上游文件清单见 [MODIFICATIONS.md](MODIFICATIONS.md)；未改动的文件保持上游原样，归属见 [CONTRIBUTORS.md](CONTRIBUTORS.md) 与 git 历史。本 fork 的新增与改动部分 Copyright (c) 2026 13thblade，仍按同一 Apache-2.0 许可证发布。

# English

This repository adds support for **Qwen3.8-27B-QSA** to ninfer-all. This model grafts the QSA mechanism — which originally belongs to the Qwen4 series — onto Qwen3.8-27B, enabling a KV stream: because QSA attention needs to see only 2,048 historical tokens per token by default (adjustable with `--qsa-top-blocks`), the KV cache can be kept in system memory and streamed into VRAM on demand for computation, greatly easing GPU memory capacity constraints. Prefill is usually compute-bound, so even dense attention can be computed over a streamed KV cache, whereas QSA attention window filtering introduces additional overhead. Upstream's wide-T QSA kernel is not yet optimised and a wider attention window slows prefill sharply, so this fork lets prefill run dense attention and switches to QSA sparse attention only for decode, with an adjustable window; to take the sparse prefill path, pass `--qsa-prefill` to move prefill onto the QSA branch, and drop the flag for dense prefill. Users can compare the two paths themselves.

It supports the ViT and MTP of Qwen3.8-27B, and YaRN for contexts up to 1M. The script that grafts QSA attention onto any GGUF Qwen3.8-27B and converts it to the ninfer format lives in this repository under `tools/convert/`, with `tools/convert/convert_qsa27b.py` as the one-shot entry point.

The engine stores GDN A/B controls in BF16. Upstream's format converter dequantizes lower-precision models to BF16, which for some quantization levels (such as Q4_K and Q8) both takes extra space and loses information. The converter prechecks all 96 control matrices against the model: for Q8_0 it compares the re-encoded scales and integer codes. Only when every byte matches after unifying the head order does it use the native BF16 donor; a missing donor, another format or any mismatch silently selects the GGUF weights instead. `NINFER_GDN_CONTROLS_BF16` accepts a donor file or HF directory; set it to `off` to use the GGUF directly. The QSA attention indexer tensors are also provided in the release: upstream converts the QSA indexer to a mixed FP32+BF16 precision automatically and has no full FP32 kernel, so this fork ships the FP32+BF16 mixed-precision version directly. The conversion tensors' default directory is `tools/convert/assets`.

Optimized the KV cache prefix reuse strategy and fixed several related bugs.

QSA indexer tensors trained on 16k–1M contexts over a ~352M-token dataset are now provided (the Qwen3.8-27B weights were frozen during training, so in principle they graft onto any Qwen3.8-27B model). They greatly improve context information recall and sharply cut the frequency of tool-call failures, and are now the default. The upstream repository of the new QSA indexer tensors: https://github.com/Prefrontal-AI/latent-sparse-attention

The older indexer tensors remain available but are no longer recommended; they were trained only on 16k–64k contexts over a ~43.6M-token dataset and fail relatively often in scenarios that need a precise schema, such as tool calls. The upstream repository of the old QSA indexer tensors: https://github.com/kuraneko1/Qwen3.8-27B-QSA-llama.cpp

Ready-to-use model files are available from [ModelScope](https://www.modelscope.cn/models/thirteenthblade/Qwen3.8-27B-QSA-Ninfer).
These files already have the new tensors grafted in. The old models in the kuraneko1/higa2515 repositories are not recommended for direct use, in either v1 or v2: because their training is not yet sufficient, they have a high error rate in scenarios that need faithful reproduction, such as tool calls.

Users can compare the two versions themselves.

Planned work:
1. Enable CUDA graph support for multiple concurrent requests;
2. Add support for Ngram/DFlash2/DSpine drafting.

## Flags

Four flags decide whether QSA runs, whether prefill joins it, how far each token looks back, and where the KV lives.

| Flag | What it does | Values | Default |
| --- | --- | --- | --- |
| `--qwen38-27b-qsa` | Runs the QSA branch: in decode/verify the sixteen full-attention layers score only the blocks the artifact's indexer selects (prefill attends densely over the layer's complete KV unless `--qsa-prefill` moves it to the sparse branch). Needs the artifact's indexer, one device, no tensor parallelism, and either no speculative backend or the model's own MTP. Concurrent decode supports up to `--max-concurrency 8` (each sequence keeps its own indexer state and streamed KV; above one concurrency, CUDA graphs are off and decode runs uncaptured). Without it the model runs its native dense attention throughout. | boolean switch | off |
| `--qsa-prefill` | Runs prefill on the QSA sparse branch too. Upstream's wide-T QSA kernel is not yet optimised and a wider window slows prefill sharply. Requires `--qwen38-27b-qsa` and aborts startup on its own. The legacy `NINFER_QSA_DENSE_PREFILL=0` spells the same switch, and the explicit flag wins. | boolean switch | off |
| `--qsa-top-blocks N` | How many history blocks (four tokens each) each query may look back over during decode/verify; prefill ignores it while dense, and a sparse prefill takes its window from it. A wider window moves towards dense. Fixed at startup. | 512 to 65,536; `0` keeps the artifact's own value | 512 blocks (2,048 tokens) |
| `--kv-resident N\|all\|auto` | How many positions of each sparse layer's KV a sequence keeps in device memory; past them the KV stays in pinned host memory and streams in by four-token block. `0`/`all` keeps everything resident. | positions, `all`, `auto` | `auto`: `all` when the KV sits on the device (this model), so nothing streams by default |

When `--kv-resident` is a number other than `0`/`all`, the pool's automatic floor is `(qsa-top-blocks + T) × 4` tokens. With MTP on, consecutive drafts' block selections overlap heavily, so there is mostly no need to reserve one attention window per draft; when the union of the windows occasionally outgrows the resident pool, the streamed resolve keeps column 0's selection and the blocks the call wrote and drops the draft columns' blocks, equivalent to accepting nothing from that verification round. An explicit larger `--kv-resident` still takes effect; a value not below the context disables streaming and keeps the whole history resident. Typical use:

```bash
# QSA on, a 2048-token attention window, every layer's KV resident
ninfer-serve model.ninfer --qwen38-27b-qsa --qsa-prefill

# twice the attention window (4,096 tokens), MTP drafting on with ngram off, keeping 16,384 KV positions on the device and streaming the rest
ninfer-serve model.ninfer --max-context 262144\
  --qwen38-27b-qsa --qsa-prefill --qsa-top-blocks 1024 --kv-resident 16384 \
  --spec mtp --draft-tokens 3 --ngram-draft-tokens 0
```

With QSA and MTP, each request leaves room at the end of the context for a full verification batch. The margin in tokens is the larger of the MTP and enabled n-gram draft windows. Generation can end early at this boundary. A valid prompt can still produce its first token from prefill.

## Measurements

One RTX 3090 Ti 24 GB, `Qwen3.8-27B-QSA-UD-Q4_K_M.ninfer`, int8 KV, `--qwen38-27b-qsa`, `--qsa-prefill`, `--max-context 262144`, `--qsa-top-blocks 512`, `--kv-resident 8192`, **MTP drafting on (draft-tokens 3) with ngram drafting off**, greedy decode; `--wddm-evictable-budget` on; `--vision-residency overlay`; `--prefill-chunk 1024`; `--kv-headroom-mib 0`; `--kv-capacity auto` (setting `--kv-headroom-mib` explicitly requires `--kv-capacity auto` as well). Decode speed was measured on real code tasks.

| Server concurrency | per-request decode (tok/s) | end-to-end throughput (tok/s) | server batch | MTP acceptance | runtime / CUDA graph |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 104.4 | 96.9 | 1.00 | 64.1% | 2.49 GiB / on |
| 2 | 66.2 / 60.8 | 113.7 | 1.95 | 49.6–59.7% | 3.98 GiB / off |
| 4 | 49.9–59.9 | 182.0 | 3.85 | 44.6–64.4% | 7.13 GiB / off |

Prefill speed was measured separately (32,940-token source contexts, three cross-file questions, all answered correctly): prefill shares one staging layer and runs lane by lane, so the per-request rate does not change with concurrency.

| prefill path | per-request prefill (tok/s) | note |
| --- | ---: | --- |
| QSA sparse (`--qsa-prefill`) | 1,490 | sparse window filtering adds overhead |
| dense (without `--qsa-prefill`) | 1,743 | ~17% faster, ~3 s less TTFT |

Both paths share the same decode branch, so the prefill choice does not change the decode throughput above.

This fork's additions and modifications are Copyright (c) 2026 13thblade, offered under the same Apache-2.0 license. The upstream files this fork modifies are listed in [MODIFICATIONS.md](MODIFICATIONS.md); untouched files remain as upstream, credited in [CONTRIBUTORS.md](CONTRIBUTORS.md) and the git history.

# This is the upstream original documentation

# NInfer-all

Run language models on your NVIDIA GPU, from Pascal to consumer Blackwell.
**NInfer-all** is a C++/CUDA inference engine with OpenAI, Anthropic and llama.cpp APIs.
Start with [8 GB of GPU memory](#supported-gpus) by keeping experts in RAM or on disk.
On Linux and Windows, you can split supported models across up to eight GPUs.

[Documentation](https://iamwavecut.github.io/ninfer-all/docs/) · [Quick start](#quick-start) · [Choose a model](https://iamwavecut.github.io/ninfer-all/docs/choose.html) · [HTTP API](https://iamwavecut.github.io/ninfer-all/docs/serving.html) · [Troubleshooting](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

**Qwen4-35B-A3B reached 921.6 tokens/s on one RTX 5090 and 672.7 on one RTX 4090.**\*
Both peaks came from writing Python tests after a 512-token prompt with GSQ-RCO IQ2_S weights,
INT8 KV and six DFlash2 drafts. The best [three-task medians](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks)
were **873.6** and **589.6 tokens/s**, respectively.

\* The RTX 4090 used IQ4_NL in RAM for this speed test. The RTX 5090 used BF16 on disk.
**Use the BF16 n-gram table for quality.** [Load it into system RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)
if you can spare 38.15 GiB. Otherwise, keep the default disk mode. See the [quality results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).

<details>
<summary><b>Qwen4 and Qwen3.8 on RTX 4090 and 5090</b> — peak and median decode speed with drafting on</summary>

![Drafter on. Best medians and single-request peaks after 512 and 32,768 prompt tokens on RTX 4090 and 5090.](docs/assets/geforce-peaks.svg)

[Compare settings and tasks](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) · [Compare GPUs from Pascal to Blackwell](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts)

</details>

## What's New

- **2026-12-26** · [Hy4.1-flash with OrbitQuant experts](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#hy41-flash-with-stq-experts); faster [4-bit GGUF decode](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products), [OrbitQuant products](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#orbitquant-checkpoints), [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read) and prompts ([8 GB cards](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#prompt-spans-on-small-cards), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#measurements), [Qwen3.6-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#prompt-chunks-with-host-and-disk-experts)); [multi-GPU drafts](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#drafts-over-several-gpus).
- **2026-12-25** · small [Qwen3.5](https://iamwavecut.github.io/ninfer-all/docs/performance-qwen.html#qwen35-9b-4b-2b-and-08b), [Ternary Bonsai 2](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-2-9b-4b-and-2b); multi-slot [drafts](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec); faster [Muse Glimmer prompts](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#fast-prefill) and [Hy4-Flash](https://iamwavecut.github.io/ninfer-all/docs/hy4-flash.html#measurements); [Mistral 5 GGUFs](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#from-a-gguf); [Loyal Puli TQ1_G](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#loyal-puli-15), [Loyal 6GB](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#loyal-6gb); [OrbitQuant](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#orbitquant-packages); [TernaryNet's Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-ternarynets-ggufs).
- **2026-12-24** · [DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#gsq-rco-iq1_m); [drafts by default](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) in more families; [whole-row drafts for tables](https://iamwavecut.github.io/ninfer-all/docs/ngram.html#rows-of-a-table); faster [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-prompts-through-cublas) and [multi-GPU prompts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-parallelism.html#tensor-parallelism-of-muse-glimmer), [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-columns) and [GGUF experts](https://iamwavecut.github.io/ninfer-all/docs/device-profiles.html#what-is-calibrated).
- **2026-12-23** · [Every llama.cpp weight format](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#formats); [Gyro Coder](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#gyro-ggufs); [Muse Glimmer 1.5 30B for 12 GB cards](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq2_xs-and-iq2_s); faster [Muse Glimmer INT4](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4).
- **2026-12-22** · [Muse Glimmer 1.5 30B in 3 bits](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#gsq-rco-iq3_xxs); [DeepSeek-V4.1-Flash-1214 loops](https://iamwavecut.github.io/ninfer-all/docs/looped-deepseek.html#looped-deepseek-v41); faster [Volta and Turing](https://iamwavecut.github.io/ninfer-all/docs/maintainer/build-system.html#turing-tier-75) and [2- and 3-bit GGUF](https://iamwavecut.github.io/ninfer-all/docs/gguf.html#products).
- **2026-12-21** · [OpenUncensored adapters](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#openuncensored-direction-adapters); [Muse Glimmer LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-muse-glimmer); faster [weight uploads on Linux](https://iamwavecut.github.io/ninfer-all/docs/maintainer/artifact-container.html#device-uploads-from-the-file-cache).
- **2026-12-20** · [Muse Glimmer INT4](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#packed-int4) and [longer copies](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#longer-copies); [AnyJev-compatible decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html#anyjev-compatibility); [Mistral 5 LoRA](https://iamwavecut.github.io/ninfer-all/docs/adapters.html#lora-adapters-on-mistral-5); faster [Muse Glimmer verification](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#nvfp4-projections).
- **2026-12-19** · [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html); [drafts without `--spec`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec); [`--fast-prefill`](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill); [prompt log probabilities](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--prompt-logprobs); [shared growing caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches); faster [host](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#the-expert-cache) and [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read).
- **2026-12-18** · Mistral 5 Nano [tool calls](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [KV formats](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism) and [Uncensored v2](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#convert); [Mistral 5 Flash Uncensored](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#flash-422b-a24b).
- **2026-12-17** · [Mistral 5 Nano Preview](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html); [Swift Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#swift-qwen4-35b-a3b); [version 4 artifacts](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#write-and-repack-v4); faster [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read) and [model switches](https://iamwavecut.github.io/ninfer-all/docs/performance.html#weight-loading).
- [Full changelog](./CHANGELOG)

> [!IMPORTANT]
> ### Looking for long-term sponsors
> I pay for this project's GPU rentals out of my own pocket: several hundred dollars a month
> for prototyping, checks, tests, fixes, and everything else. I can't keep that up indefinitely.
> If you or your company can provide steady funding or compute,
> [get in touch](https://selit.ski/#contact) and we'll work out individual terms.

> [!NOTE]
> **Like NInfer-all? Help it grow.**
>
> Help keep local AI open, accessible, and independent of proprietary platforms.
>
> - ⭐ Star this repository on GitHub.
> - Recommend NInfer-all to friends and your local AI community.
> - Share your setup or benchmarks on X, Reddit, or Discord.
> - **Content creator?** Feature NInfer-all in your next video, article, or review.
> - Help cover GPU costs through [GitHub Sponsors](https://github.com/sponsors/iamwavecut), crypto, or GPU cloud credits ([contact me](https://selit.ski/#contact)).
>
> Every star, mention, and recommendation helps. Thank you!

## Quick start

Run **Ternary Bonsai 2.5 27B PQ2_0** on a 24 GB GPU with [Docker](https://iamwavecut.github.io/ninfer-all/docs/docker.html).
For a smaller card, [choose a model by GPU memory](#supported-gpus).
Use `cuda12.9` for Pascal or Volta.

```bash
image=ghcr.io/iamwavecut/ninfer-all:cuda13.4
docker run --rm -v "$PWD/models:/models" "$image" download bonsai2.5-27b-pq2_0
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" -v ninfer-cache:/cache "$image" run bonsai2.5-27b-pq2_0
```

When the server is ready, open its [chat page](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#webui) at `http://localhost:8080/`
or send a request from a second terminal.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2.5-27b","messages":[{"role":"user","content":"Hello"}]}'
```

Without Docker, `setup-chat` of the Linux or Windows package picks a model for your GPU, downloads it
and opens the chat.

[Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html) · [Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html) · [Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)

## Supported GPUs

NInfer-all runs on [NVIDIA GPUs](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) from Pascal to consumer Blackwell.
On an 8 GB GPU, [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#inkling-2-mini) and
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#cards-of-8-to-12-gb) can keep their experts in RAM or on disk.

<details>
<summary><b>Which CUDA build fits my GPU?</b> — Pascal to Blackwell</summary>

![CUDA 12.9 covers Pascal through Ada. CUDA 13.4 covers Turing through consumer Blackwell.](docs/assets/cuda-architectures.svg)

[Build targets and tested cards](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) · [Docker images](https://iamwavecut.github.io/ninfer-all/docs/docker.html)

The native release pipeline also assembles a portable Windows or Linux package with **both** CUDA
backends: `ninfer-<os>-x64-cuda12.9-13.4-<commit12>`. Its small command executables share one
runtime per CUDA family. The launcher selects CUDA 12 for Pascal and Volta, CUDA 13 for consumer Blackwell,
and prefers CUDA 13 on overlapping targets when the driver supports it. All selected `--devices`
must fit one backend. Use `--cuda-backend auto|12|13` to select it explicitly. No CUDA Toolkit
installation is needed. Keep `backends/` and `help/` beside the executables. Linux also needs the
recorded Debian system libraries. `--help` and `--version` do not load CUDA.

</details>

<details>
<summary><b>Which model fits my GPU?</b> — GPU, RAM and disk options</summary>

![GPU memory examples for dense and MoE models. All seven MoE models shown support experts in RAM or on disk.](docs/assets/gpu-memory.svg)

For a smaller GPU, [keep routed experts in RAM or on disk](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
The GPU still needs space for the other weights, the context and working memory.
The [examples by card](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#what-fits-by-memory) show specific configurations.

- [Qwen4-35B-A3B IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen4-35b-a3b) serves
  one chat on an 8 GB GPU with its experts in 11.3 GiB of RAM or on disk.
- [Ternary Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-25-27b) is dense. On a 16 GB V100,
  start with PTQ1_0 and a 32,768-token context.
- [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#deepseek-v41-flash) has 107 GiB of routed experts in IQ1_M and 123 GiB in IQ2_XXS.
  Use the disk recipe if you cannot spare that much RAM.

</details>

## Supported Models

NInfer-all supports the Qwen3.5 family from 0.8B up, including Qwen3.6, Qwen3.8 and Ternary Bonsai,
as well as Flash-Next, Qwen4, Edge0, Gemma 4, Flint, [Mistral 5 Nano and Flash](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), DeepSeek-V4.1-Flash, Hy4-Flash,
Inkling 2 Mini and [Muse Glimmer 1.5](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html). It also serves [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) for mouse control.

[Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) · [Download catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html) · [Model guides](https://iamwavecut.github.io/ninfer-all/docs/#model-artifacts)

<details>
<summary><b>How much will I download?</b> — model files and required tables</summary>

![Download sizes in GiB for the selected models, their separate n-gram or Engram tables and the combined files.](docs/assets/model-downloads.svg)

The [download script](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) fetches the [n-gram table](https://iamwavecut.github.io/ninfer-all/docs/models.html#n-gram-tables)
with the model. The server reads table rows from disk by default.

</details>

## Highlights

Compare [eight GPUs on the same prompts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html). The tables separate time to first token from decode speed at 512 and 32,768 tokens.

<details>
<summary>Decode speed by GPU and prompt length</summary>

![Short and long prompt decode rates for Qwen4, Inkling 2, Qwen3.8 and Ternary Bonsai 2.5 with weights on the GPU and drafting off.](docs/assets/gpu-comparison.svg)

</details>

- For Ternary Bonsai 2.5, compare [PTQ1_0 at 512 and 32,768 tokens](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b) or [larger windows and other KV formats](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-25-27b).
- [Expert storage](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts). Keep routed weights on the GPU, in system memory or on disk.
- [Multiple GPUs](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html). Split layers or divide work inside each layer.

## Features

Use the [CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html) for one request or [start a server](https://iamwavecut.github.io/ninfer-all/docs/serving.html) for applications.
The server supports [chat](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html), [Responses](https://iamwavecut.github.io/ninfer-all/docs/responses.html),
[Anthropic Messages](https://iamwavecut.github.io/ninfer-all/docs/messages.html), [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) and [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html).

## Docker

[Choose a container tag](https://iamwavecut.github.io/ninfer-all/docs/docker.html) for your GPU. Use a persistent volume for models and the device profile.

## Building

Use the [Linux](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html) or [Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html) instructions for a source build.
See [contributing](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html) to change the engine or documentation.

## License

NInfer-all continues [NInfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line and
carries the work of several forks; [CONTRIBUTORS.md](https://iamwavecut.github.io/ninfer-all/CONTRIBUTORS.html) credits each of them.

Apache-2.0, as upstream. The Bonsai artifacts' weights come from PrismML, ProCreations and Qwen,
all Apache-2.0; their cards list the notices. The Qwen3.8-Flash-Next artifacts carry the Qwen
Community License 1.0 of their model.
