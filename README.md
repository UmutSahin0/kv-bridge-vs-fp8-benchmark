# Cross-model KV cache transfer vs. FP8 KV cache quantization

**English** · [Türkçe](README.tr.md)

On a single GPU, can a smaller model read a long document for a larger model and still retrieve an exact answer? This benchmark compares cross-model KV cache transfer with FP8 KV cache quantization in vLLM. Each document contains five four-digit codes. Each method answers the same questions.

| Script | How it answers |
|---|---|
| `test_baseline.py` | The target model processes the document and question with a BF16 KV cache. |
| `test_kv_quantize.py` | The same target model processes both with an FP8 KV cache. |
| `test_bridge_cold.py` | For every question, the source model processes the document. A learned mapper converts its KV cache for the target. |
| `test_bridge_warm.py` | The source processes each document once. The target reuses the mapped cache across questions. |

The bridge uses the [vLLM cross-model KV connector](https://github.com/alesha-pro/vllm-cross-model-kv), an independent implementation of the [cross-model KV transfer paper](https://arxiv.org/abs/2608.03893).

## What I expected and what I found

I expected the bridge to pay off on longer documents. If the small model read the document once, the larger model could reuse its KV cache for five questions. The saving in prefill compute was real. I expected it to translate into faster answers as the document grew.

**For exact-code retrieval on my 12 GB laptop GPU, I would choose FP8 KV.** With Qwen3-1.7B, it matched the BF16 baseline on all 20 questions. Median time to first token (TTFT) stayed close to baseline at every length. At 8K, estimated KV size per request fell from **895 to 447 MiB**. This took one vLLM setting, `--kv-cache-dtype fp8`, and no mapper training.

| Qwen3-1.7B method | Correct | 1K TTFT | 2K TTFT | 4K TTFT | 8K TTFT | 8K KV estimate |
|---|---:|---:|---:|---:|---:|---:|
| BF16 baseline | 20/20 | 101 ms | 187 ms | 363 ms | 777 ms | 895 MiB |
| FP8 KV | 20/20 | 103 ms | 199 ms | 373 ms | 749 ms | 447 MiB |
| Cold bridge, pretrained mapper | 11/20 | 317 ms | 450 ms | 1754 ms | 7517 ms | 2679 MiB |
| Warm bridge, pretrained mapper | 15/20 | 156 ms | 231 ms | 301 ms | 1227 ms | 2672 MiB |

Each TTFT is the median of five questions for one document. Cold TTFT includes preparing the cache for each question. Warm TTFT starts with the document cache ready. The archived `compare.txt` reports means and also shows warm latency with the preparation time spread over five questions. The raw JSON includes prefill, decode, and total latency for each question. [1.7B measurements](results/1.7B)

### Where the bridge helped and what it cost

- **Repeated questions saved target compute.** At 4K the warm target processed about 30 prefill tokens per question, versus 4222 for baseline. Its median first token arrived 17% sooner. At 8K the target still processed only about 36 tokens, yet first-token latency rose to 1227 ms and accuracy fell to 2/5. The measurements do not establish the cause of that slowdown. Preparing the cache again for every question made the cold bridge the slowest option at all four lengths.
- **The mapped cache still has the target model’s dimensions.** The 8K warm estimate of 2672 MiB counts source KV, target KV, and a disk-backed transfer file. It is not a GPU-memory reading. Even if the source cache and file were released, this BF16 target cache alone would still need about 895 MiB. The two models and pretrained mapper also used 5.22 GiB in weights, versus 3.22 GiB for baseline. FP8 roughly doubled the reported KV capacity, from 28,480 to 56,976 tokens.
- **A smaller mapper answered sooner but lost exact digits.** The local mapper used one source layer per target layer and 160 training sequences. The pretrained mapper used eight layers and 500 sequences. Their key/value validation R² scores were fairly close (0.73/0.57 and 0.76/0.63), but warm accuracy was 5/20 and 15/20 respectively. At 8K the local mapper reached the first token in 392 ms, yet both mappers got only 2/5 right. In one answer the local mapper changed `4288` to `4289`; in another the pretrained mapper returned a different document code, `1108`, for `1631`. For a new model pair, validate the mapper on the actual task. Training data and layer count changed together here. [Local mapper measurements](results/1.7B-own)
- **A larger target alone did not recover accuracy.** With the tested 4B target and its locally trained mapper, both bridge modes scored 0/15. Baseline and FP8 scored 15/15 on the same 1K–4K documents. [4B measurements](results/4B)

**When would I try the bridge again?** When many questions share a document, target prefill is expensive, and a separate GPU can prepare the cache. I would measure preparation time across the actual number of questions and check answer quality on that workload. This experiment covered one GPU and four-digit retrieval. Summarization, multi-GPU serving, and RAM-backed transfer remain open questions. In a separate 16K trial, some bridge requests took minutes, so the published four-way comparison ends at 8K. [Experiment notes (Turkish)](medium_yazi.md)

## Requirements

- NVIDIA GPU. The published runs used an RTX 5070 Ti Laptop GPU with 12 GB of VRAM.
- Docker with NVIDIA GPU support (Docker Desktop with WSL2 on Windows).
- Python 3.10 or later on the host (standard library only), Git, and approximately 15 GB of free disk space.

## Run the benchmark

From the repository root:

```bash
python prepare.py          # Clone the connector and download the models and mapper
python run_all.py deneme   # Run all four methods with the default 1.7B target
```

The runner switches Docker profiles so only one profile uses the GPU at a time. It writes the raw results and `compare.txt` to `results/deneme/`. Use a fresh label to keep each run. The label names the output directory. The model and mapper come from [`.env`](.env).

To run individual methods, use the scripts in the table above, then run `python compare.py`. Each benchmark script starts its server and sends warm-up requests before timing. The first request can take 80–130 seconds.

### Train your own mapper

Run `python prepare.py` first to obtain the connector tools. To train a mapper for the 1.7B target:

```bash
python fit_mapper.py --target Qwen3-1.7B --k 1
```

Training took about 20 minutes and used about 6 GB of temporary disk space. Set `MAPPER_NAME=ridge-qwen3-0.6b-to-1.7b-k1` in `.env`, then run `python run_all.py deneme-1.7B-own`.

For the 4B FP8 target, train its mapper first (about 20 minutes plus the model download, about 7 GB of temporary disk space):

```bash
python fit_mapper.py --target Qwen3-4B-FP8 --k 1
```

In `.env`, comment out model block (A) and enable block (B). To match the published 15-question run, set `CONTEXTS=1K,2K,4K`. Then run:

```bash
python prepare.py
python run_all.py deneme-4B
```

## Configuration and files

[`.env`](.env) sets the source and target models, mapper, KV cache format (`fp8`, `fp8_e4m3`, or `fp8_e5m2`), document selection, and GPU memory fractions. On a larger GPU, you can increase the `*_UTIL` settings.

| File | Purpose |
|---|---|
| `prepare.py` | Clones the connector and downloads the selected models and mapper. |
| `make_questions.py` | Regenerates the included [question set](testdata/questions.json). |
| `test_*.py` | Runs the four benchmark methods listed above. |
| `run_all.py` | Runs all four methods and archives the results under the chosen label. |
| `compare.py` | Compares the latest `results/*.json` files. |
| `fit_mapper.py` | Trains a ridge mapper for a source–target pair. |
| `common.py` | Handles requests, timing, and Docker profiles. |
| `docker-compose.yml` | Defines the baseline, quantize, and bridge profiles for vLLM 0.26.0. |

## License

This benchmark is licensed under the [Apache License, Version 2.0](LICENSE). The connector, models, and mapper downloaded during setup retain their respective licenses.
