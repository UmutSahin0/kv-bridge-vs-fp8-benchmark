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

## Published results

With the 1.7B target, the baseline and FP8 each answered **20/20** questions correctly. The warm bridge scored **15/20** with the pretrained mapper and **5/20** with the locally trained mapper. These runs cover four document lengths (roughly 1K, 2K, 4K, and 8K tokens). The published 4B run covers the first three lengths and 15 questions.

Each run records accuracy, time to first token (TTFT), prefill and decode times, and total latency. Per-request KV size is estimated from token counts and vLLM capacity. The bridge estimate includes source KV, target KV, and the transfer file. Model weight sizes are reported separately.

See the raw results for the [pretrained 1.7B mapper](results/1.7B), [locally trained 1.7B mapper](results/1.7B-own), and [4B target](results/4B). The [experiment write-up (Turkish)](medium_yazi.md) reports median timings. The committed `compare.txt` tables report means.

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
