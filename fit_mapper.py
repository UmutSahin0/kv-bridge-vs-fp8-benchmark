"""Yeni bir source -> target cifti icin ridge mapper egitir (tek GPU, Docker).

Repo'nun kendi araclarini sirayla calistirir:
  1) modelleri indir                      (models volume, /models/<ad>)
  2) calibration sekanslari hazirla       (FineWeb-Edu, tokenizer: source)
  3) source modelden KV export            (tek vLLM sunucusu, export modu)
  4) target modelden KV export            (ayni, sirayla -> tek GPU yeter)
  5) layer secimi                         (tools/select_layers.py)
  6) ridge fit + R2 kapilari              (tools/fit_ridge.py, GPU'da)
Cikti: vllm-cross-model-kv/mappers/<MAPPER_NAME>

Biten adimlar atlanir; yarida kalirsa tekrar calistir, kaldigi yerden devam eder.
Calisirken GPU'yu baska test kullanmasin (once acik vLLM profilleri kapatilir).

  python fit_mapper.py
  python fit_mapper.py --target Qwen3-4B-FP8 --k 1
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request

import common as c

IMAGE = "vllm/vllm-openai:v0.26.0"
CALIB_VOL = "cache_bridge_denemek_calib"
REPO = c.ROOT / "vllm-cross-model-kv"
EXPORT_PORT = 18150
EXPORT_CONTAINER = "kv-export"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--source", default="Qwen3-0.6B")
p.add_argument("--target", default="Qwen3-4B-FP8")
p.add_argument("--k", type=int, default=1, help="target layer basina kac source layer (1 = kucuk mapper)")
p.add_argument("--num-calibration", type=int, default=160)
p.add_argument("--num-validation", type=int, default=40)
p.add_argument("--stride", type=int, default=8, help="her N token'da bir KV ornegi (disk icin)")
p.add_argument("--min-r2-k", type=float, default=0.50)
p.add_argument("--min-r2-v", type=float, default=0.30)
p.add_argument("--keep-exports", action="store_true", help="export dosyalarini silme (~6 GB)")
args = p.parse_args()

mapper_name = f"ridge-qwen3-{args.source.split('-', 1)[1].lower()}-to-{args.target.split('-', 1)[1].lower()}-k{args.k}"
mapper_dir = REPO / "mappers" / mapper_name

VOLS = ["-v", "cache_bridge_denemek_models:/models",
        "-v", "cache_bridge_denemek_hf_cache:/root/.cache/huggingface",
        "-v", f"{CALIB_VOL}:/work",
        "-v", f"{REPO}:/opt/src",
        "-e", "PYTHONPATH=/opt/src", "-e", "HF_HOME=/root/.cache/huggingface"]
ENVS = ["-e", "VLLM_USE_FLASHINFER_SAMPLER=0", "-e", "VLLM_WSL2_ENABLE_PIN_MEMORY=1",
        "-e", "VLLM_USE_V2_MODEL_RUNNER=0"]


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def run_py(code: str, gpu: bool = False, check: bool = True) -> None:
    cmd = ["docker", "run", "--rm", *(["--gpus", "all"] if gpu else []), "--entrypoint", "bash",
           *VOLS, *ENVS, IMAGE, "-c", code]
    subprocess.run(cmd, check=check)


def work_exists(path: str) -> bool:
    r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "test", "-v", f"{CALIB_VOL}:/work",
                        IMAGE, "-e", path], capture_output=True)
    return r.returncode == 0


def export(model: str, role: str) -> None:
    marker = f"/work/export-{role}.done"
    if work_exists(marker):
        print(f"{role} export zaten var, atlaniyor")
        return
    subprocess.run(["docker", "rm", "-f", EXPORT_CONTAINER], capture_output=True)
    kv_cfg = json.dumps({
        "kv_connector": "CrossModelKVConnector",
        "kv_connector_module_path": "cross_model_kv.connector",
        "kv_role": "kv_producer", "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {"export_path": f"/work/export/{role}",
                                      "export_stride": args.stride,
                                      "event_log_path": f"/work/{role}-events.jsonl"}})
    subprocess.run([
        "docker", "run", "-d", "--name", EXPORT_CONTAINER, "--gpus", "all", "--ipc", "host",
        "-p", f"127.0.0.1:{EXPORT_PORT}:8000", *VOLS, *ENVS, IMAGE,
        f"/models/{model}", "--served-model-name", role, "--dtype", "bfloat16",
        "--max-model-len", "1056", "--max-num-batched-tokens", "1056", "--max-num-seqs", "1",
        "--block-size", "16", "--gpu-memory-utilization", "0.70",  # 0.80 baska GPU kullanimi varken OOM verdi "--enforce-eager",
        "--no-enable-prefix-caching", "--no-enable-chunked-prefill",
        "--kv-transfer-config", kv_cfg], check=True, capture_output=True)
    print(f"{role}: {model} export sunucusu aciliyor", end="", flush=True)
    for _ in range(180):
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", EXPORT_CONTAINER],
                            capture_output=True, text=True).stdout.strip()
        if st in ("exited", "dead"):
            print()
            subprocess.run(["docker", "logs", "--tail", "40", EXPORT_CONTAINER])
            sys.exit(f"{role} export sunucusu coktu (log yukarida)")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{EXPORT_PORT}/v1/models", timeout=3)
            break
        except Exception:
            print(".", end="", flush=True)
            time.sleep(5)
    print(" hazir")
    try:
        subprocess.run(["docker", "exec", EXPORT_CONTAINER, "python3", "/opt/src/tools/export_calibration.py",
                        "--sequences", "/work/calibration/sequences.jsonl",
                        "--servers", f"{role}=http://127.0.0.1:8000,/work/export/{role}",
                        "--out", f"/work/export-manifest-{role}.json"], check=True)
        subprocess.run(["docker", "exec", EXPORT_CONTAINER, "touch", marker], check=True)
    finally:
        subprocess.run(["docker", "rm", "-f", EXPORT_CONTAINER], capture_output=True)


if (mapper_dir / "manifest.json").exists():
    sys.exit(f"mapper zaten var: {mapper_dir}")

print(f"source={args.source} target={args.target} k={args.k} -> {mapper_name}")
step("0) GPU'yu bosalt")
c.stop_all()
subprocess.run(["docker", "volume", "create", CALIB_VOL], capture_output=True, check=True)

step("1) modeller")
run_py(f"""python3 - <<'EOF'
import os, json
from huggingface_hub import snapshot_download
for n in {[args.source, args.target]!r}:
    d = '/models/' + n
    idx = d + '/model.safetensors.index.json'
    ok = os.path.exists(d + '/config.json') and (
        all(os.path.exists(d + '/' + f) for f in set(json.load(open(idx))['weight_map'].values()))
        if os.path.exists(idx) else os.path.exists(d + '/model.safetensors'))
    if ok:
        print('model hazir:', d); continue
    print('indiriliyor: Qwen/' + n, flush=True)
    snapshot_download('Qwen/' + n, local_dir=d)
    print('ok:', d)
EOF""")

step("2) calibration sekanslari")
if work_exists("/work/calibration/sequences.jsonl"):
    print("var, atlaniyor")
else:
    # datasets'in son surumu huggingface_hub'i 2.x'e yukseltir, image'daki transformers <2.0 ister:
    # hub'i image'daki surume sabitle, pip uyumlu datasets'i secsin.
    run_py('HUB=$(python3 -c "import huggingface_hub as h; print(h.__version__)") && '
           'pip install -q datasets "huggingface_hub==$HUB" && '
           "python3 /opt/src/tools/prepare_calibration.py "
           f"--model /models/{args.source} --out /work/calibration --seq-len 1024 --stride {args.stride} "
           f"--num-calibration {args.num_calibration} --num-validation {args.num_validation} --num-test 10",
           check=False)  # datasets streaming kapanista "PyGILState_Release" ile cokuyor; veri yazilmis olur
    if not work_exists("/work/calibration/sequences.jsonl"):
        sys.exit("calibration sekanslari yazilamadi (log yukarida)")

step(f"3) source KV export ({args.source})")
export(args.source, "source")
step(f"4) target KV export ({args.target})")
export(args.target, "target")

step(f"5) layer secimi (k={args.k})")
sel = f"/work/layer-selection-k{args.k}.json"
if work_exists(sel):
    print("var, atlaniyor")
else:
    run_py("python3 /opt/src/tools/select_layers.py --source-exports /work/export/source "
           "--target-exports /work/export/target --sequences /work/calibration/sequences.jsonl "
           f"--split calibration --k {args.k} --out {sel}", gpu=True)

step("6) ridge fit")
run_py("python3 /opt/src/tools/fit_ridge.py --source-exports /work/export/source "
       f"--target-exports /work/export/target --selection {sel} "
       "--sequences /work/calibration/sequences.jsonl "
       "--calibration-manifest /work/calibration/calibration-manifest.json "
       f"--source-model /models/{args.source} --target-model /models/{args.target} "
       f"--min-r2-k {args.min_r2_k} --min-r2-v {args.min_r2_v} "
       f"--fit-device cuda --out /opt/src/mappers/{mapper_name}", gpu=True)

if not args.keep_exports:
    step("temizlik: export dosyalari siliniyor")
    run_py("rm -rf /work/export /work/export-*.done /work/layer-selection-*")

print(f"\nMAPPER HAZIR: {mapper_dir}")
print(".env'de ayarla:")
print(f"  TARGET_MODEL={args.target}\n  SOURCE_MODEL={args.source}\n  MAPPER_NAME={mapper_name}")
