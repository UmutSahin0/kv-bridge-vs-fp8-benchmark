"""Ilk kurulum (GPU gerekmez). Varsa tekrar indirmez, yarim kalani tamamlar.

1) Connector reposunu klonlar: vllm-cross-model-kv/ (sabit commit)
2) .env'deki modelleri 'models' docker volume'une indirir: /models/<ad>  (Qwen/<ad>)
3) .env'deki mapper'i hazirlar: vllm-cross-model-kv/mappers/<MAPPER_NAME>
     identity-*                  -> repo araciyla uretilir
     ridge-qwen3-0.6b-to-1.7b-*  -> HF alesha-pro/vllm-cross-model-kv (bf16, ~0.9 GB)
     digerleri (or. 4B)          -> hazir yok: python fit_mapper.py ile egitilir

  python prepare.py
"""

import subprocess
import sys

from common import ROOT, read_env

CONNECTOR_REPO = "https://github.com/alesha-pro/vllm-cross-model-kv.git"
CONNECTOR_COMMIT = "2e27fb4bcadcbe07136a79480d50ef7d81a2e1dc"  # bu deneyde kullanilan surum
REPO_DIR = ROOT / "vllm-cross-model-kv"

# 1) connector reposu
if not (REPO_DIR / "cross_model_kv").exists():
    print(f"klonlaniyor: {CONNECTOR_REPO} @ {CONNECTOR_COMMIT[:8]}")
    subprocess.run(["git", "clone", CONNECTOR_REPO, str(REPO_DIR)], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-q", CONNECTOR_COMMIT], check=True)
else:
    print(f"connector reposu hazir: {REPO_DIR.name}")

env = read_env()
target, source, mapper = env["TARGET_MODEL"], env["SOURCE_MODEL"], env["MAPPER_NAME"]
print(f"target={target} source={source} mapper={mapper}")

# 2-3) modeller + mapper, vLLM image'inin icinde (huggingface_hub orada hazir)
script = f"""
import os, json, sys, subprocess
from huggingface_hub import snapshot_download

def missing(d):
    if not os.path.exists(d + '/config.json'): return ['config.json']
    idx = d + '/model.safetensors.index.json'
    files = sorted(set(json.load(open(idx))['weight_map'].values())) if os.path.exists(idx) else ['model.safetensors']
    return [f for f in files if not os.path.exists(d + '/' + f)]

for n in sorted({{{target!r}, {source!r}}}):
    d = '/models/' + n
    if not missing(d):
        print('model hazir:', d); continue
    print('indiriliyor: Qwen/' + n, flush=True)
    snapshot_download('Qwen/' + n, local_dir=d)
    m = missing(d)
    if m: sys.exit('hala eksik: %s %s' % (d, m))
    print('ok:', d)

out = '/opt/src/mappers/{mapper}'
if os.path.exists(out + '/manifest.json'):
    print('mapper hazir:', out)
elif {mapper!r}.startswith('identity'):
    subprocess.check_call([sys.executable, '/opt/src/tools/make_passthrough_mapper.py',
                           '--model', '/models/{source}', '--out', out])
else:
    print('mapper indiriliyor:', {mapper!r}, flush=True)
    snapshot_download('alesha-pro/vllm-cross-model-kv', local_dir='/opt/src/mappers',
                      allow_patterns=['{mapper}/manifest.json', '{mapper}/mapper-bf16.safetensors'])
    if not os.path.exists(out + '/manifest.json'):
        sys.exit('\\nBu mapper Hugging Face\\'te yok. Egitmek icin (~20 dk, ~7 GB gecici disk):\\n'
                 '  python fit_mapper.py --target {target} --k 1')
    print('mapper ok')
"""

for vol in ("cache_bridge_denemek_models", "cache_bridge_denemek_hf_cache"):
    subprocess.run(["docker", "volume", "create", vol], capture_output=True)

r = subprocess.run([
    "docker", "run", "--rm", "--entrypoint", "python3",
    "-v", "cache_bridge_denemek_hf_cache:/root/.cache/huggingface",
    "-v", "cache_bridge_denemek_models:/models",
    "-v", f"{REPO_DIR}:/opt/src",
    "-e", "PYTHONPATH=/opt/src",
    "vllm/vllm-openai:v0.26.0", "-c", script,
])
sys.exit(r.returncode)
