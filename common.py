"""Test scriptlerinin ortak parcalari (sadece stdlib).

Her test scripti ayni sorulari (testdata/questions.json) ayni sekilde sorar,
her soru icin ekrana basar ve results/<yontem>.json'a yazar.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "testdata" / "questions.json"
RESULTS = ROOT / "results"

BASELINE_URL = "http://127.0.0.1:18120"
QUANTIZE_URL = "http://127.0.0.1:18140"
SOURCE_URL = "http://127.0.0.1:18110"
TARGET_URL = "http://127.0.0.1:18120"
TARGET_NAME = "qwen3-target"
SOURCE_NAME = "qwen3-source"

MAX_TOKENS = 16  # her cevapta ayni sayida token uretilir -> decode sureleri kiyaslanabilir


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} -> HTTP {e.code}: {e.read().decode(errors='replace')[:400]}") from e


def _container_state(container: str) -> str | None:
    p = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", container],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def _crash_reason(container: str) -> str:
    p = subprocess.run(["docker", "logs", "--tail", "300", container], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    lines = (p.stdout + p.stderr).splitlines()
    hits = [l.strip() for l in lines
            if re.search(r"(Error|Exception): ", l) and "Engine core initialization failed" not in l]
    oom = [l.strip() for l in lines if "out of memory" in l.lower() or "Free memory on device" in l]
    return (oom or hits or lines[-5:] or ["(log bos)"])[0]


PROFILES = {
    "baseline": ["vllm-baseline"],
    "quantize": ["vllm-quantize"],
    "bridge": ["vllm-bridge-source", "vllm-bridge-target"],
}


def compose(*args: str) -> None:
    subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True)


def start_profile(profile: str) -> None:
    """Tek GPU: once acik olan diger profilleri kapatir, sonra bu profili acar.
    'up -d' her zaman calisir: .env degistiyse container yeniden olusturulur,
    degismediyse acik olana dokunmaz (bridge_cold -> bridge_warm arka arkaya)."""
    others = [p for p in PROFILES if p != profile
              and any(_container_state(c) == "running" for c in PROFILES[p])]
    if others:
        print(f"kapatiliyor: {', '.join(others)} (tek GPU, ayni anda tek profil)")
        compose(*[a for p in others for a in ("--profile", p)], "down")
    print(f"docker compose --profile {profile} up -d  (.env: {env_summary()})")
    compose("--profile", profile, "up", "-d")


def read_env() -> dict[str, str]:
    """.env + ortam degiskenleri (docker compose gibi: ortam degiskeni .env'yi ezer)."""
    import os
    env = dict(l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines()
               if "=" in l and not l.lstrip().startswith("#"))
    return {k: os.environ.get(k, v) for k, v in env.items()}


def env_summary() -> str:
    e = read_env()
    return (f"target={e.get('TARGET_MODEL')} source={e.get('SOURCE_MODEL')} "
            f"mapper={e.get('MAPPER_NAME')} kv_dtype={e.get('KV_CACHE_DTYPE')}")


def stop_all() -> None:
    compose(*[a for p in PROFILES for a in ("--profile", p)], "down")


def require_server(url: str, start_cmd: str, container: str, timeout_s: int = 600) -> None:
    """Sunucu hazir olana kadar bekler (vLLM acilisi 1-2 dk). Container cokerse sebebi basar."""
    state = _container_state(container)
    if state is None:
        sys.exit(f"\n{container} yok. Once ac:  {start_cmd}")
    t0 = time.time()
    shown = False
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=3) as r:
                m = json.loads(r.read())["data"][0]
            if shown:
                print()
            print(f"sunucu hazir {url}: {m['root']} (max_model_len {m['max_model_len']})")
            return
        except Exception:
            pass
        state = _container_state(container)
        if state in ("exited", "dead"):
            sys.exit(f"\n{container} coktu.\nSEBEP: {_crash_reason(container)}\n"
                     f"Tam log: docker logs {container}")
        if not shown:
            print(f"{container} aciliyor, bekleniyor (1-2 dk)", end="", flush=True)
            shown = True
        print(".", end="", flush=True)
        time.sleep(5)
    sys.exit(f"\n{container} {timeout_s}s icinde hazir olmadi. Log: docker logs {container}")


def tokenize(url: str, model: str, text: str, special: bool = True) -> list[int]:
    if not text:
        return []
    return post(f"{url}/tokenize", {"model": model, "prompt": text, "add_special_tokens": special})["tokens"]


# ---------------------------------------------------------------------------
# vLLM /metrics: sunucunun kendi olctugu prefill / decode sureleri
# ---------------------------------------------------------------------------

COUNTERS = {
    "prefill_s": "vllm:request_prefill_time_seconds_sum",
    "decode_s": "vllm:request_decode_time_seconds_sum",
    "prefill_tokens": "vllm:request_prefill_kv_computed_tokens_sum",  # gercekten hesaplanan
    "done": "vllm:request_success_total",
}


def metrics(url: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{url}/metrics", timeout=10) as r:
        text = r.read().decode()
    out = {k: 0.0 for k in COUNTERS}
    for line in text.splitlines():
        for k, name in COUNTERS.items():
            if line.startswith(name):
                out[k] += float(line.rsplit(" ", 1)[1])
    return out


def metrics_diff(url: str, before: dict[str, float]) -> dict[str, float]:
    after = before
    for _ in range(40):  # sayaclar istek bitince birkac ms sonra guncellenir
        after = metrics(url)
        if after["done"] > before["done"]:
            break
        time.sleep(0.05)
    return {k: after[k] - before[k] for k in COUNTERS}


# ---------------------------------------------------------------------------
# Istekler
# ---------------------------------------------------------------------------

def ask(url: str, model: str, tokens: list[int], kv_params: dict | None = None) -> dict:
    """Streaming istek. TTFT ve toplam sure istemcide, prefill/decode sunucuda."""
    before = metrics(url)
    payload = {"model": model, "prompt": tokens, "max_tokens": MAX_TOKENS, "temperature": 0.0,
               "stream": True, "stream_options": {"include_usage": True}}
    if kv_params:
        payload["kv_transfer_params"] = kv_params
    req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            obj = json.loads(line[5:])
            for ch in obj.get("choices") or []:
                if ch.get("text"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(ch["text"])
    total = time.perf_counter() - t0
    srv = metrics_diff(url, before)
    return {"answer": "".join(parts), "ttft_s": ttft or total, "total_s": total,
            "prefill_s": srv["prefill_s"], "decode_s": srv["decode_s"],
            "prefill_tokens": int(srv["prefill_tokens"])}


def store(tokens: list[int]) -> dict:
    """Bridge: source model prompt'u okur, KV'yi paylasilan depoya yazar."""
    t0 = time.perf_counter()
    data = post(f"{SOURCE_URL}/v1/completions", {
        "model": SOURCE_NAME, "prompt": tokens, "max_tokens": 1, "temperature": 0.0,
        "kv_transfer_params": {"cross_model": {"mode": "store"}}})
    p = (data.get("kv_transfer_params") or {}).get("cross_model") or {}
    if not p.get("source_cache_id"):
        raise RuntimeError("store source_cache_id donmedi; bridge-source connector ile mi acik?")
    return {"cache_id": p["source_cache_id"], "store_s": time.perf_counter() - t0,
            "stored_tokens": int(p.get("num_cached_tokens") or 0)}


def load_params(cache_id: str) -> dict:
    return {"cross_model": {"mode": "load", "source_cache_id": cache_id}}


def warmup(url: str, bridge: bool = False) -> None:
    """Olcumden once 2 istek: sunucunun ilk istegi kernel derleme/yukleme yuzunden
    15-120 sn surebiliyor; bu sure sonuca girmesin. Ayni uzunlukta, olculmeyen metin."""
    text = "Warm up request. " * 300
    toks = tokenize(url, TARGET_NAME, text)
    print("warmup (ilk istek yavas, olculmez)...", end="", flush=True)
    t0 = time.perf_counter()
    for i in range(2):
        t = toks[: 1000 + i * 7]  # farkli uzunluk, farkli icerik
        if bridge:
            s = store(t)
            ask(url, TARGET_NAME, t, load_params(s["cache_id"]))
        else:
            ask(url, TARGET_NAME, t)
    print(f" {time.perf_counter() - t0:.1f} s")


# ---------------------------------------------------------------------------
# Bellek: vLLM'in kendi log'undan (agirlik GiB, KV havuzu GiB, kapasite token)
# ---------------------------------------------------------------------------

def server_memory(container: str) -> dict:
    log = subprocess.run(["docker", "logs", container], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    log = log.stdout + log.stderr

    def last(pat: str) -> float | None:
        hits = re.findall(pat, log)
        return float(hits[-1].replace(",", "")) if hits else None

    weights = last(r"Model loading took ([\d.]+) GiB")
    pool = last(r"Available KV cache memory: ([\d.]+) GiB")
    cap = last(r"GPU KV cache size: ([\d,]+) tokens")
    bpt = pool * 1024**3 / cap if pool and cap else None
    return {"container": container, "weights_gib": weights, "kv_pool_gib": pool,
            "kv_capacity_tokens": cap, "kv_bytes_per_token": bpt}


def kv_mib(tokens: int, bytes_per_token: float | None) -> float | None:
    if not bytes_per_token:
        return None
    return math.ceil(tokens / 16) * 16 * bytes_per_token / 1024**2  # 16'lik bloklar


def mapper_gib() -> float:
    """Ridge mapper agirliklari target GPU'suna ayrica yuklenir."""
    env = read_env()
    f = ROOT / "vllm-cross-model-kv" / "mappers" / env.get("MAPPER_NAME", "") / "mapper-bf16.safetensors"
    return f.stat().st_size / 1024**3 if f.exists() else 0.0


# ---------------------------------------------------------------------------
# Sorular, notlama, cikti
# ---------------------------------------------------------------------------

def load_questions() -> list[dict]:
    if not QUESTIONS.exists():
        sys.exit(f"{QUESTIONS} yok. Once: python make_questions.py")
    ctxs = json.loads(QUESTIONS.read_text(encoding="utf-8"))["contexts"]
    only = read_env().get("CONTEXTS", "").strip()  # ornek: CONTEXTS=8K  (bos = hepsi)
    if only:
        ctxs = [c for c in ctxs if c["id"] in only.split(",")]
    return ctxs


def correct(answer: str, expect: str) -> bool:
    first = next((l for l in answer.strip().splitlines() if l.strip()), "")
    return expect.lower() in first.lower()  # sadece ilk satir notlanir


def show(i: int, n: int, ctx: dict, q: dict, r: dict) -> None:
    ok = "DOGRU " if r["correct"] else "YANLIS"
    first = r["answer"].strip().splitlines()[0] if r["answer"].strip() else ""
    extra = ""
    if r.get("store_s") is not None:
        extra += f"  store {r['store_s'] * 1000:6.0f} ms"
    print(f"[{i:>2}/{n}] {ctx['id']:<8} {ok}  beklenen {q['expect']:<5} cevap {first[:14]!r:<16}"
          f" prompt {r['prompt_tokens']:>5} tok | TTFT {r['ttft_s'] * 1000:6.0f} ms"
          f"  prefill {r['prefill_s'] * 1000:6.0f} ms ({r['prefill_tokens']:>4} tok)"
          f"  decode {r['decode_s'] * 1000:5.0f} ms  toplam {r['total_s'] * 1000:6.0f} ms"
          f"{extra}  KV {r['kv_mib']:6.1f} MiB")


def finish(method: str, rows: list[dict], memory: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{method}.json"
    out.write_text(json.dumps({"method": method, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "memory": memory, "rows": rows}, indent=2), encoding="utf-8")
    n_ok = sum(r["correct"] for r in rows)
    avg = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    print("\n" + "=" * 70)
    print(f"{method}: dogruluk {n_ok}/{len(rows)}  |  ort. TTFT {avg('ttft_s') * 1000:.0f} ms"
          f"  prefill {avg('prefill_s') * 1000:.0f} ms  decode {avg('decode_s') * 1000:.0f} ms"
          f"  toplam {avg('total_s') * 1000:.0f} ms  |  ort. istek KV {avg('kv_mib'):.1f} MiB")
    print(f"bellek: agirliklar {memory.get('weights_gib_total')} GiB, "
          f"KV {memory.get('kv_bytes_per_token_kib')} KiB/token, "
          f"KV kapasitesi {memory.get('kv_capacity_tokens')} token")
    print(f"kaydedildi: {out.relative_to(ROOT)}   (karsilastirma: python compare.py)")
