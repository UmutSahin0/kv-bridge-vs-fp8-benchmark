"""BRIDGE COLD: her soruda sifirdan.

1) source (kucuk model) prompt'u okur, KV'sini depoya yazar   -> store
2) target (buyuk model) o KV'yi alir, mapper ile cevirir,
   sadece son birkac token'i kendisi hesaplar, cevap uretir      -> load
Hicbir sey onceden hazir degil; bridge'in en kotu durumu.

TTFT = store suresi + target'in ilk token suresi.
"prefill tok" kucukse KV gercekten aktarilmistir. prompt kadar buyukse
aktarim basarisiz olmus, target sessizce bastan okumustur (MISS).

  python test_bridge_cold.py

Script bridge profilini kendisi acar (acik baska profil varsa kapatir),
hazir olmasini bekler, sonra test eder. Sunucu acik kalir; kapatmak icin:
  docker compose --profile bridge down
"""

import common as c

c.start_profile("bridge")
c.require_server(c.SOURCE_URL, "docker compose --profile bridge up -d", "vllm-bridge-source")
c.require_server(c.TARGET_URL, "docker compose --profile bridge up -d", "vllm-bridge-target")
c.warmup(c.TARGET_URL, bridge=True)
src = c.server_memory("vllm-bridge-source")
tgt = c.server_memory("vllm-bridge-target")
mapper = c.mapper_gib()
contexts = c.load_questions()
n = sum(len(x["questions"]) for x in contexts)

rows, i = [], 0
for ctx in contexts:
    ctx_tok = c.tokenize(c.TARGET_URL, c.TARGET_NAME, ctx["text"])
    for q in ctx["questions"]:
        i += 1
        prompt = ctx_tok + c.tokenize(c.TARGET_URL, c.TARGET_NAME, q["question"], special=False)
        s = c.store(prompt)
        r = c.ask(c.TARGET_URL, c.TARGET_NAME, prompt, c.load_params(s["cache_id"]))
        r["target_ttft_s"] = r["ttft_s"]
        r["ttft_s"] += s["store_s"]
        r["total_s"] += s["store_s"]
        # KV: target'ta + source'ta (store sirasinda) + depodaki transfer dosyasi
        kv = (c.kv_mib(len(prompt) + c.MAX_TOKENS, tgt["kv_bytes_per_token"])
              + 2 * c.kv_mib(s["stored_tokens"], src["kv_bytes_per_token"]))
        r.update(context=ctx["id"], question=q["id"], expect=q["expect"], prompt_tokens=len(prompt),
                 correct=c.correct(r["answer"], q["expect"]), kv_mib=kv,
                 store_s=s["store_s"], stored_tokens=s["stored_tokens"],
                 hit=r["prefill_tokens"] < len(prompt) - 16)
        rows.append(r)
        c.show(i, n, ctx, q, r)
        if not r["hit"]:
            print("        ^ MISS: KV aktarilmadi, target bastan okudu (runtime/kv-logs/target-events.jsonl)")

c.finish("bridge_cold", rows, {
    "weights_gib_total": round((src["weights_gib"] or 0) + (tgt["weights_gib"] or 0) + mapper, 2),
    "mapper_gib": round(mapper, 2),
    "kv_bytes_per_token_kib": round(tgt["kv_bytes_per_token"] / 1024, 1) if tgt["kv_bytes_per_token"] else None,
    "kv_capacity_tokens": tgt["kv_capacity_tokens"], "servers": [src, tgt]})
