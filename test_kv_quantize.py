"""KV QUANTIZE: ayni target model, KV cache fp8 (.env KV_CACHE_DTYPE).

Akis baseline ile ayni (tam prefill). Fark: KV token basina yari bellek,
ayni GPU'ya ~2x context sigar. Risk: kucuk kalite kaybi.

  python test_kv_quantize.py

Script quantize profilini kendisi acar (acik baska profil varsa kapatir),
hazir olmasini bekler, sonra test eder. Sunucu acik kalir; kapatmak icin:
  docker compose --profile quantize down
"""

import common as c

c.start_profile("quantize")
c.require_server(c.QUANTIZE_URL, "docker compose --profile quantize up -d", "vllm-quantize")
c.warmup(c.QUANTIZE_URL)
mem = c.server_memory("vllm-quantize")
contexts = c.load_questions()
n = sum(len(x["questions"]) for x in contexts)

rows, i = [], 0
for ctx in contexts:
    ctx_tok = c.tokenize(c.QUANTIZE_URL, c.TARGET_NAME, ctx["text"])
    for q in ctx["questions"]:
        i += 1
        prompt = ctx_tok + c.tokenize(c.QUANTIZE_URL, c.TARGET_NAME, q["question"], special=False)
        r = c.ask(c.QUANTIZE_URL, c.TARGET_NAME, prompt)
        r.update(context=ctx["id"], question=q["id"], expect=q["expect"], prompt_tokens=len(prompt),
                 correct=c.correct(r["answer"], q["expect"]),
                 kv_mib=c.kv_mib(len(prompt) + c.MAX_TOKENS, mem["kv_bytes_per_token"]))
        rows.append(r)
        c.show(i, n, ctx, q, r)

c.finish("kv_quantize", rows, {
    "weights_gib_total": mem["weights_gib"],
    "kv_bytes_per_token_kib": round(mem["kv_bytes_per_token"] / 1024, 1) if mem["kv_bytes_per_token"] else None,
    "kv_capacity_tokens": mem["kv_capacity_tokens"], "servers": [mem]})
