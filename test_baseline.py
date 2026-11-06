"""BASELINE: hicbir optimizasyon yok.

Target model (.env TARGET_MODEL) context + soruyu bastan okur (tam prefill),
KV cache bf16 tutulur. Digerleri buna gore kiyaslanir.

  python test_baseline.py

Script baseline profilini kendisi acar (acik baska profil varsa kapatir),
hazir olmasini bekler, sonra test eder. Sunucu acik kalir; kapatmak icin:
  docker compose --profile baseline down
"""

import common as c

c.start_profile("baseline")
c.require_server(c.BASELINE_URL, "docker compose --profile baseline up -d", "vllm-baseline")
c.warmup(c.BASELINE_URL)
mem = c.server_memory("vllm-baseline")
contexts = c.load_questions()
n = sum(len(x["questions"]) for x in contexts)

rows, i = [], 0
for ctx in contexts:
    ctx_tok = c.tokenize(c.BASELINE_URL, c.TARGET_NAME, ctx["text"])
    for q in ctx["questions"]:
        i += 1
        prompt = ctx_tok + c.tokenize(c.BASELINE_URL, c.TARGET_NAME, q["question"], special=False)
        r = c.ask(c.BASELINE_URL, c.TARGET_NAME, prompt)
        r.update(context=ctx["id"], question=q["id"], expect=q["expect"], prompt_tokens=len(prompt),
                 correct=c.correct(r["answer"], q["expect"]),
                 kv_mib=c.kv_mib(len(prompt) + c.MAX_TOKENS, mem["kv_bytes_per_token"]))
        rows.append(r)
        c.show(i, n, ctx, q, r)

c.finish("baseline", rows, {
    "weights_gib_total": mem["weights_gib"],
    "kv_bytes_per_token_kib": round(mem["kv_bytes_per_token"] / 1024, 1) if mem["kv_bytes_per_token"] else None,
    "kv_capacity_tokens": mem["kv_capacity_tokens"], "servers": [mem]})
