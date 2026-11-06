"""results/*.json dosyalarini yan yana koyar.

  python compare.py
"""

import json

from common import RESULTS

ORDER = ["baseline", "kv_quantize", "bridge_cold", "bridge_warm"]

runs = {}
for m in ORDER:
    f = RESULTS / f"{m}.json"
    if f.exists():
        runs[m] = json.loads(f.read_text(encoding="utf-8"))
if not runs:
    raise SystemExit("results/ bos. Once test_*.py scriptlerini calistir.")

missing = [m for m in ORDER if m not in runs]
if missing:
    print(f"(henuz kosulmamis: {', '.join(missing)})")


def avg(rows, k):
    vals = [r[k] for r in rows if r.get(k) is not None]
    return sum(vals) / len(vals) if vals else None


def ms(v):
    return "-" if v is None else f"{v * 1000:.0f} ms"


# --- 1) Context uzunluguna gore ozet ---------------------------------------
contexts = list(dict.fromkeys(r["context"] for run in runs.values() for r in run["rows"]))
head = (f"{'yontem':<12} {'dogru':>6} {'TTFT':>9} {'TTFT+store':>11} {'prefill':>9}"
        f" {'decode':>9} {'toplam':>9} {'prefill tok':>11} {'istek KV':>10}")
for ctx in contexts:
    some = next(r for run in runs.values() for r in run["rows"] if r["context"] == ctx)
    print(f"\n=== context {ctx} (~{some['prompt_tokens']} token prompt) ===")
    print(head)
    print("-" * len(head))
    for m, run in runs.items():
        rows = [r for r in run["rows"] if r["context"] == ctx]
        ok = sum(r["correct"] for r in rows)
        # kullanicinin bekledigi sure: cold'da store zaten TTFT'de, warm'da payi eklenir
        ttft_eff = avg(rows, "ttft_with_share_s") if m == "bridge_warm" else avg(rows, "ttft_s")
        print(f"{m:<12} {ok:>3}/{len(rows):<2} {ms(avg(rows, 'ttft_s')):>9} {ms(ttft_eff):>11}"
              f" {ms(avg(rows, 'prefill_s')):>9} {ms(avg(rows, 'decode_s')):>9}"
              f" {ms(avg(rows, 'total_s')):>9} {avg(rows, 'prefill_tokens'):>11.0f}"
              f" {avg(rows, 'kv_mib'):>7.1f} MiB")

# --- 2) Bellek -------------------------------------------------------------
print("\n=== bellek ===")
print(f"{'yontem':<12} {'agirliklar':>11} {'KV/token':>10} {'KV kapasite':>12}   not")
for m, run in runs.items():
    mem = run["memory"]
    note = f"2 model + mapper {mem['mapper_gib']} GiB" if mem.get("mapper_gib") is not None else ""
    print(f"{m:<12} {mem['weights_gib_total']:>8} GiB {mem['kv_bytes_per_token_kib']:>6} KiB"
          f" {mem['kv_capacity_tokens'] or 0:>12,.0f}   {note}")

# --- 3) Soru soru cevaplar ---------------------------------------------------
print("\n=== cevaplar (ilk satir; * = yanlis) ===")
print(f"{'soru':<10} {'beklenen':<8} " + " ".join(f"{m:<14}" for m in runs))
base_rows = next(iter(runs.values()))["rows"]
for ref in base_rows:
    cells = []
    for m, run in runs.items():
        r = next((x for x in run["rows"] if x["context"] == ref["context"] and x["question"] == ref["question"]), None)
        if not r:
            cells.append(f"{'-':<14}")
            continue
        first = r["answer"].strip().splitlines()[0] if r["answer"].strip() else ""
        mark = "" if r["correct"] else "*"
        cells.append(f"{(first[:12] + mark):<14}")
    print(f"{ref['context'] + '/' + ref['question']:<10} {ref['expect']:<8} " + " ".join(cells))

print("\nnotlar:")
print("  TTFT+store: bridge_cold'da store zaten TTFT'nin icinde; bridge_warm'da context store'unun soru basina payi eklendi.")
print("  prefill tok: target'in gercekten hesapladigi token. Bridge'de kucuk olmali (KV aktarildi).")
print("  istek KV: bridge'de target KV + source KV + transfer dosyasi.")
