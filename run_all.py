"""Dort testi sirayla kosar, karsilastirmayi basar, sonuclari results/<etiket>/ altina kopyalar.

  python run_all.py 1.7B
  python run_all.py 4B

Hangi modelle kosulacagi .env'den gelir (TARGET_MODEL, MAPPER_NAME ...).
Bitince vLLM sunuculari kapatilir.
"""

import shutil
import subprocess
import sys

import common as c

label = sys.argv[1] if len(sys.argv) > 1 else c.read_env()["TARGET_MODEL"]
METHODS = ["baseline", "kv_quantize", "bridge_cold", "bridge_warm"]

print(f"##### {label}: {c.env_summary()}")
for m in METHODS:
    print(f"\n##### test_{m}.py")
    subprocess.run([sys.executable, str(c.ROOT / f"test_{m}.py")], check=True)

out = c.RESULTS / label
out.mkdir(parents=True, exist_ok=True)
for m in METHODS:
    shutil.copy(c.RESULTS / f"{m}.json", out / f"{m}.json")
report = subprocess.run([sys.executable, str(c.ROOT / "compare.py")], capture_output=True, text=True,
                        encoding="utf-8", check=True).stdout
(out / "compare.txt").write_text(report, encoding="utf-8")
print("\n" + report)
print(f"sonuclar: {out.relative_to(c.ROOT)}")

c.stop_all()
