"""Probe SwanLab read-only API surface: how to enumerate runs. NO writes to cloud."""
import json
import sys

from swanlab import Api

api = Api()
proj = "zhixun-momingqimiao-2026/zhixun-engine"
res = api.runs_get(proj, page=1, size=100, all=True)
print("type:", type(res))
print("attrs:", [a for a in dir(res) if not a.startswith("_")])
try:
    print("total:", getattr(res, "total", "<none>"))
except Exception as e:  # noqa: BLE001
    print("total err", e)
try:
    runs = list(res)
    print("iter len:", len(runs))
except Exception as e:  # noqa: BLE001
    print("iter err", repr(e))
try:
    print("res dict-ish:", {k: type(v).__name__ for k, v in dict(res).items()})
except Exception as e:  # noqa: BLE001
    print("dict err", repr(e))
try:
    runs = res.runs if hasattr(res, "runs") else None
    print("res.runs:", type(runs), len(runs) if runs is not None else None)
except Exception as e:  # noqa: BLE001
    print("runs err", repr(e))
if "runs" in dir(res):
    pass
# inspect one item
try:
    it = list(res)[0]
    print("item type:", type(it))
    print("item attrs:", [a for a in dir(it) if not a.startswith("_")])
    print("item json:", json.dumps(it.json(), ensure_ascii=False, default=str)[:3000])
except Exception as e:  # noqa: BLE001
    print("item err", repr(e))
