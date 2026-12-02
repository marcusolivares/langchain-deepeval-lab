"""The ShopEasy demo data, the only copy of it. The tools, the RAG knowledge
base and the golden synthesizer all read it from here.

  - orders.json   : ORDERS, the demo orders by order ID
  - policies.json : POLICIES, the shop's policies by topic, then by name,
                    e.g. POLICIES["shipping"]["express"]
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent

ORDERS: dict[str, dict] = json.loads((DATA / "orders.json").read_text(encoding="utf-8"))
POLICIES: dict[str, dict[str, str]] = json.loads((DATA / "policies.json").read_text(encoding="utf-8"))
