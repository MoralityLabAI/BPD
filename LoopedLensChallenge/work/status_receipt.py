"""Record only whitelisted fields of the official team status response."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import requests

line = next(x for x in Path(sys.argv[1]).read_text().splitlines() if "set_default_api_key(" in x)
key = re.search(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b",line).group()
response = requests.get("https://ndif-looped-lens-challenge.hf.space/api/me",
                        headers={"X-NDIF-API-Key":key},timeout=30)
if not response.ok:
    sys.exit(f"Authenticated status HTTP {response.status_code}")
body = response.json()
result = dict(checked_utc=datetime.now(timezone.utc).isoformat(), team=body["team"],
              admission="authenticated GET /api/me",http_status=response.status_code,
              rate_limit={k:body["rate_limit"].get(k) for k in ("max","used","remaining","retry_at","window_hours")},
              submissions=[])
for s in body["submissions"]:
    result["submissions"].append({**{k:s.get(k) for k in ("id","submitted_at","status","flagged")},
                                  "metrics":(s.get("results") or {}).get("metrics")})
Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
