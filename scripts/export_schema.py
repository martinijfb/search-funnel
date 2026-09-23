"""Write the SearchResponse JSON Schema for the web app's type generation.

Run: uv run python scripts/export_schema.py   (then `pnpm gen:types` in web/)
"""

import json

from searchfunnel.paths import ROOT
from searchfunnel.serve.schema import SearchResponse

out = ROOT / "web" / "lib" / "schema.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(SearchResponse.model_json_schema(), indent=2) + "\n")
print(f"wrote {out}")
