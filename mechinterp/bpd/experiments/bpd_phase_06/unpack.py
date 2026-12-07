"""Extract the PHASE-06 source map. Does not overwrite files by default."""
import json,zlib
from pathlib import Path
here=Path(__file__).resolve().parent
for archive in sorted(here.glob("source*.json.zlib")):
    for name,content in json.loads(zlib.decompress(archive.read_bytes())).items():
        assert Path(name).name==name
        out=here/name
        if out.exists():
            if out.read_text()==content: continue
            raise RuntimeError("Existing different file: "+name)
        out.write_text(content)
