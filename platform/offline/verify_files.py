from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/"file_manifest.json").read_text(encoding="utf8"))
bad=[]
for name,expected in manifest.items():
    p=root/name
    try:
        with p.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=expected:bad.append(name)
    except FileNotFoundError:bad.append(name)
if bad:raise SystemExit("Missing or changed files: "+repr(bad[:20]))
print("Verified",len(manifest),"files")
