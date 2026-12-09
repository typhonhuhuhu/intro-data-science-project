"""Fetch the pinned official wheel in bounded ranges and verify PyPI SHA256."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def main():
    root=Path(__file__).resolve().parent/"Analysis/model123_wheels"
    root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen("https://pypi.org/pypi/catboost/1.2.8/json",timeout=30) as response:
        metadata=json.load(response)
    name="catboost-1.2.8-cp312-cp312-win_amd64.whl"
    entry=next(row for row in metadata["urls"] if row["filename"]==name)
    size=entry["size"]
    block=2*1024*1024
    def fetch(index):
        start=index*block
        end=min(size,start+block)-1
        file=root/f"chunk_{index:03d}.part"
        if file.exists() and file.stat().st_size==end-start+1:
            return index
        for attempt in range(5):
            try:
                request=urllib.request.Request(entry["url"],headers={"Range":f"bytes={start}-{end}"})
                with urllib.request.urlopen(request,timeout=45) as response:
                    if response.status!=206:
                        raise RuntimeError("Expected206 for bounded download")
                    content=response.read()
                if len(content)!=end-start+1:
                    raise RuntimeError("Incomplete range")
                file.write_bytes(content)
                print(f"Wheel range {index+1}/{(size+block-1)//block} complete",flush=True)
                return index
            except Exception:
                if attempt==4:
                    raise
                time.sleep(1)
    count=(size+block-1)//block
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(fetch,range(count)))
    wheel=root/name
    with wheel.open("wb") as output:
        for i in range(count):
            output.write((root/f"chunk_{i:03d}.part").read_bytes())
    digest=hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert digest==entry["digests"]["sha256"] and wheel.stat().st_size==size
    (root/"verification.json").write_text(json.dumps({"source":"official PyPI release metadata","filename":name,"sha256":digest,"bytes":size},indent=2))
    print("Official wheel SHA256 verified",flush=True)


if __name__=="__main__":
    main()
