import argparse
import hashlib
import json
import platform
from pathlib import Path

from tensorbudget.common import write_document
from tensorbudget.gguf_runtime import fit_gguf, probe_gguf
from tensorbudget.hardware import DeviceProfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",required=True)
    parser.add_argument("--llama-bench",required=True)
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    h = hashlib.sha256()
    with Path(args.model).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    profile = DeviceProfile.detect()
    records = []
    for prompt,generated in ((32,8),(64,16)):
        plan = fit_gguf(args.model,prompt,generated,1,profile)
        result = probe_gguf(plan,args.llama_bench,30)
        records.append({"request":plan["request"],"estimate":plan["estimate"],"execution":plan["execution"],"actual":{k:result[k] for k in ("status","budget_bytes","peak_rss_bytes","memory_measurement","elapsed_seconds","benchmark") if k in result}})
    document = {"model_name":Path(args.model).name,"model_sha256":h.hexdigest(),"platform":platform.system(),"architecture":platform.machine(),"effective_cpu_cores":profile.effective_cores,"records":records,"limitations":"Tiny synthetic model; one repetition per workload, CPU only. Not an LLM serving performance claim."}
    write_document(args.out,document)
    print(json.dumps(document,indent=2))
    return 0 if all(r["actual"]["status"]=="PROBE_PASSED" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
