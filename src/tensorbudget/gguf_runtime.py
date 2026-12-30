import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .common import BudgetError, GIB, MIB, digest, integer, number
from .execution import _rss
from .gguf import inspect_gguf
from .hardware import DeviceProfile
from .nvidia import gpu_environment, process_memory

_ARCHITECTURES = {"llama", "qwen2", "qwen3", "mistral"}
_SCHEMA = "tensorbudget.gguf-fit.v1"


def _seal(document):
    return {**document,"digest":digest(document)}


def fit_gguf(path, prompt_tokens, generation_tokens, host_gib, profile=None):
    prompt = integer(prompt_tokens,"prompt_tokens",1,1_000_000)
    generated = integer(generation_tokens,"generation_tokens",1,1_000_000)
    requested = int(number(host_gib,"host_gib",0.001,1_000_000)*GIB)
    profile = profile or DeviceProfile.detect()
    available = profile.effective_available_bytes
    budget = min(requested,available) if available is not None else requested
    path = Path(path).resolve(strict=True)
    spec = inspect_gguf(path)
    fields = spec["model"]
    context = prompt+generated
    status, reason, kv = "ESTIMATED",None,None
    required = ("context_length","block_count","embedding_length","attention.head_count")
    if spec["split_count"] != 1:
        status,reason = "UNSUPPORTED","split GGUF requires an explicit shard-aware planner"
    elif spec["architecture"] not in _ARCHITECTURES or fields["expert_count"] not in (None,0):
        status,reason = "UNCERTAIN","architecture does not have a supported dense-attention memory model"
    elif any(type(fields[k]) is not int or not 0 < fields[k] <= 10**7 for k in required):
        status,reason = "UNCERTAIN","incomplete or invalid attention metadata"
    else:
        layers, width, heads = (fields[k] for k in ("block_count","embedding_length","attention.head_count"))
        kv_heads = fields["attention.head_count_kv"]
        if kv_heads is None:
            kv_heads = heads
        key_size = fields["attention.key_length"]
        value_size = fields["attention.value_length"]
        if key_size is None:
            key_size = width//heads
        if value_size is None:
            value_size = width//heads
        if width % heads or type(kv_heads) is not int or not 0 < kv_heads <= heads or heads % kv_heads or any(type(v) is not int or not 0 < v <= 10**7 for v in (key_size,value_size)):
            status,reason = "UNCERTAIN","unsupported attention dimensions"
        elif context > fields["context_length"]:
            status,reason = "INFEASIBLE","requested context exceeds model context; no automatic truncation"
        else:
            kv = 2*layers*kv_heads*(key_size+value_size)*((context+255)//256*256)
    overhead = 256*MIB
    total = spec["file_bytes"]+kv+overhead if kv is not None else None
    if total is not None and total > budget:
        status,reason = "INFEASIBLE","estimated memory exceeds effective host budget"
    elif status == "ESTIMATED" and available is None:
        status,reason = "UNCERTAIN","effective available host memory cannot be measured"
    return _seal({"schema":_SCHEMA,"status":status,"reason":reason,"model_path":str(path),"model_fingerprint":spec["fingerprint"],"architecture":spec["architecture"],"profile_fingerprint":profile.fingerprint(),"request":{"prompt_tokens":prompt,"generation_tokens":generated,"host_gib":float(host_gib)},"budget_bytes":budget,"estimate":{"model_file_bytes":spec["file_bytes"],"kv_cache_bytes":kv,"runtime_reserve_bytes":overhead,"total_bytes":total},"execution":{"backend":"llama-bench","gpu_layers":0,"threads":max(1,min(8,int(profile.effective_cores))),"batch_size":min(prompt,512)},"notes":["CPU-only planning; F16 K/V cache, context rounded to 256 tokens, and heuristic runtime reserve. Runtime workspace and allocation behavior may differ. This is not proof of fit."]})


def _validate(plan):
    if not isinstance(plan,dict) or plan.get("schema") != _SCHEMA or plan.get("digest") != digest({k:v for k,v in plan.items() if k!="digest"}):
        raise BudgetError("invalid GGUF plan or digest")
    if plan.get("status") != "ESTIMATED":
        raise BudgetError("only feasible estimated GGUF plans can be probed")
    request = plan["request"]
    fresh = fit_gguf(plan["model_path"],request["prompt_tokens"],request["generation_tokens"],request["host_gib"])
    for key in ("model_fingerprint","model_path","profile_fingerprint","request","architecture","estimate","execution"):
        if fresh[key] != plan[key]:
            raise BudgetError(f"GGUF plan is stale or modified: {key}")
    if fresh["status"] != "ESTIMATED":
        raise BudgetError("current hardware cannot fit this plan")
    return min(integer(plan["budget_bytes"],"budget_bytes"),fresh["budget_bytes"])


def _parse_result(raw, prompt, generated, gpu_layers=0):
    try:
        rows = json.loads(raw)
    except (ValueError,UnicodeError) as exc:
        raise BudgetError("invalid llama-bench JSON output") from exc
    if not isinstance(rows,list):
        raise BudgetError("expected llama-bench result array")
    matching = [r for r in rows if isinstance(r,dict) and r.get("n_prompt")==prompt and r.get("n_gen")==generated and r.get("n_gpu_layers")==gpu_layers]
    if len(rows)!=1 or len(matching)!=1:
        raise BudgetError("llama-bench did not report exactly the requested combined workload")
    row = matching[0]
    if row.get("type_k") != "f16" or row.get("type_v") != "f16":
        raise BudgetError("llama-bench did not report the planned F16 KV cache")
    rate = number(row.get("avg_ts"),"avg_ts",0.000001,10**12)
    return {"prompt_tokens":prompt,"generation_tokens":generated,"combined_tokens_per_second":rate,"build_commit":str(row.get("build_commit","unknown"))[:128],"build_number":row.get("build_number") if type(row.get("build_number")) is int else None}


def _observe(pid):
    rss = _rss(pid) or 0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return max(rss,int(line.split()[1])*1024)
    except (OSError,ValueError):
        pass
    return rss


def _execute(command, timeout, limit, gpu_uuid=None, gpu_limit=None):
    started = time.monotonic()
    peak, exact, result = 0,False,None
    vram,samples,next_sample=0,0,started
    env={**os.environ,**gpu_environment(gpu_uuid)} if gpu_uuid else None
    with tempfile.TemporaryDirectory(prefix="tensorbudget-gguf-") as directory:
        out, err = (Path(directory)/f for f in ("stdout","stderr"))
        with out.open("wb") as stdout, err.open("wb") as stderr:
            proc = subprocess.Popen(command,stdout=stdout,stderr=stderr,**({"env":env} if env is not None else {}))
            def reap():
                nonlocal peak,exact
                if hasattr(os,"wait4") and os.name=="posix":
                    pid, status, usage = os.wait4(proc.pid,os.WNOHANG)
                    if pid:
                        proc.returncode = os.waitstatus_to_exitcode(status)
                        peak = max(peak,int(usage.ru_maxrss)*(1 if os.uname().sysname=="Darwin" else 1024))
                        exact = peak>0
                        return proc.returncode
                    return None
                return proc.poll()
            try:
                while True:
                    peak = max(peak,_observe(proc.pid))
                    if gpu_uuid and time.monotonic()>=next_sample:
                        sample=process_memory(proc.pid,gpu_uuid)
                        if sample is not None and sample>0:
                            vram=max(vram,sample)
                            samples+=1
                        next_sample=time.monotonic()+.25
                        if vram>gpu_limit:
                            result="BUDGET_EXCEEDED"
                            break
                    returncode = reap()
                    if peak > limit:
                        result = "BUDGET_EXCEEDED"
                        break
                    if out.stat().st_size > MIB or err.stat().st_size > 4*MIB:
                        result = "OUTPUT_LIMIT"
                        break
                    if returncode is not None:
                        break
                    if time.monotonic()-started >= timeout:
                        result = "TIMEOUT"
                        break
                    time.sleep(0.005)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    proc.wait()
        if out.stat().st_size > MIB or err.stat().st_size > 4*MIB:
            result = "OUTPUT_LIMIT"
        if result is None and proc.returncode != 0:
            result = "RUNTIME_FAILED"
        evidence = {"status":result,"returncode":proc.returncode,"peak_rss_bytes":peak or None,"memory_measurement":"child_peak_rss" if exact else "sampled_peak_rss" if peak else "unavailable","elapsed_seconds":time.monotonic()-started}
        if gpu_uuid:
            evidence.update(gpu_uuid=gpu_uuid,sampled_peak_vram_bytes=vram or None,gpu_samples=samples,gpu_budget_bytes=gpu_limit)
            if result is None:
                logs=err.read_text(encoding="utf-8",errors="replace")
                evidence["reported_offloaded_layers"]=[int(n) for n in re.findall(r"offloaded (\d+)/\d+ layers to GPU",logs)]
        if result is not None:
            with err.open("rb") as stream:
                evidence["runtime_error"] = stream.read(4096).decode("utf-8",errors="replace")
        return evidence, out.read_bytes() if result is None else b""


def probe_gguf(plan, executable, max_seconds=60):
    timeout = number(max_seconds,"max_seconds",0.1,3600)
    budget = _validate(plan)
    binary = shutil.which(executable)
    if not binary:
        raise BudgetError("llama-bench executable not found")
    request, execution = plan["request"],plan["execution"]
    prompt, generated = request["prompt_tokens"],request["generation_tokens"]
    command = [str(Path(binary).resolve()),"-m",plan["model_path"],"-p","0","-n","0","-pg",f"{prompt},{generated}","-ngl","0","-ctk","f16","-ctv","f16","-t",str(execution["threads"]),"-b",str(execution["batch_size"]),"-ub",str(execution["batch_size"]),"-r","1","-o","json"]
    observed, raw = _execute(command,timeout,budget)
    if observed["status"] is None:
        try:
            observed["benchmark"] = _parse_result(raw,prompt,generated)
        except BudgetError as exc:
            observed.update(status="UNVERIFIED",reason=str(exc))
        else:
            observed["status"] = "PROBE_PASSED" if observed["memory_measurement"]=="child_peak_rss" else "UNVERIFIED"
            if observed["status"]=="UNVERIFIED":
                observed["reason"] = "exact child peak RSS unavailable"
    if inspect_gguf(plan["model_path"])["fingerprint"] != plan["model_fingerprint"]:
        observed.update(status="UNVERIFIED",reason="model file changed during probe")
    return _seal({"schema":"tensorbudget.gguf-probe.v1","plan_digest":plan["digest"],"budget_bytes":budget,**observed,"notes":["A single synthetic combined prompt/generation benchmark, not a production workload guarantee. RSS is process resident memory, not total system memory. Monitoring is not an OS-enforced memory limit. Only run a trusted llama-bench executable and trusted model files."]})
