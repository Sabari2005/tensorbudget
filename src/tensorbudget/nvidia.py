import csv
import os
import re
import shutil
import subprocess

from .common import MIB, BudgetError

_UUID = re.compile(r"GPU-[0-9a-fA-F-]{16,64}\Z")


def valid_uuid(value):
    return isinstance(value,str) and _UUID.fullmatch(value) is not None


def select_device(profile,index):
    matches=[d for d in profile.accelerators if d.get("kind")=="nvidia" and d.get("index")==index]
    if len(matches)!=1:
        return None
    device=matches[0]
    if not valid_uuid(device.get("uuid")) or type(device.get("free_bytes")) is not int or device["free_bytes"]<0:
        return None
    return device


def gpu_environment(uuid):
    if not valid_uuid(uuid):
        raise BudgetError("a physical NVIDIA GPU UUID is required")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and uuid not in visible.split(","):
        raise BudgetError("CUDA_VISIBLE_DEVICES restrictions must include the requested physical GPU UUID")
    return {"CUDA_VISIBLE_DEVICES":uuid,"CUDA_DEVICE_ORDER":"PCI_BUS_ID"}


def parse_process_memory(raw,pid,uuid):
    if not valid_uuid(uuid):
        return None
    samples=[]
    try:
        for fields in csv.reader(raw.splitlines(),skipinitialspace=True):
            if len(fields)!=3:
                continue
            process,device,memory=(v.strip() for v in fields)
            if process==str(pid) and device==uuid and memory.isdecimal():
                samples.append(int(memory)*MIB)
    except (ValueError,csv.Error):
        return None
    return sum(samples) if samples else None


def process_memory(pid,uuid):
    binary=shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        result=subprocess.run([binary,"--query-compute-apps=pid,gpu_uuid,used_gpu_memory","--format=csv,noheader,nounits"],
                              capture_output=True,text=True,timeout=.8,check=True)
        return parse_process_memory(result.stdout,pid,uuid)
    except (OSError,subprocess.SubprocessError,UnicodeError):
        return None


def assess_cuda(result,limit,observed,samples,expected_uuid=None):
    evidence=result.get("device_telemetry",{})
    reserved=evidence.get("peak_reserved_bytes")
    allocated=evidence.get("peak_allocated_bytes")
    direct=evidence.get("sampled_process_vram_bytes")
    if type(direct) is int and direct>0:
        observed=max(observed,direct)
        samples+=1
    result["device_telemetry"]={**evidence,"sampled_process_peak_vram_bytes":observed or None,"process_samples":samples,
                                "budget_bytes":limit,"measurement_scope":"PyTorch allocator peak and sampled own-process NVIDIA device memory"}
    if result["status"]=="PASSED":
        if expected_uuid is not None and (evidence.get("gpu_uuid")!=expected_uuid or result.get("backend")!="torch_cuda"):
            result.update(status="UNVERIFIED",reason="worker GPU identity does not match requested device")
        elif type(reserved) is not int or type(allocated) is not int or not 0<allocated<=reserved or not samples or not observed:
            result.update(status="UNVERIFIED",reason="CUDA allocation or process-device-memory evidence unavailable")
        elif max(reserved,observed)>limit:
            result.update(status="BUDGET_EXCEEDED",reason="CUDA memory evidence exceeds device budget")
    return result
