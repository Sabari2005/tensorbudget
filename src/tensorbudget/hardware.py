import os
import csv
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .common import MIB, digest


def _read_int(path):
    try:
        value = Path(path).read_text().strip()
        return int(value) if value != "max" else None
    except (OSError, ValueError):
        return None


def _memory():
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.strip().split()[0]) * 1024
        return values["MemTotal"], values["MemAvailable"]
    except (OSError, KeyError, ValueError):
        pass
    try:
        import psutil
        info = psutil.virtual_memory()
        return int(info.total), int(info.available)
    except ImportError:
        pass
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        return page * os.sysconf("SC_PHYS_PAGES"), page * os.sysconf("SC_AVPHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None, None


def _cgroup_root():
    root = Path("/sys/fs/cgroup")
    try:
        for row in Path("/proc/self/cgroup").read_text().splitlines():
            if row.startswith("0::"):
                candidate = root / row[3:].lstrip("/")
                if candidate.is_dir():
                    return candidate
    except OSError:
        pass
    return root


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":",1)[1].strip()[:256]
    except (OSError,ValueError,IndexError):
        pass
    return platform.processor()[:256] or None


def _nvidia():
    if not shutil.which("nvidia-smi"):
        return []
    try:
        command = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"]
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=3)
        devices = []
        for row in csv.reader(result.stdout.splitlines(),skipinitialspace=True):
            index, uuid, name, total, free, driver = [part.strip() for part in row]
            devices.append({"kind": "nvidia", "index": int(index), "uuid":uuid, "name": name, "total_bytes": int(total)*MIB, "free_bytes": int(free)*MIB, "driver": driver, "execution_supported": False})
        return devices
    except (subprocess.SubprocessError, OSError, ValueError):
        return []


@dataclass(frozen=True)
class DeviceProfile:
    os: str
    architecture: str
    logical_cores: int
    effective_cores: float
    installed_bytes: int | None
    available_bytes: int | None
    cgroup_limit_bytes: int | None
    cgroup_available_bytes: int | None
    effective_available_bytes: int | None
    accelerators: tuple
    cpu_model: str | None = None

    @classmethod
    def detect(cls):
        installed, available = _memory()
        root = _cgroup_root()
        limit = _read_int(root / "memory.max")
        current = _read_int(root / "memory.current")
        cg_available = max(0, limit-current) if limit is not None and current is not None else None
        candidates = [n for n in (available, cg_available, limit) if n is not None]
        effective_available = min(candidates) if candidates else None
        cores = os.cpu_count() or 1
        try:
            effective_cores = float(len(os.sched_getaffinity(0)))
        except (AttributeError, OSError):
            effective_cores = float(cores)
        try:
            quota, period = (root / "cpu.max").read_text().split()
            if quota != "max" and int(period) > 0:
                effective_cores = min(effective_cores, int(quota)/int(period))
        except (OSError, ValueError):
            pass
        return cls(platform.system(), platform.machine(), cores, effective_cores, installed, available, limit, cg_available, effective_available, tuple(_nvidia()), _cpu_model())

    def to_dict(self):
        result = asdict(self)
        result["accelerators"] = list(self.accelerators)
        return result

    def fingerprint(self):
        stable = self.to_dict()
        for key in ("available_bytes", "cgroup_available_bytes", "effective_available_bytes"):
            stable.pop(key)
        stable["accelerators"] = [{k:v for k,v in gpu.items() if k != "free_bytes"} for gpu in stable["accelerators"]]
        return digest(stable)
