import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20


class BudgetError(Exception):
    pass


def integer(value, name, minimum=1, maximum=10**12):
    if type(value) is not int or not minimum <= value <= maximum:
        raise BudgetError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def number(value, name, minimum=0.0, maximum=10**12):
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise BudgetError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


def mapping(value, name):
    if not isinstance(value, dict):
        raise BudgetError(f"{name} must be an object")
    return value


def expect_keys(obj, required, allowed, name):
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(allowed)
    if missing or extra:
        raise BudgetError(f"{name}: missing={sorted(missing)}, unknown={sorted(extra)}")


def choice(value, options, name):
    if value not in options:
        raise BudgetError(f"{name} must be one of {', '.join(options)}")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_document(path):
    path = Path(path)
    if path.stat().st_size > 8 * MIB:
        raise BudgetError("configuration exceeds 8 MiB")
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise BudgetError("YAML files require the yaml extra") from exc
        try:
            return yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise BudgetError("invalid YAML document") from exc
    return json.loads(raw)


def write_document(path, obj):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".tensorbudget-", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
