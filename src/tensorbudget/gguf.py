import hashlib
import math
import re
import struct
from pathlib import Path

from .common import BudgetError, MIB

_SCALARS = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"B",10:"Q",11:"q",12:"d"}
_LIMIT = 128 * MIB
_MAX_RECORDS = 1_000_000
_MAX_STRINGS = 4_000_000
_SELECTED = ("general.", "split.")
_FIELDS = (".context_length", ".block_count", ".embedding_length", ".attention.head_count", ".attention.head_count_kv", ".attention.key_length", ".attention.value_length", ".expert_count", ".attention.sliding_window")


class _Reader:
    def __init__(self, stream, size):
        self.stream = stream
        self.bound = min(size, _LIMIT)

    def check(self, count):
        if count < 0 or self.stream.tell() + count > self.bound:
            raise BudgetError("truncated or oversized GGUF metadata")

    def read(self, count):
        self.check(count)
        data = self.stream.read(count)
        if len(data) != count:
            raise BudgetError("truncated GGUF metadata")
        return data

    def skip(self, count):
        self.check(count)
        self.stream.seek(count, 1)

    def unpack(self, fmt):
        return struct.unpack("<"+fmt, self.read(struct.calcsize("<"+fmt)))[0]

    def string(self, retain=True, maximum=MIB):
        count = self.unpack("Q")
        if not retain:
            self.skip(count)
            return None
        if count > maximum:
            raise BudgetError("oversized GGUF string")
        try:
            return self.read(count).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BudgetError("invalid GGUF UTF-8") from exc

    def value(self, kind, retain):
        if kind in _SCALARS:
            value = self.unpack(_SCALARS[kind])
            if kind == 7 and value not in (0,1):
                raise BudgetError("invalid GGUF boolean")
            if not retain:
                return None
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return bool(value) if kind == 7 else value
        if kind == 8:
            return self.string(retain)
        if kind != 9:
            raise BudgetError(f"unsupported GGUF metadata type {kind}")
        item = self.unpack("I")
        count = self.unpack("Q")
        if item in _SCALARS:
            self.skip(count*struct.calcsize("<"+_SCALARS[item]))
        elif item == 8 and count <= _MAX_STRINGS:
            for _ in range(count):
                self.string(False)
        else:
            raise BudgetError("unsupported or oversized GGUF array")
        return None


def _stat(path):
    st = path.stat()
    return {"file_bytes":st.st_size,"mtime_ns":st.st_mtime_ns}


def inspect_gguf(path):
    path = Path(path)
    before = _stat(path)
    size = before["file_bytes"]
    with path.open("rb") as stream:
        r = _Reader(stream,size)
        if r.read(4) != b"GGUF":
            raise BudgetError("expected little-endian GGUF magic")
        version = r.unpack("I")
        if version not in (2,3):
            raise BudgetError("only little-endian GGUF v2/v3 supported")
        n_tensors, n_meta = r.unpack("Q"), r.unpack("Q")
        if not 0 < n_tensors <= _MAX_RECORDS or n_meta > _MAX_RECORDS:
            raise BudgetError("invalid GGUF record count")
        metadata, keys = {}, set()
        for _ in range(n_meta):
            key = r.string(maximum=4096)
            if not key or key in keys:
                raise BudgetError("empty or duplicate GGUF metadata key")
            keys.add(key)
            retain = key.startswith(_SELECTED) or key.endswith(_FIELDS)
            value = r.value(r.unpack("I"),retain)
            if retain and value is not None:
                metadata[key] = value
        tensors, names = [], set()
        count, types = 0, {}
        for _ in range(n_tensors):
            name = r.string(maximum=4096)
            if not name or name in names:
                raise BudgetError("empty or duplicate GGUF tensor name")
            names.add(name)
            rank = r.unpack("I")
            if not 1 <= rank <= 4:
                raise BudgetError("invalid GGUF tensor rank")
            dimensions = [r.unpack("Q") for _ in range(rank)]
            if any(not 0 < d <= 10**12 for d in dimensions):
                raise BudgetError("invalid GGUF tensor dimension")
            elements = math.prod(dimensions)
            if elements > 10**15:
                raise BudgetError("oversized GGUF tensor")
            kind, offset = r.unpack("I"), r.unpack("Q")
            types[str(kind)] = types.get(str(kind),0)+1
            tensors.append((offset,elements,kind,dimensions[0],name))
            count += elements
        alignment = metadata.get("general.alignment",32)
        if type(alignment) is not int or not 1 <= alignment <= MIB or alignment & (alignment-1):
            raise BudgetError("invalid GGUF alignment")
        data_start = (stream.tell()+alignment-1)//alignment*alignment
        payload = size-data_start
        if data_start > _LIMIT or payload <= 0:
            raise BudgetError("missing GGUF tensor data")
        tensors.sort()
        layer_bytes = {}
        for i,(offset,elements,kind,row_width,name) in enumerate(tensors):
            upper = tensors[i+1][0] if i+1<len(tensors) else payload
            if offset % alignment or not 0 <= offset < upper <= payload:
                raise BudgetError("invalid or duplicate GGUF tensor offset")
            match = re.fullmatch(r"blk\.(0|[1-9][0-9]{0,8})\..+",name)
            if match:
                index=match.group(1)
                layer_bytes[index]=layer_bytes.get(index,0)+upper-offset
            layouts = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),30:(1,2)}
            if kind in layouts:
                block,width = layouts[kind]
                if row_width % block or elements//block*width > upper-offset:
                    raise BudgetError("truncated or overlapping GGUF tensor data")
        stream.seek(0)
        h = hashlib.sha256()
        remaining = data_start
        while remaining:
            chunk = stream.read(min(MIB,remaining))
            if not chunk:
                raise BudgetError("truncated GGUF header")
            h.update(chunk)
            remaining -= len(chunk)
    if _stat(path) != before:
        raise BudgetError("GGUF changed during inspection")
    architecture = metadata.get("general.architecture")
    fields = {suffix[1:]:metadata.get(str(architecture)+suffix) for suffix in _FIELDS}
    return {"format":"gguf","version":version,"architecture":architecture,"name":metadata.get("general.name"),"tensor_count":n_tensors,"stored_elements":count,"tensor_bytes":payload,"data_offset":data_start,"file_bytes":size,"tensor_type_counts":types,"layer_tensor_span_bytes":layer_bytes,"non_layer_tensor_span_bytes":payload-sum(layer_bytes.values()),"model":fields,"split_count":metadata.get("split.count",1),"fingerprint":{**before,"header_sha256":h.hexdigest()},"notes":["Metadata only; tensor weights are not loaded or hashed. Tensor bytes include alignment padding. Unknown quantization layouts are not size-validated."]}
