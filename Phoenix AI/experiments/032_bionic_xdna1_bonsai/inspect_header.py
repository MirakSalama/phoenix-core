"""Read compact GGUF metadata and tensor descriptors without reading weight payloads."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import struct
import sys


FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
           6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
LAYOUT = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2),
          41: ("Q1_0", 128, 18)}


def unpack(f, form):
    return struct.unpack("<" + form, f.read(struct.calcsize("<" + form)))[0]


def string(f, keep=True):
    length = unpack(f, "Q")
    if keep:
        return f.read(length).decode()
    f.seek(length, 1)


def value(f, typ):
    if typ == 8:
        return string(f)
    if typ == 9:
        subtype, count = unpack(f, "I"), unpack(f, "Q")
        if count <= 150:
            return [value(f, subtype) for _ in range(count)]
        if subtype == 8:
            for _ in range(count):
                string(f, keep=False)
        else:
            f.seek(count * struct.calcsize("<" + FORMATS[subtype]), 1)
        return {"entry_count": count}
    return unpack(f, FORMATS[typ])


def parse(path):
    metadata = {}
    tensors = []
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF"
        version, n, k = unpack(f, "I"), unpack(f, "Q"), unpack(f, "Q")
        assert version == 3
        for _ in range(k):
            key = string(f)
            data = value(f, unpack(f, "I"))
            if key.startswith("tokenizer.chat_template"):
                continue
            metadata[key] = data
        for _ in range(n):
            name = string(f)
            shape = tuple(unpack(f, "Q") for _ in range(unpack(f, "I")))
            typ = unpack(f, "I")
            offset = unpack(f, "Q")
            tensors.append((offset, name, shape, typ))
        align = metadata.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
    groups = defaultdict(Counter)
    families = Counter()
    details = []
    end = start
    for offset, name, shape, typ in sorted(tensors):
        label, block, sz = LAYOUT[typ]
        count = math.prod(shape)
        assert count % block == 0
        size = count // block * sz
        assert end <= start + offset < end + align
        end = start + offset + size
        groups[label].update({"tensors": 1, "elements": count, "storage_bytes": size})
        family = re.sub(r"(?<=\.)\d+(?=\.)", "*", name)
        families[(family, shape, label)] += 1
        details.append(dict(name=name, dimensions_ggml_order=shape, type=label, elements=count,
                            storage_bytes=size, offset_from_tensor_data=offset))
    disk = path.stat().st_size
    assert end <= disk < end + align
    return {"file": path.name, "file_bytes": disk, "gguf_version": version, "metadata_keys": k,
            "metadata": metadata, "tensor_payload_offset": start, "tensor_count": n,
            "stored_tensor_elements": sum(i["elements"] for i in groups.values()),
            "stored_tensor_bytes": sum(i["storage_bytes"] for i in groups.values()), "by_type": groups,
            "families": [dict(pattern=name, dimensions_ggml_order=shape, type=typ, count=count)
                         for (name, shape, typ), count in sorted(families.items())], "tensors": details}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = {kind: parse(folder / filename) for kind, filename in [
        ("text_model", "Bonsai-27B-Q1_0.gguf"), ("vision_projector", "mmproj-Bonsai-27B-BF16.gguf")]}
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for kind, obj in result.items():
        print(kind, obj["stored_tensor_elements"], obj["stored_tensor_bytes"], obj["by_type"])
        print({k:v for k,v in obj["metadata"].items() if not k.startswith("tokenizer.") and len(str(v))<92})
