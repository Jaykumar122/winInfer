import struct, json

p = r"D:\WinInfer\models\dflash2\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"

def rstr(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

TYPES = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}

def rval(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if n > 64:
            if et == 8:
                vals = [rstr(f) for _ in range(n)]
                return {
                    "array_len": n,
                    "first": vals[:3],
                    "last": vals[-3:],
                    "has_mask": "<|MASK|>" in vals,
                    "mask_idx": vals.index("<|MASK|>") if "<|MASK|>" in vals else -1,
                }
            elif et in TYPES:
                _, sz = TYPES[et]
                f.seek(n * sz, 1)
                return {"array_len": n, "elem_type": et}
        return [rval(f, et) for _ in range(n)]
    fmt, sz = TYPES[t]
    return struct.unpack(fmt, f.read(sz))[0]

TNAME = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 30: "BF16"}

with open(p, "rb") as f:
    magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
    meta = {}
    for _ in range(nkv):
        k = rstr(f)
        t = struct.unpack("<I", f.read(4))[0]
        meta[k] = rval(f, t)
    tensors = []
    counts = {}
    for _ in range(nt):
        name = rstr(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        tt, off = struct.unpack("<IQ", f.read(12))
        tn = TNAME.get(tt, f"T{tt}")
        counts[tn] = counts.get(tn, 0) + 1
        tensors.append({"name": name, "dims": dims, "type": tn, "offset": off})

out = {
    "magic": magic.decode("ascii", "replace"),
    "version": ver,
    "n_tensors": nt,
    "n_kv": nkv,
    "type_counts": counts,
    "metadata": meta,
    "tensors": tensors,
}
with open(r"D:\WinInfer\artifacts\campaign_016\dflash2_gguf_inventory.json", "w", encoding="utf-8") as o:
    json.dump(out, o, indent=2)

print(f"magic={out['magic']} version={ver} n_tensors={nt} n_kv={nkv} counts={counts}")
for k, v in meta.items():
    if k not in ("tokenizer.ggml.merges",):
        print(f"  {k} = {v}")
print("--- ALL TENSORS ---")
for t in tensors:
    print(f"  {t['name']:45s} {str(t['dims']):18s} {t['type']:5s} @{t['offset']}")
