import struct, glob, os

GGML_TYPES = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1',
    8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K',
    14: 'Q6_K', 15: 'Q8_K', 30: 'BF16'
}
BLOCK_INFO = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 15: (256, 292), 30: (1, 2)
}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', errors='replace')

def skip_val(f, t):
    if t in (0, 1, 7): f.read(1)
    elif t in (2, 3): f.read(2)
    elif t in (4, 5, 6): f.read(4)
    elif t in (10, 11, 12): f.read(8)
    elif t == 8: read_str(f)
    elif t == 9:
        et, ln = struct.unpack('<IQ', f.read(12))
        for _ in range(ln): skip_val(f, et)
    else: raise ValueError(t)

classes = {}
by_type = {}
def add(cls, typ, nb):
    classes[cls] = classes.get(cls, 0) + nb
    k = (cls, typ)
    by_type[k] = by_type.get(k, 0) + nb

for path in sorted(glob.glob(r'D:\WinInfer\models\qwen4-35b-a3b\verified\*.gguf')):
    is_mtp = 'mtp-' in os.path.basename(path)
    with open(path, 'rb') as f:
        magic = f.read(4)
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        for _ in range(nkv):
            read_str(f)
            skip_val(f, struct.unpack('<I', f.read(4))[0])
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tid = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            ne = 1
            for d in dims: ne *= d
            bs, bb = BLOCK_INFO.get(tid, (1, 0))
            nb = (ne // bs) * bb
            tname = GGML_TYPES.get(tid, f'T{tid}')
            if is_mtp: cls = 'MTP_sidecar'
            elif 'ple_ngram' in name or 'per_layer_token_embd' in name or 'ngram' in name: cls = 'PLE_table_mmap'
            elif 'exps.' in name: cls = 'MoE_routed_exps'
            elif 'shexp' in name: cls = 'MoE_shared_exp'
            elif 'ffn_gate_inp' in name: cls = 'MoE_router'
            elif 'attn_qkv_gate' in name or 'ssm_out' in name or 'ssm_beta_alpha' in name or 'ssm_' in name: cls = 'DeltaNet'
            elif 'attn_' in name or 'indexer.' in name: cls = 'FullAttention'
            elif 'output.weight' in name: cls = 'lm_head'
            elif 'token_embd' in name: cls = 'token_embd'
            elif 'hc_' in name: cls = 'HyperConn'
            elif 'ple_' in name: cls = 'PLE_proj'
            else: cls = 'Other_norms'
            add(cls, tname, nb)

print('=== DENSE TENSOR INVENTORY BY CLASS ===')
dense_tot = 0
for cls, nb in sorted(classes.items(), key=lambda x: -x[1]):
    mb = nb / (1024 * 1024)
    print(f'{cls:18s}: {mb:9.2f} MiB')
    if cls in ('DeltaNet', 'FullAttention', 'MoE_shared_exp', 'MoE_router', 'lm_head', 'HyperConn', 'Other_norms'):
        dense_tot += nb
mtp_mb = classes.get('MTP_sidecar', 0)
print(f'--- TOTAL DENSE SET (no MTP/PLE/routed/embd): {dense_tot / (1024 * 1024):.2f} MiB ---')
print(f'--- WITH MTP_sidecar: {(dense_tot + mtp_mb) / (1024 * 1024):.2f} MiB ---')
print('--- Free VRAM (GTX 1650 Optimus idle): 3296.75 MiB ---')
print('\n=== BREAKDOWN BY (CLASS, TYPE) >= 1 MiB ===')
for (cls, typ), nb in sorted(by_type.items(), key=lambda x: (x[0][0], -x[1])):
    if nb >= 1024 * 1024:
        print(f'{cls:18s} {typ:6s}: {nb / (1024 * 1024):9.2f} MiB')
