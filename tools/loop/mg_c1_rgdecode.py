"""Decode rowid object array from an npz WITHOUT unpickling: memo-aware opcode walk (pickletools.genops parses only)."""
import zipfile, pickletools, numpy as np, sys
z = zipfile.ZipFile(sys.argv[1]); b = z.read('rowid.npy')
hl = int.from_bytes(b[8:10], 'little'); body = b[10 + hl:]
memo = []; last = None; out = []
for op, arg, pos in pickletools.genops(body):
    n = op.name
    if n in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
        last = arg
        if isinstance(arg, str) and arg.startswith('row_'): out.append(arg)
    elif n == 'MEMOIZE': memo.append(last)
    elif n in ('BINGET', 'LONG_BINGET'):
        v = memo[arg]; last = v
        if isinstance(v, str) and v.startswith('row_'): out.append(v)
    elif n not in ('MARK', 'APPENDS', 'APPEND', 'FRAME'):
        last = None
print(len(out), len(set(out)))
np.save(sys.argv[2], np.array(out, dtype='U40'))
