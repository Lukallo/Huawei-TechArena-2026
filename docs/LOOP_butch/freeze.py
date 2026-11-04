"""butch: FREEZE manifest. python freeze.py OUT.tsv  (role<TAB>name<TAB>release<TAB>local path) lines on stdin -> sha256/md5/size"""
import sys, hashlib, os
out = open(sys.argv[1], "w"); out.write("role\tname\trelease\tsize\tsha256\tmd5\tnote\n")
for ln in sys.stdin:
    if not ln.strip() or ln.startswith("#"): continue
    role, name, rel, path, *note = ln.rstrip("\n").split("\t")
    h, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b); m.update(b)
    out.write(f"{role}\t{name}\t{rel}\t{os.path.getsize(path)}\t{h.hexdigest()}\t{m.hexdigest()}\t{note[0] if note else ''}\n")
