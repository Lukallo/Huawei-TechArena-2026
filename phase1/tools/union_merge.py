"""Resolve git conflict markers in an append-only file by keeping both sides (ours, then theirs). Usage: python tools/union_merge.py FILE"""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read(); out = []; mode = None; a = []; b = []
for line in s.splitlines(keepends=True):
    if line.startswith("<<<<<<<"): mode = "a"; continue
    if line.startswith("=======") and mode: mode = "b"; continue
    if line.startswith(">>>>>>>") and mode: out += a + b; a, b, mode = [], [], None; continue
    (a if mode == "a" else b if mode == "b" else out).append(line)
open(p, "w", encoding="utf-8").write("".join(out))
