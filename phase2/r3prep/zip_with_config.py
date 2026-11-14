import zipfile, json, sys
src, dst, extra = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
zi = zipfile.ZipFile(src); zo = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
for n in zi.namelist():
    b = zi.read(n)
    if n == "config.json":
        c = json.loads(b); c["settings"].update(extra); b = json.dumps(c).encode()
    zo.writestr(n, b)
zo.close()
