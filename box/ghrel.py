#!/usr/bin/env python3
"""GitHub release download/upload without gh (standard library only). Token: $GH_TOKEN, else the one git's
credential store saved in ~/.git-credentials (https://user:TOKEN@github.com).

  python box/ghrel.py download TAG [NAME]     # all assets of release TAG (or just NAME) into the current dir
  python box/ghrel.py upload TAG FILE         # creates release TAG if missing, replaces an asset with the same name
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

REPO = "Lukallo/Huawei-TechArena-2026"
API = f"https://api.github.com/repos/{REPO}"


def token():
    t = os.environ.get("GH_TOKEN")
    if not t and os.path.exists(os.path.expanduser("~/.git-credentials")):
        m = re.search(r"https://[^:\s]+:([^@\s]+)@github\.com", open(os.path.expanduser("~/.git-credentials")).read())
        t = m and m.group(1)
    sys.exit("no token: set GH_TOKEN or clone once with git's credential store on") if not t else None
    return t


def call(url, data=None, method=None, accept="application/vnd.github+json", ctype=None):
    h = {"Authorization": f"Bearer {token()}", "Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
    if ctype:
        h["Content-Type"] = ctype
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method))


def release(tag, create=False):
    try:
        return json.load(call(f"{API}/releases/tags/{tag}"))
    except urllib.error.HTTPError as e:
        if e.code != 404 or not create:
            raise
        body = json.dumps({"tag_name": tag, "target_commitish": "claude-dev", "name": tag}).encode()
        return json.load(call(f"{API}/releases", body, "POST", ctype="application/json"))


cmd, tag = sys.argv[1], sys.argv[2]
if cmd == "download":
    for a in release(tag)["assets"]:
        if len(sys.argv) > 3 and a["name"] != sys.argv[3]:
            continue
        with call(a["url"], accept="application/octet-stream") as r, open(a["name"], "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        print("downloaded", a["name"], a["size"])
elif cmd == "upload":
    path = sys.argv[3]; name = os.path.basename(path); rel = release(tag, create=True)
    for a in rel["assets"]:
        if a["name"] == name:
            call(a["url"], method="DELETE")
    up = rel["upload_url"].split("{")[0] + f"?name={name}"
    ctype = "text/csv" if name.endswith(".csv") else "application/octet-stream"
    a = json.load(call(up, open(path, "rb").read(), "POST", ctype=ctype))
    print("uploaded", a["name"], a["size"])
