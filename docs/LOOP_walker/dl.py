import json,urllib.request,os,sys,shutil
tok=os.environ["GH_TOKEN"]; out=sys.argv[1]; tag=sys.argv[2]; names=set(sys.argv[3:])
def call(url,accept="application/vnd.github+json"):
    h={"Authorization":f"Bearer {tok}","Accept":accept}
    return urllib.request.urlopen(urllib.request.Request(url,headers=h))
API="https://api.github.com/repos/Lukallo/Huawei-TechArena-2026"
r=json.load(call(API+"/releases/tags/"+tag)); p=1; got=set()
while True:
    page=json.load(call(f"{API}/releases/{r['id']}/assets?per_page=100&page={p}"))
    if not page: break
    for a in page:
        if a["name"] in names:
            with call(a["url"],"application/octet-stream") as resp, open(f"{out}/{a['name']}","wb") as f: shutil.copyfileobj(resp,f)
            got.add(a["name"]); print("got",a["name"],flush=True)
    p+=1
print("missing",names-got)
