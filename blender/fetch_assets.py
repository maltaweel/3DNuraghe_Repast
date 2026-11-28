"""Download the CC0 assets used by build_scene.py from Poly Haven (https://polyhaven.com, all assets CC0 1.0).

  python3 -I blender/fetch_assets.py        -> blender/assets/<asset>/..., blender/assets/manifest.json

Only images and glTF are fetched (no .blend files, so nothing executable).
"""
import json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets")
API = "https://api.polyhaven.com"
UA = {"User-Agent": "blender-scene-fetch/1.0"}

TEXTURES = {   # name: resolution
    "rock_boulder_dry": "2k",   # limestone-like weathered rock (blocks, default: Nurnet records limestone/marble)
    "dark_rock": "2k",          # dark rock (basalt option)
    "withered_grass": "2k",     # dry grass ground
    "dry_ground_rocks": "2k",   # bare trodden earth (platform, track)
    "bark_brown_02": "1k",      # lever poles, sledge timbers
    "rough_linen": "1k",        # tunics
    "hessian_230": "1k",        # coarse wool-like cloth (cloaks)
}
MAPS = {"Diffuse": "diff", "nor_gl": "nor_gl", "Rough": "rough", "Displacement": "disp"}
MODELS = {   # glTF 1k
    "grass_medium_01": "1k", "grass_medium_02": "1k",
    "shrub_01": "1k", "shrub_02": "1k", "shrub_04": "1k", "wild_rooibos_bush": "1k",
}


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
        f.write(r.read())
    os.replace(path + ".part", path)


def jget(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def main():
    man = {}
    for name, res in TEXTURES.items():
        files = jget(f"{API}/files/{name}"); info = jget(f"{API}/info/{name}")
        ent = dict(type="texture", page=f"https://polyhaven.com/a/{name}", licence="CC0 1.0",
                   authors=list(info.get("authors", {}).keys()), files={})
        for key, short in MAPS.items():
            if key not in files:
                continue
            u = files[key][res]["jpg"]["url"]
            p = os.path.join(OUT, name, os.path.basename(u))
            get(u, p); ent["files"][short] = os.path.relpath(p, HERE); ent.setdefault("urls", []).append(u)
        man[name] = ent
        print("ok", name)
    for name, res in MODELS.items():
        files = jget(f"{API}/files/{name}"); info = jget(f"{API}/info/{name}")
        g = files["gltf"][res]["gltf"]
        base = os.path.join(OUT, name)
        get(g["url"], os.path.join(base, os.path.basename(g["url"])))
        urls = [g["url"]]
        for rel, inc in g["include"].items():
            get(inc["url"], os.path.join(base, rel)); urls.append(inc["url"])
        for extra in ("dry_diff", "Alpha"):   # dry-grass colour variant; alpha masks (the glTF jpgs have none)
            if extra in files:
                u = files[extra][res]["jpg"]["url"]
                get(u, os.path.join(base, "textures", os.path.basename(u))); urls.append(u)
        man[name] = dict(type="model", page=f"https://polyhaven.com/a/{name}", licence="CC0 1.0",
                         authors=list(info.get("authors", {}).keys()),
                         gltf=os.path.relpath(os.path.join(base, os.path.basename(g["url"])), HERE), urls=urls)
        print("ok", name)
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
