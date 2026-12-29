"""Generate paired navigation tasks. No weights or simulation dependencies needed."""
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

import numpy as np

MINE = "https://github.com/LTU-RAI/PERSEPHONE-WORLDS"
BLOB = "2dd7661ef7bc0287309c8ad2967cca1a00e280b9"
# Section centres in original OBJ metres. Only translate the coordinate origin.
CENTRES = [(-20, -6.15, .35), (19, -6.5, .52), (32, -6.05, .58),
           (59, -6.4, .67), (82, -6.55, .95)]
GREY = [.57, .63, .68, 1]
GOLD = [.98, .61, .09, 1]
WOOD = [.47, .29, .14, 1]
ROCK = [.43, .39, .36, 1]


def box(name, xyz, size, color=GREY):
    return dict(name=name, kind="box", position=xyz,
                half_extents=[v / 2 for v in size], color=color)


def column(name, xy, r, h=2.85, color=GOLD):
    return dict(name=name, kind="cylinder", position=[*xy, h/2],
                radius=r, height=h, color=color)


def case(family, layout, variant, bounds, obs, path):
    key = f"{family}_{layout:02d}_{variant}"
    mine = family == "G1"
    spec = dict(map_id=key, scenario=family, source="paired_navigation_v1",
                split="development", start_pos=path[0], target_pos=path[-1],
                xy_half_extents=bounds, obstacle_sensor_range=8.0,
                episode_len_sec=50, obstacles=obs)
    if mine:
        spec.update(source_url=MINE, license="CC BY 4.0",
                    notes="Koutzi small crop. Synthetic debris variant. Use terrain adapter.")
    else:
        spec.update(navigation_z_bounds=[.08, 2.75])
    return dict(id=key, layout=layout, variant=variant, seed=472100+layout,
                map=spec, qa_waypoints=path)


def corners():
    for i in range(10):
        s = 1 if i % 2 == 0 else -1
        w = 2 + .15*(i//2)
        h = w/2
        # First leg x=-2, second leg y=2 (before reflecting the y axis).
        def wall(name, x0, x1, y0, y1):
            return box(name, [(x0+x1)/2, s*(y0+y1)/2, 1.45],
                       [x1-x0, y1-y0, 2.9])
        fixed = [wall("outer", -2-h-.15, -2-h, -4, 2+h),
                 wall("back", -2-h-.15, 4.3, 2+h, 2+h+.15),
                 wall("inside", -2+h, 4.3, -4, 2-h)]
        for v in ("empty", "hidden", "visible"):
            obs = fixed.copy()
            if v != "empty":
                x = .35 if v == "hidden" else -1.85
                obs.append(column("post", [x, 2*s], .18 + .02*(i//2)))
            path = [(-2, -3.25*s, 1.2), (-2.47, 1.47*s, 1.2),
                    (-2.47, 2.56*s, 1.2), (1.4, 2.56*s, 1.2), (3.65, 2*s, 1.2)]
            yield case("F1", i, v, [4.3, 4], obs, path)


def industrial():
    for i in range(5):
        offset = (i-2)*.08
        fixed = [box("side_"+str(s), [0, 1.35*s, 1.42], [12, .14, 2.84])
                 for s in (-1, 1)]
        fixed.append(box("roof", [0, 0, 2.72], [12, 2.7, .10]))
        for v in ("over", "under", "lateral", "sequence"):
            obs = fixed.copy()
            path = [(-5.5, 0, 1.23)]
            if v in ("over", "sequence"):
                obs.append(box("cabinet", [-3, 0, .72+offset/2], [.6, 2.6, 1.44+offset]))
                path += [(-3.85, 0, 1.99), (-2.3, 0, 1.99)]
            if v in ("under", "sequence"):
                obs.append(box("duct", [0, 0, 1.93+offset/2], [.44, 2.6, 1.54-offset], GOLD))
                path += [(-.77, 0, .62), (.77, 0, .62)]
            if v in ("lateral", "sequence"):
                side = (-1)**i
                # Single-rack cases must vary beyond the two reflection choices.
                rack_x = 3 + offset if v == "lateral" else 3
                obs.append(box("rack", [rack_x, -.46*side, 1.36], [.8, 1.7, 2.72]))
                path += [(2.2, .82*side, 1.2), (3.83, .82*side, 1.2)]
            path.append((5.5, 0, 1.23))
            yield case("F2", i, v, [6, 1.45], obs, path)


def forests():
    for i in range(8):
        rng = random.Random(472100+i)
        obs = []
        for j in range(8):
            for s in (-1, 1):
                xy = [-5.15+1.45*j+rng.uniform(-.22, .22),
                      s*rng.uniform(1.42, 2.6)]
                obs.append(column(f"tree_{j}_{s}", xy, rng.uniform(.12, .27), 3.8, WOOD))
        side = (-1)**i
        obs.extend([column("fork", [1.8, 1.12*side], .22, 3.7, WOOD),
                    column("stump", [-1.95, -1.2*side], .18, 3.3, WOOD),
                    column("bend", [-.3, -.28*side], .23, 3.6, WOOD)])
        for v in ("trunks", "branch", "branch_log"):
            items = obs.copy()
            path = [(-5.55, 0, 1.1)]
            if v == "branch_log":
                items.append(box("fallen_log", [-1.95, 0, .55], [.38, 2.4, 1.1], WOOD))
                path += [(-2.8, 0, 1.62), (-1.45, .2*side, 1.62)]
            path.append((-.3, .58*side, 1.14))
            if v != "trunks":
                items.append(box("low_branch", [1.8, .12*side, 1.26],
                                 [.27, 2.2, .32], [.28, .42, .22, 1]))
                path += [(1.18, 0, .62), (2.4, 0, .62)]
            path.append((5.55, 0, 1.1))
            yield case("F3", i, v, [6, 3.2], items, path)


def mine_cases():
    for i, centre in enumerate(CENTRES):
        for v in ("clear", "debris"):
            obs = [dict(kind="mesh", mesh_path=f"mine_{i}.obj", position=[0, 0, 0],
                        name="Koutzi", color=ROCK)]
            if v == "debris":
                obs += [column("rock", [0, -.4], .5, 1.65, ROCK),
                        column("rubble", [-.59, -.5], .27, .84, ROCK)]
            path = [(-4, 0, 1.22), (-1.35, .42, 1.22), (1.35, .42, 1.22), (4, 0, 1.22)]
            item = case("G1", i, v, [5, 2.3], obs, path)
            item.update(obj_centre=centre, blob=BLOB)
            yield item


def crop_obj(raw, out):
    digest = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if digest != BLOB:
        raise ValueError(f"Expected Git blob {BLOB}, got {digest}")
    points, faces = [], []
    for line in raw.splitlines():
        if line.startswith(b"v "):
            points.append(line.split()[1:4])
        elif line.startswith(b"f "):
            ids = [int(t.split(b"/")[0])-1 for t in line.split()[1:]]
            if len(ids) != 3 or min(ids) < 0:
                raise ValueError("Expected triangular faces with positive OBJ indices")
            faces.append(ids)
    verts, tri = np.array(points, float), np.array(faces)
    for i, centre in enumerate(CENTRES):
        local = verts - centre + [0, 0, 1.22]
        # Keep an extra 8+ metres for first-return rays, no scaling or remeshing.
        inside = np.all(abs(verts-centre) <= [14., 11., 10.], axis=1)
        used, remap = np.unique(tri[inside[tri].any(axis=1)], return_inverse=True)
        with (out/f"mine_{i}.obj").open("w", newline="\n") as stream:
            stream.write("# Koutzi small, PERSEPHONE-WORLDS (CC BY 4.0), translated crop\n")
            np.savetxt(stream, local[used], fmt="v %.6f %.6f %.6f")
            np.savetxt(stream, remap.reshape(-1, 3)+1, fmt="f %d %d %d")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--obj", type=Path)
    group.add_argument("--download", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cases = [*corners(), *industrial(), *forests()]
    if args.obj or args.download:
        if args.download:
            req = urllib.request.Request(MINE.replace("github.com/", "api.github.com/repos/") +
                    "/git/blobs/" + BLOB, headers={"Accept": "application/vnd.github.raw+json"})
            with urllib.request.urlopen(req, timeout=240) as r:
                raw = r.read()
        else:
            raw = args.obj.read_bytes()
        crop_obj(raw, out)
        cases.extend(mine_cases())
    geometries = {json.dumps(c["map"]["obstacles"], sort_keys=True) for c in cases}
    if len(geometries) != len(cases):
        raise ValueError("Duplicate obstacle layout")
    for item in cases:
        (out/(item["id"]+".json")).write_text(json.dumps(item, indent=2)+"\n", encoding="utf-8")
    print(f"Built {len(cases)} development cases in {out}")


if __name__ == "__main__":
    main()
