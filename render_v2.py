"""v2 replay: real terrain (Copernicus DEM GLO-30), workers, tools, construction methods, source captions.

  ./o3d_env.sh .venv/bin/python render_v2.py output/site_gid4362
  ./o3d_env.sh .venv/bin/python render_v2.py output/webster

Reads the same event logs as render3d.py; writes videos/<scenario>_v2.mp4 and stills. Everything that is drawn
but not in the model (people's look, tools' shapes, vegetation, colours, quarry pile layout) is FOR SHOW; see
the title card and README.
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, time
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import open3d as o3d
from open3d.visualization import rendering
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import shapefile

from render3d import Replay   # slot allocator and event parsing

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEM = os.environ.get("NURAGHE_DEM", os.path.join(ROOT, "data", "sardinia_dem_GLO30_25832.tif"))  # Copernicus DEM GLO-30, EPSG:25832
SLOPE = os.environ.get("NURAGHE_SLOPE", os.path.join(ROOT, "data", "sardinia_slope_deg_25832.tif"))
NURNET = os.path.join(ROOT, "data/nurnet_nuraghi")
SITES_HAUL = os.path.join(ROOT, "cache/sites_haul.csv")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

STONE = {"basalt": (0.37, 0.36, 0.35), "limestone/marble": (0.80, 0.77, 0.68), "granite": (0.72, 0.67, 0.63),
         "metamorphic": (0.55, 0.53, 0.50), "acid volcanic": (0.66, 0.56, 0.50), "trachyte": (0.66, 0.56, 0.50)}
SKIN = [(0.62, 0.45, 0.33), (0.55, 0.39, 0.28), (0.68, 0.50, 0.37), (0.48, 0.34, 0.25)]
CLOTH = [(0.55, 0.45, 0.32), (0.72, 0.66, 0.52), (0.45, 0.36, 0.26), (0.62, 0.52, 0.38), (0.50, 0.42, 0.36),
         (0.66, 0.58, 0.46), (0.40, 0.33, 0.27)]
WOOD = (0.45, 0.32, 0.20)
ROPE = (0.70, 0.62, 0.45)


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


# ---------------------------------------------------------------------------------------------------------
# geometry helpers: oriented boxes
CUBE_F = np.array([
    [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], [[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1]],
    [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]], [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]],
    [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]],
    float).reshape(24, 3) * 0.5
CUBE_N = np.repeat(np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float), 4, 0)
CUBE_T = (np.arange(6)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])[None]).reshape(-1, 3)


def Rz(a):
    a = np.asarray(a, float); c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def Ry(a):
    a = np.asarray(a, float); c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


class Batch:
    """Accumulates oriented boxes; builds one TriangleMesh."""

    def __init__(self):
        self.parts = []

    def add(self, C, R, S, col):
        C = np.atleast_2d(np.asarray(C, float))
        n = len(C)
        if n == 0:
            return
        R = np.broadcast_to(np.asarray(R, float), (n, 3, 3))
        S = np.broadcast_to(np.asarray(S, float), (n, 3))
        col = np.broadcast_to(np.asarray(col, float), (n, 3))
        self.parts.append((C, R, S, col))

    def seg(self, P, Q, w, col):
        """Thin boxes from P to Q (n,3)."""
        P, Q = np.atleast_2d(P), np.atleast_2d(Q)
        d = Q - P
        L = np.linalg.norm(d, axis=1) + 1e-9
        x = d / L[:, None]
        up = np.where(np.abs(x[:, 2:3]) > 0.95, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
        y = np.cross(up, x); y /= np.linalg.norm(y, axis=1)[:, None]
        z = np.cross(x, y)
        R = np.stack([x, y, z], -1)
        self.add((P + Q) / 2, R, np.stack([L, np.full_like(L, w), np.full_like(L, w)], 1), col)

    def mesh(self):
        if not self.parts:
            return None
        C = np.concatenate([p[0] for p in self.parts]); R = np.concatenate([p[1] for p in self.parts])
        S = np.concatenate([p[2] for p in self.parts]); col = np.concatenate([p[3] for p in self.parts])
        n = len(C)
        loc = CUBE_F[None] * S[:, None, :]
        V = np.einsum("nij,nkj->nki", R, loc) + C[:, None, :]
        N = np.einsum("nij,kj->nki", R, CUBE_N)
        T = (CUBE_T[None] + (np.arange(n) * 24)[:, None, None]).reshape(-1, 3)
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.reshape(-1, 3)),
                                      o3d.utility.Vector3iVector(T.astype(np.int32)))
        m.vertex_normals = o3d.utility.Vector3dVector(N.reshape(-1, 3))
        m.vertex_colors = o3d.utility.Vector3dVector(np.repeat(np.clip(col, 0, 1), 24, 0))
        return m


HAIR = [(0.10, 0.08, 0.06), (0.18, 0.12, 0.08), (0.08, 0.07, 0.07), (0.28, 0.18, 0.11)]
LEATHER = (0.30, 0.20, 0.12)


def figures(B, feet, yaw, lean=None, stride=None, reach=None, cloth=None, skin=None, ids=None, kneel=None):
    """Low-poly people, ~1.7 m, dressed after Nuragic bronze figurines (bronzetti): short belted tunic / kilt,
    some with a short cloak or a round cap, bare arms and legs, sandals. FOR SHOW: inspired by the figurines,
    not a reconstruction of builders' dress. No weapons, no horned helmets."""
    feet = np.atleast_2d(np.asarray(feet, float)).copy(); n = len(feet)
    if n == 0:
        return
    lean = np.zeros(n) if lean is None else np.asarray(lean, float)
    stride = np.zeros(n) if stride is None else np.asarray(stride, float)
    reach = np.zeros(n) if reach is None else np.asarray(reach, float)
    ids = np.arange(n) if ids is None else np.asarray(ids)
    cloth = np.broadcast_to(np.asarray(cloth, float), (n, 3))
    skin = np.broadcast_to(np.asarray(skin, float), (n, 3))
    hair = np.array(HAIR)[ids % 4]
    if kneel is not None:
        feet[:, 2] -= 0.45 * np.asarray(kneel, float)
    Rf = Rz(yaw) @ Ry(lean)
    def part(off, S, col, Rp=None, mask=None):
        off = np.asarray(off, float)
        off = np.broadcast_to(off, (n, 3)) if off.ndim == 1 else off
        C = feet + np.einsum("nij,nj->ni", Rf, off)
        R = Rf if Rp is None else Rf @ Rp
        S = np.broadcast_to(np.asarray(S, float), (n, 3)); col = np.broadcast_to(np.asarray(col, float), (n, 3))
        if mask is not None:
            C, R, S, col = C[mask], R[mask], S[mask], col[mask]
        B.add(C, R, S, col)
    z = np.zeros(n)
    for sgn in (1, -1):
        st = 0.16 * stride * sgn
        part(np.stack([st, z + 0.10 * sgn, z + 0.30], 1), [0.12, 0.12, 0.60], skin * 0.95)          # bare legs
        part(np.stack([st + 0.04, z + 0.10 * sgn, z + 0.03], 1), [0.24, 0.11, 0.06], LEATHER)      # sandals
    part([0.0, 0.0, 0.72], [0.30, 0.46, 0.36], cloth * 0.95)                                       # kilt / skirt of tunic
    part([0.0, 0.0, 1.16], [0.24, 0.42, 0.54], cloth)                                               # tunic body
    part([0.0, 0.0, 0.90], [0.26, 0.44, 0.06], LEATHER)                                             # belt
    cloak = (ids % 4) == 0
    part([-0.15, 0.0, 1.13], [0.06, 0.50, 0.62], cloth * 0.7, mask=cloak)                           # short cloak
    arm_p = Ry(-np.radians(75) * reach)
    for sgn in (1, -1):
        part(np.stack([0.22 * reach, z + 0.27 * sgn, 1.10 + 0.12 * reach], 1), [0.10, 0.10, 0.56], skin, arm_p)
    part([0.02, 0.0, 1.56], [0.20, 0.18, 0.23], skin)                                               # head
    part([-0.02, 0.0, 1.66], [0.22, 0.20, 0.06], hair)                                              # hair
    cap = (ids % 3) == 0
    part([-0.01, 0.0, 1.70], [0.23, 0.21, 0.07], cloth * 0.6, mask=cap)                             # round cap


def instances(template, C, S, yaw, col):
    """Instance a template TriangleMesh (with normals) at centres C, scales S (n,3), yaw, colour."""
    tV = np.asarray(template.vertices); tT = np.asarray(template.triangles); tN = np.asarray(template.vertex_normals)
    C = np.atleast_2d(C); n = len(C)
    if n == 0:
        return None
    R = Rz(yaw)
    V = np.einsum("nij,nkj->nki", R, tV[None] * S[:, None, :]) + C[:, None, :]
    N = np.einsum("nij,kj->nki", R, tN)
    T = (tT[None] + (np.arange(n) * len(tV))[:, None, None]).reshape(-1, 3)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.reshape(-1, 3)), o3d.utility.Vector3iVector(T.astype(np.int32)))
    m.vertex_normals = o3d.utility.Vector3dVector(N.reshape(-1, 3))
    m.vertex_colors = o3d.utility.Vector3dVector(np.repeat(np.clip(np.broadcast_to(col, (n, 3)), 0, 1), len(tV), 0))
    return m


def _tmpl(m):
    m.compute_vertex_normals()
    return m


BLOB = _tmpl(o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=4))
CYL = _tmpl(o3d.geometry.TriangleMesh.create_cylinder(radius=0.5, height=1.0, resolution=14, split=1).translate([0, 0, 0.5]))
CONE = _tmpl(o3d.geometry.TriangleMesh.create_cone(radius=0.5, height=1.0, resolution=14))


def truncated_cone(cx, cy, z, r0, r1, h, col, seg=28):
    a = np.linspace(0, 2 * np.pi, seg + 1)[:-1]
    bot = np.stack([cx + r0 * np.cos(a), cy + r0 * np.sin(a), np.full(seg, z)], 1)
    top = np.stack([cx + r1 * np.cos(a), cy + r1 * np.sin(a), np.full(seg, z + h)], 1)
    V = np.vstack([bot, top, [[cx, cy, z + h]]])
    i = np.arange(seg); j = (i + 1) % seg
    T = np.vstack([np.stack([i, j, seg + j], 1), np.stack([i, seg + j, seg + i], 1),
                   np.stack([seg + i, seg + j, np.full(seg, 2 * seg)], 1)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T.astype(np.int32)))
    m.compute_vertex_normals(); m.paint_uniform_color(col)
    return m


# ---------------------------------------------------------------------------------------------------------
class Terrain:
    """DEM window around the site, local metres (x east, y north, z up, 0 = site platform), 1x vertical."""

    def __init__(self, X0, Y0, half=2500.0, platform_r=20.0, seed=3):
        pad = 120.0
        with rasterio.open(DEM) as r:
            win = from_bounds(X0 - half - pad, Y0 - half - pad, X0 + half + pad, Y0 + half + pad, r.transform)
            win = win.round_offsets().round_lengths()
            dem = r.read(1, window=win).astype(float)
            tr = r.window_transform(win)
        with rasterio.open(SLOPE) as r:
            slope = r.read(1, window=win).astype(float)
        dem[dem < -1000] = np.nan
        dem = np.where(np.isnan(dem), np.nanmin(dem), dem)
        slope = np.where(slope < -1000, 0, slope)
        # rectilinear grid: 2 m within 220 m of the site, 16 m outside
        inner = np.arange(-220, 220.01, 2.0)
        mid = np.arange(-900, -220, 10.0)
        outer = np.arange(-half, -900, 40.0)
        ax = np.concatenate([outer, mid, inner, -mid[::-1], -outer[::-1]])
        self.ax = ax
        XX, YY = np.meshgrid(ax, ax)
        col = (X0 + XX - tr.c) / tr.a - 0.5
        row = (Y0 + YY - tr.f) / tr.e - 0.5
        Z = map_coordinates(dem, [row, col], order=3, mode="nearest")
        S = map_coordinates(slope, [row, col], order=1, mode="nearest")
        z0 = float(map_coordinates(dem, [[(Y0 - tr.f) / tr.e - 0.5], [(X0 - tr.c) / tr.a - 0.5]], order=3)[0])
        Z -= z0
        self.z_site_m = z0
        # levelled building platform (ASSUMPTION / FOR SHOW): flat within platform_r, smooth blend over 25 m
        rr = np.hypot(XX, YY)
        w = np.clip((rr - platform_r) / 25.0, 0, 1)
        w = w * w * (3 - 2 * w)
        Z = Z * w
        self.Z, self.S, self.XX, self.YY = Z, S, XX, YY
        self.f = RegularGridInterpolator((ax, ax), Z.T, bounds_error=False, fill_value=0.0)
        self.rng = np.random.default_rng(seed)
        self.platform_r = platform_r

    def h(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        return self.f(np.stack([x.ravel(), y.ravel()], 1)).reshape(x.shape)

    def veg_field(self, x, y):
        """Smooth random field (0..1) for vegetation patches. FOR SHOW."""
        if not hasattr(self, "_vf"):
            g = gaussian_filter(self.rng.random((360, 360)), 4.0)
            g = (g - g.min()) / (g.max() - g.min())
            gx = np.linspace(-self.ax.max(), self.ax.max(), 360)
            self._vf = RegularGridInterpolator((gx, gx), g.T, bounds_error=False, fill_value=0.5)
        return self._vf(np.stack([np.ravel(x), np.ravel(y)], 1)).reshape(np.shape(x))

    def mesh(self, track_pts=None, quarry_xy=None):
        n = len(self.ax)
        V = np.stack([self.XX.ravel(), self.YY.ravel(), self.Z.ravel()], 1)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1))
        a = (j * n + i).ravel(); b = a + 1; c = a + n; d = c + 1
        T = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
        # colours: dry pasture / macchia by a smooth field, rock on steep slopes, bare earth on platform. FOR SHOW
        vf = self.veg_field(self.XX, self.YY).ravel()
        fine = gaussian_filter(self.rng.random(self.XX.shape), 1.0).ravel()
        fine = (fine - fine.mean()) / (fine.std() + 1e-9)
        grass = np.array([0.66, 0.62, 0.40]); macchia = np.array([0.34, 0.40, 0.22]); rock = np.array([0.58, 0.56, 0.52])
        earth = np.array([0.56, 0.47, 0.36])
        m = np.clip((vf - 0.35) / 0.35, 0, 1)[:, None]
        col = grass * (1 - m) + macchia * m
        s = np.clip((self.S.ravel() - 18) / 15, 0, 1)[:, None]
        col = col * (1 - s) + rock * s
        rr = np.hypot(V[:, 0], V[:, 1])
        e = np.clip(1 - (rr - self.platform_r) / 12, 0, 1)[:, None]
        col = col * (1 - e) + earth * e
        if track_pts is not None:
            P0, P1 = track_pts
            d = P1 - P0; L = np.linalg.norm(d); u = d / L
            rel = V[:, :2] - P0
            tpar = np.clip(rel @ u, 0, L)
            dist = np.linalg.norm(rel - tpar[:, None] * u[None], axis=1)
            k = np.clip(1 - (dist - 1.2) / 1.5, 0, 1)[:, None]
            col = col * (1 - k) + earth * 1.05 * k
        if quarry_xy is not None:
            dq = np.hypot(V[:, 0] - quarry_xy[0], V[:, 1] - quarry_xy[1])
            k = np.clip(1 - (dq - 14) / 8, 0, 1)[:, None]
            col = col * (1 - k) + rock * 1.08 * k
        col = np.clip(col * (1 + 0.06 * fine[:, None]), 0, 1)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T.astype(np.int32)))
        mesh.vertex_colors = o3d.utility.Vector3dVector(col)
        mesh.compute_vertex_normals()
        return mesh

    def vegetation(self, avoid):
        """Macchia shrubs and scattered trees (FOR SHOW)."""
        rng = self.rng
        n = 9000
        x = rng.uniform(-750, 750, n); y = rng.uniform(-750, 750, n)
        vf = self.veg_field(x, y)
        keep = rng.random(n) < np.clip((vf - 0.3) * 1.6, 0, 1)
        for (ax_, ay_, r_) in avoid:
            keep &= np.hypot(x - ax_, y - ay_) > r_
        x, y = x[keep], y[keep]
        z = self.h(x, y)
        sz = rng.uniform(1.2, 3.4, len(x))
        col = np.array([0.22, 0.30, 0.14])[None] * rng.uniform(0.8, 1.2, (len(x), 1))
        S = np.stack([sz * 1.3, sz * 1.1, sz * 0.8], 1)
        parts = [instances(BLOB, np.stack([x, y, z + 0.3 * sz], 1), S, rng.uniform(0, 3, len(x)), col)]
        t = rng.random(len(x)) < 0.08
        tx, ty, tz = x[t], y[t], z[t]; hgt = rng.uniform(4, 8, len(tx))
        parts.append(instances(CYL, np.stack([tx, ty, tz], 1), np.stack([np.full(len(tx), 0.4)] * 2 + [hgt * 0.55], 1),
                               np.zeros(len(tx)), np.array([0.30, 0.23, 0.16])))
        parts.append(instances(BLOB, np.stack([tx, ty, tz + hgt * 0.72], 1), np.stack([hgt * 0.85, hgt * 0.8, hgt * 0.55], 1),
                               rng.uniform(0, 3, len(tx)), np.array([0.18, 0.26, 0.12])[None] * rng.uniform(0.85, 1.15, (len(tx), 1))))
        m = parts[0]
        for p in parts[1:]:
            if p is not None:
                m += p
        return m


# ---------------------------------------------------------------------------------------------------------
def village(T, c, rng, n_huts=10):
    """A Nuragic village cluster (FOR SHOW, illustrative placement): round stone huts with conical thatch,
    an enclosure wall, hearth smoke, cereal plots, a pen with sheep and goats, cattle, a dog, people at daily tasks."""
    meshes = []
    ang = rng.uniform(0, 2 * np.pi, n_huts); rad = 6 + 16 * np.sqrt(rng.random(n_huts))
    hx, hy = c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)
    hz = T.h(hx, hy)
    r = rng.uniform(2.2, 3.4, n_huts)
    stone = np.array([0.55, 0.52, 0.47])[None] * rng.uniform(0.9, 1.1, (n_huts, 1))
    meshes.append(instances(CYL, np.c_[hx, hy, hz - 0.3], np.c_[2 * r, 2 * r, np.full(n_huts, 2.0)], np.zeros(n_huts), stone))
    meshes.append(instances(CONE, np.c_[hx, hy, hz + 1.65], np.c_[2 * r + 0.6, 2 * r + 0.6, r * 1.15], np.zeros(n_huts),
                            np.array([0.62, 0.52, 0.30])[None] * rng.uniform(0.85, 1.1, (n_huts, 1))))
    B = Batch()
    # enclosure wall: low dry-stone segments on a ring
    a = np.linspace(0, 2 * np.pi, 70)[:-1]; keep = rng.random(len(a)) > 0.12
    wx, wy = c[0] + 27 * np.cos(a[keep]), c[1] + 27 * np.sin(a[keep])
    B.add(np.c_[wx, wy, T.h(wx, wy) + 0.4], Rz(a[keep] + np.pi / 2), [2.6, 0.9, 0.9], np.array([0.52, 0.49, 0.45]))
    # pen with sheep / goats
    pc = np.array(c) + np.array([34.0, 8.0]); pa = np.linspace(0, 2 * np.pi, 24)[:-1]
    px, py = pc[0] + 7 * np.cos(pa), pc[1] + 7 * np.sin(pa)
    B.add(np.c_[px, py, T.h(px, py) + 0.35], Rz(pa + np.pi / 2), [1.9, 0.5, 0.7], np.array([0.50, 0.47, 0.43]))
    def animals(n, centre, spread, body, col, head):
        ax_ = centre[0] + rng.normal(0, spread, n); ay_ = centre[1] + rng.normal(0, spread, n)
        yaw = rng.uniform(0, 2 * np.pi, n); az = T.h(ax_, ay_)
        L, Wd, Hh = body
        B.add(np.c_[ax_, ay_, az + Hh * 0.55 + 0.05], Rz(yaw), [L, Wd, Hh * 0.6], col)
        hxy = np.c_[ax_ + 0.55 * L * np.cos(yaw), ay_ + 0.55 * L * np.sin(yaw)]
        B.add(np.c_[hxy, az + Hh * 0.85], Rz(yaw), [head, head * 0.7, head * 0.8], np.asarray(col) * 0.8)
        for dx in (-0.35, 0.35):
            for dy in (-0.3, 0.3):
                lx = ax_ + dx * L * np.cos(yaw) - dy * Wd * np.sin(yaw); ly = ay_ + dx * L * np.sin(yaw) + dy * Wd * np.cos(yaw)
                B.add(np.c_[lx, ly, az + Hh * 0.2], Rz(yaw), [0.08, 0.08, Hh * 0.45], np.asarray(col) * 0.6)
    animals(9, pc, 2.2, (0.9, 0.42, 0.75), np.array([0.86, 0.84, 0.76]), 0.28)        # sheep
    animals(5, pc, 2.2, (0.85, 0.35, 0.75), np.array([0.30, 0.24, 0.18]), 0.25)       # goats
    animals(3, np.array(c) + np.array([-40.0, 20.0]), 6, (2.0, 0.75, 1.35), np.array([0.42, 0.30, 0.20]), 0.5)   # cattle
    animals(1, np.array(c) + np.array([4.0, -8.0]), 1, (0.75, 0.25, 0.55), np.array([0.25, 0.20, 0.15]), 0.22)  # dog
    # cereal plots (draped strips)
    for k in range(2):
        fc = np.array(c) + np.array([-30.0 + 60 * k, -40.0])
        for i in range(6):
            for j in range(10):
                x0 = fc[0] + i * 4.0; y0 = fc[1] + j * 2.0
                B.add([[x0, y0, T.h(x0, y0) + 0.06]], Rz([0.0]), [3.9, 1.9, 0.12],
                      np.array([0.78, 0.68, 0.36]) if (k + i) % 3 else np.array([0.50, 0.55, 0.28]))
    # people at daily tasks: grinding at a quern (kneeling), carrying water (jar on head), at a hearth
    ppl = np.c_[hx[:3] + 3.6, hy[:3] + 0.5]
    pz = T.h(ppl[:, 0], ppl[:, 1])
    figures(B, np.c_[ppl, pz], np.array([np.pi, 0.5, 2.0]), lean=np.array([0.5, 0.0, 0.3]), reach=np.array([0.9, 0.0, 0.6]),
            cloth=np.array(CLOTH)[[1, 5, 0]], skin=np.array(SKIN)[[0, 2, 1]], ids=np.array([1, 2, 4]), kneel=np.array([1, 0, 1]))
    B.add([[ppl[0, 0] - 0.6, ppl[0, 1], pz[0] + 0.1]], Rz([0.0]), [0.7, 0.4, 0.2], np.array([0.45, 0.44, 0.42]))   # quern
    B.add([[ppl[1, 0], ppl[1, 1], pz[1] + 1.88]], Rz([0.0]), [0.26, 0.26, 0.32], np.array([0.55, 0.35, 0.22]))      # jar
    hearth = ppl[2] + np.array([-0.9, 0.0])
    B.add([[hearth[0], hearth[1], pz[2] + 0.1]], Rz([0.0]), [0.9, 0.9, 0.2], np.array([0.25, 0.22, 0.2]))
    meshes.append(B.mesh())
    # smoke from two hearths: pale puffs rising
    sm = []
    for (sx, sy, sz_) in ((hearth[0], hearth[1], pz[2]), (hx[4], hy[4], hz[4] + 4.5)):
        k = np.arange(7)
        sm.append(np.c_[sx + 0.4 * k + rng.normal(0, 0.2, 7), sy + 0.25 * k, sz_ + 1.0 + 1.3 * k])
    sm = np.vstack(sm)
    meshes.append(instances(BLOB, sm, np.repeat(np.linspace(0.8, 2.6, 7)[None], 2, 0).reshape(-1, 1) * np.ones((1, 3)),
                            np.zeros(len(sm)), np.array([0.82, 0.82, 0.80])))
    out = meshes[0]
    for m in meshes[1:]:
        if m is not None:
            out += m
    return out


def neighbours(ctx, half=2400.0):
    """Other nuraghi in the terrain window at their real positions (Nurnet's data) with MR_P10 build times."""
    h = pd.read_csv(SITES_HAUL)
    d = np.hypot(h.x - ctx["X"], h.y - ctx["Y"])
    sel = h[(d > 1) & (np.abs(h.x - ctx["X"]) < half) & (np.abs(h.y - ctx["Y"]) < half)].copy()
    sel["gid"] = sel.index
    run = os.path.join(ROOT, "runs/2026-11-13-help-started/identity/parts_off/alliance_MOST_REALISTIC_AUDITED_LIT_P10/"
                             "ab2056235a88/seed_0001.sites.csv.gz")
    s = pd.read_csv(run)[["gid", "start_day", "finish_day"]]
    sel = sel.merge(s, on="gid", how="left")
    sf = shapefile.Reader(NURNET)
    names = {r["UID"]: r["NAME"] for r in sf.iterRecords(fields=["UID", "NAME"]) if r["UID"] in set(sel.UID)}
    sel["NAME"] = sel.UID.map(names)
    sel["lx"], sel["ly"] = sel.x - ctx["X"], sel.y - ctx["Y"]
    return sel


def site_context(rp: Replay):
    """Where the scenario sits on the island, what it represents, its methods and sources."""
    h = pd.read_csv(SITES_HAUL)
    sf = shapefile.Reader(NURNET)
    fields = [f[0] for f in sf.fields[1:]]
    isl = rp.meta.get("island")
    name = rp.S["scenario"]
    if isl:
        gid = int(isl["gid"]); hrow = h.iloc[gid]
    else:
        gid = 186; hrow = h.iloc[gid]          # Nuraghe Sas Casas, Borore: stand-in for Webster's Borore case
    rec = None
    for r in sf.iterRecords(fields=["UID", "NAME", "TYPE", "COMUNE"]):
        if r["UID"] == hrow.UID:
            rec = dict(r.as_dict()); break
    stone = str(hrow.quarry_stone)
    ctx = dict(uid=hrow.UID, gid=gid, X=float(hrow.x), Y=float(hrow.y), name=rec["NAME"], type=rec["TYPE"],
               comune=rec["COMUNE"], twr_n=int(hrow.TWR_N), stone=stone, stone_src=str(hrow.Q_SRC),
               qx=float(hrow.quarry_x), qy=float(hrow.quarry_y), haul_m_table=float(hrow.haul_m))
    lever_site = rec["TYPE"] == "Nuraghe a corridoio (protonuraghe)"
    if isl:
        dry = float(hrow.haul_m) <= 1000.0
        ctx.update(
            scen_line="Scenario: MR_P10 (most realistic, 10% cohorts), seed 1 - island run MOST_REALISTIC_AUDITED_LIT_P10",
            site_line=f"Site: {rec['NAME']} ({rec['COMUNE']}), {hrow.UID}, {int(hrow.TWR_N)} tower{'s' if hrow.TWR_N > 1 else ''}, "
                      f"type '{rec['TYPE']}' (Nurnet's data)",
            reading="Reading: MOST_REALISTIC = highest-rated option at each step, with help between communities (AIDI paper, S1)",
            lift="lever" if lever_site else "stair",
            quarry_txt="Quarry: bedrock along joints, 11.1 ph/m3 (Boswinkel 2021, Table 7.2; spec A6.3)",
            haul_txt=("Haul: sledge on dry ground, mu 0.38 (Boswinkel 2021: 124; spec A6.2)" if dry else
                      "Haul: sledge on tallowed rails, mu 0.1 (Richards & Whitby 1997; spec A6.2)"),
            quarry_real=True, labour_src="Stage labour: island run MR_P10, this site's man-hours",
            stage_src="MR_P10 per-site stage man-hours",
        )
    else:
        hyp = {
            "webster": ("Reading: Webster 1991 baseline (stage labour, Table 1); work party of 50 = model base. "
                        "Not H1 household self-build (Webster 1991, 2015)"),
            "coop_h3": "Reading: H3 village and neighbours cooperating heterarchically (Araque Gonzalez 2021; "
                       "Schirru & Vanzetti 2023; Rothenberg 2024)",
            "ugas_h6": "Reading: H6 tribal-cantonal hierarchy with tribute (Ugas 2005), read as H5 "
                       "(Lo Schiavo 2009; Perra 2009)",
        }[name]
        ctx.update(
            scen_line=f"Scenario: one-nuraghe literature run '{name}', seed {rp.P['seed']} (Webster 1991 stage labour)",
            site_line=f"Placed at: {rec['NAME']} ({rec['COMUNE']}), {hrow.UID}, single tower (Nurnet's data) - "
                      f"stand-in for Webster's Borore case",
            reading=hyp, lift="lever_generic",
            quarry_txt="Quarry: Webster 1991 Table 1 (500 man-days x 5 h)",
            haul_txt="Haul: sledge, 100 kg per person, 0.6 / 1.4 m/s, 200 m (SCOPE rule 5; Webster's Borore case)",
            quarry_real=False, labour_src="Stage labour: Webster 1991, Table 1",
            stage_src="Webster 1991 Table 1",
        )
    ctx["lift_txt"] = {
        "stair": "Lift: internal stair, last 1 m of each course levered (Laner 1999; spec A6.6 'stair', non-corridor type)",
        "lever": "Lift: lever, 0.37 ph per block per course (Boswinkel 2021: 124; spec A6.6, corridor nuraghe)",
        "lever_generic": "Lift: Webster's build total, method unspecified; levers drawn (spec A6.6 per-course option)",
    }[ctx["lift"]]
    return ctx


def card_text(rp, ctx):
    S = rp.S
    if rp.meta.get("island"):
        isl = rp.meta["island"]
        sourced = [
            f"Site, tower count ({ctx['twr_n']}), type, building stone ({ctx['stone']}): Nurnet's data",
            "Terrain: Copernicus DEM GLO-30, 30 m (ESA & Airbus 2022), 1x vertical",
            f"Builders {isl['builders']}, help received, tonnes, stage man-hours: island run MR_P10 seed 1",
            "Quarrying rate: Boswinkel 2021 Table 7.2; sledge friction: Boswinkel 2021: 124",
            "Lift rule: Laner 1999 (internal stair); Boswinkel 2021: 124 (lever)",
            "Block sizes: Webster 1991 (~450 kg); haul route length: least-cost route on the DEM",
        ]
        conj = [
            "MR_P10 itself: the combination of highest-rated options (AIDI paper) - a model, not a record",
            f"Help as a constant {S['builders'] - isl['builders']} extra workers; haul trips scaled to the island's haul hours",
            "Crew rules: 2 per quarry / dressing block, setting crew = sledge crew, 1 crew per 3 m of wall",
            "Tower plan: keep + abutting lateral towers, 12 m / 14 m keep, 5 m chamber; rubble core",
            "Keep built first, then laterals; course by course; heaviest blocks lowest",
        ]
    else:
        sourced = [
            "Stage labour: Webster 1991, Table 1 (500 / 1,300 / 700 man-days)",
            "1,350 t, ~450 kg blocks: Webster 1991; density 2,386 kg/m3 (NUR 155)",
            "Haul 200 m, 100 kg per person, sledge speeds: SCOPE rule 5 (Webster's Borore case)",
            "Tower 14 m high (Webster 1991), top 6.8 m (Contu 2002)",
            f"Site location and stone ({ctx['stone']}): Nurnet's data; terrain: Copernicus DEM GLO-30 (ESA & Airbus 2022)",
        ]
        conj = [
            ctx["reading"].replace("Reading: ", "Theory reading: "),
            f"Workforce {S['builders']} (model base for one tower); households of 5",
            "Crew rules: 2 per quarry / dressing block, setting crew = sledge crew, 1 crew per 3 m of wall",
            "Base 12 m, 5 m chamber, rubble core; lift method not given by Webster (levers drawn)",
            "Site is a stand-in: the run is not this monument's own history",
        ]
    show = [
        "People: one figure per builder; clothing inspired by Nuragic bronze figurines - illustrative, not a "
        "reconstruction of builders' dress",
        "Tools: sledge, ropes, levers, stone mauls, stair steps - shapes and sizes",
        "Villages (huts, walls, fields, smoke), sheep, goats, cattle, dog, daily tasks: illustrative placement",
        "Vegetation, ground and stone tints, warm late-day light, sky; levelled platform",
        "Quarry pile and dressing-yard layout; sledge drawn on a straight line"
        + ("" if ctx["quarry_real"] else "; quarry position (distance 200 m is the model's)"),
        "Slow-motion and eye-level sequences: chosen moments of the same run",
    ]
    return sourced, conj, show


def title_card(W, H, rp, ctx):
    img = Image.new("RGB", (W, H), (28, 30, 34))
    d = ImageDraw.Draw(img)
    d.text((40, 26), rp.S["label"], fill=(240, 240, 240), font=font(26, True))
    d.text((40, 64), ctx["scen_line"], fill=(210, 210, 210), font=font(15))
    d.text((40, 86), ctx["reading"], fill=(210, 210, 210), font=font(15))
    sourced, conj, show = card_text(rp, ctx)
    y = 124
    for title, items, c in (("SOURCED (data / literature)", sourced, (140, 200, 140)),
                            ("CONJECTURE (model assumptions, scenario hypotheses)", conj, (235, 195, 110)),
                            ("FOR SHOW (visual only)", show, (150, 180, 230))):
        d.text((40, y), title, fill=c, font=font(18, True)); y += 28
        for it in items:
            d.text((58, y), "- " + it, fill=(225, 225, 225), font=font(14)); y += 21
        y += 10
    d.text((40, H - 30), "Prototype. Event-log replay of a Repast4py block-level model; Open3D render.",
           fill=(160, 160, 160), font=font(12))
    return img


# ---------------------------------------------------------------------------------------------------------
class Scene2:
    def __init__(self, d, W, H):
        self.rp = rp = Replay(d)
        self.ctx = ctx = site_context(rp)
        self.W, self.H = W, H
        ev = pd.read_csv(os.path.join(d, "events.csv"))
        cs = ev.pivot_table(index="block_id", columns="event", values="crew_size", aggfunc="first")
        idx = ev[ev.event == "placed"].set_index("block_id").sort_index().index
        g = lambda c: cs[c].reindex(idx).fillna(0).to_numpy(int) if c in cs else np.zeros(len(idx), int)
        self.n_q, self.n_h, self.n_d, self.n_b = g("quarry_start"), g("haul_start"), g("dress_start"), g("build_start")
        self.builders = int(rp.S["builders"])
        self.stone = np.array(STONE.get(ctx["stone"], (0.62, 0.58, 0.52)))
        rng = np.random.default_rng(11)
        self.bcol = np.clip(self.stone[None] * rng.uniform(0.84, 1.08, (rp.n, 1)) * rng.uniform(0.985, 1.015, (rp.n, 3)), 0, 1)
        # real quarry position (site mode) or model distance along a FOR SHOW bearing
        if ctx["quarry_real"]:
            q = np.array([ctx["qx"] - ctx["X"], ctx["qy"] - ctx["Y"]])
            if np.linalg.norm(q) < rp.site_r + 20:
                q = q / (np.linalg.norm(q) + 1e-9) * (rp.site_r + 20) if np.linalg.norm(q) > 1 else np.array([-(rp.site_r + 20), 0.0])
        else:
            b = math.radians(rp.P.get("quarry_bearing_deg", 135.0))
            q = np.array([math.cos(b), math.sin(b)]) * rp.P["haul_m"]
        self.q = q
        self.u = q / np.linalg.norm(q); self.v = np.array([-self.u[1], self.u[0]])
        self.yard = self.u * (rp.site_r + 7.0)
        self.idle_c = -self.v * (rp.site_r + 9.0) + self.u * 4
        self.T = Terrain(ctx["X"], ctx["Y"], platform_r=rp.site_r + 16)
        # pile / yard slots reuse Replay's free lists
        self.q_slot, self.y_slot = rp.q_slot, rp.y_slot
        self.towers = {t["tid"]: t for t in rp.meta["towers"]}
        self.stair_ang = {tid: (t["door_angle"] if t["door_angle"] is not None else 0.0) + 1.2 for tid, t in self.towers.items()}
        self.nb = neighbours(ctx)
        isl = rp.meta.get("island")
        self.island_start_day = None
        if isl:
            run = pd.read_csv(os.path.join(ROOT, "runs/2026-11-13-help-started/identity/parts_off/"
                                                 "alliance_MOST_REALISTIC_AUDITED_LIT_P10/ab2056235a88/seed_0001.sites.csv.gz"))
            r = run[run.gid == isl["gid"]].iloc[0]
            self.island_start_day = int(r.start_day); self.island_finish_day = int(r.finish_day)

    # ------------------------------------------------------------------------------------------------
    def pile_xy(self, centre, slot, cols, rows, sp=1.25, along=None):
        u = self.u if along is None else along
        v = np.array([-u[1], u[0]])
        per = cols * rows
        layer = slot // per; k = slot % per
        c, r = k % cols, k // cols
        xy = centre[None] + ((r - (rows - 1) / 2) * sp)[:, None] * u[None] + ((c - (cols - 1) / 2) * sp)[:, None] * v[None]
        return xy, layer

    def static(self):
        rp = self.rp
        out = []
        out.append(("terrain", self.T.mesh(track_pts=(self.q - self.u * 6, self.yard + self.u * 2), quarry_xy=self.q)))
        avoid = [(0, 0, rp.site_r + 30), (self.q[0], self.q[1], 28)]
        # keep the track and the yard clear
        for f in np.linspace(0, 1, 30):
            p = self.yard + f * (self.q - self.yard)
            avoid.append((p[0], p[1], 7))
        # villages (FOR SHOW, illustrative placement): one for the builders' own community, one by each neighbour
        rng = np.random.default_rng(21)
        self.villages = []
        cands = []
        for k in range(16):
            a = 2 * np.pi * k / 16
            p = np.array([math.cos(a), math.sin(a)]) * (rp.site_r + 150)
            if abs(np.dot(p / np.linalg.norm(p), self.u)) > 0.5:
                continue
            zz = self.T.h(p[0] + np.array([-20, 20, 0, 0]), p[1] + np.array([0, 0, -20, 20]))
            cands.append((np.ptp(zz), tuple(p)))
        cands.sort()
        self.villages.append(np.array(cands[0][1]))
        for r_ in self.nb.itertuples():
            if math.hypot(r_.lx, r_.ly) < 1500:
                self.villages.append(np.array([r_.lx, r_.ly]) + rng.uniform(-1, 1, 2) * 15 + np.array([45.0, -35.0]))
        sr = rp.site_r   # keep the eye-level walk path clear
        for f in np.linspace(0, 1, 40):
            p0 = self.u * (sr + 75) + self.v * 6; p1 = self.yard + self.u * 4.5 + self.v * 15; p2 = -self.v * (sr + 4) + self.u * 3
            p = (1 - f) ** 2 * p0 + 2 * (1 - f) * f * p1 + f * f * p2
            avoid.append((p[0], p[1], 9))
        for i, vc in enumerate(self.villages):
            out.append((f"village{i}", village(self.T, vc, rng, n_huts=12 if i == 0 else 8)))
            avoid.append((vc[0], vc[1], 70))
        for r_ in self.nb.itertuples():
            avoid.append((r_.lx, r_.ly, 25))
        out.append(("veg", self.T.vegetation(avoid)))
        # quarry outcrop: jointed bedrock blocks (FOR SHOW shapes; stone from Nurnet's data)
        B = Batch(); rng = np.random.default_rng(5)
        n = 40
        a = rng.uniform(-1, 1, n) * 9; b = rng.uniform(2, 12, n)
        xy = self.q[None] + b[:, None] * self.u[None] + a[:, None] * self.v[None]
        z = self.T.h(xy[:, 0], xy[:, 1])
        s = rng.uniform(1.2, 3.5, (n, 3)); s[:, 2] *= 0.6
        B.add(np.c_[xy, z + s[:, 2] * 0.3], Rz(rng.uniform(0, 3, n)), s, self.stone[None] * rng.uniform(0.8, 1.0, (n, 1)))
        out.append(("outcrop", B.mesh()))
        return out

    def path_point(self, f, lane):
        p0 = self.q - self.u * 4.0; p1 = self.yard + self.u * 1.5
        xy = p0[None] + f[:, None] * (p1 - p0)[None] + lane[:, None] * self.v[None]
        return xy

    # ------------------------------------------------------------------------------------------------
    def frame(self, t, anim):
        """All dynamic geometry at time t (working hours). anim: seconds for walking cycles."""
        rp, T = self.rp, self.T
        B = Batch()
        labels = []
        rng = np.random.default_rng(int(t * 60) % 100000)
        ua = math.atan2(self.u[1], self.u[0])
        # ---- placed blocks
        m = rp.t_p <= t
        if m.any():
            B.add(np.c_[rp.px[m], rp.py[m], rp.pz[m]], Rz(rp.pang[m]),
                  np.c_[rp.pl_L[m] * 0.95, rp.pl_D[m] * 0.95, rp.pl_H[m] * 0.97], self.bcol[m])
        # rubble core of completed courses (as flat boxes ring-segments would be heavy; use the Replay meshes)
        # ---- quarry: blocks being cut or waiting; quarry crews with levers
        m = (rp.t_qs <= t) & (rp.t_hs > t)
        idx = np.where(m)[0]
        if len(idx):
            xy, layer = self.pile_xy(self.q + self.u * 1.0, self.q_slot[idx], cols=12, rows=5)
            z = T.h(xy[:, 0], xy[:, 1]) + layer * 0.7 + rp.bH[idx] / 2
            cut = rp.t_q[idx] > t
            B.add(np.c_[xy, z], Rz(np.full(len(idx), ua)), np.c_[rp.bL[idx], rp.bD[idx], rp.bH[idx]],
                  self.bcol[idx] * np.where(cut, 0.85, 0.95)[:, None])
            ci = idx[cut]
            if len(ci):
                cxy = xy[cut]; cz = T.h(cxy[:, 0], cxy[:, 1])
                for k in range(2):
                    side = 1 if k == 0 else -1
                    fxy = cxy - self.v[None] * 1.0 * side - self.u[None] * 0.6
                    yaw = np.arctan2(cxy[:, 1] - fxy[:, 1], cxy[:, 0] - fxy[:, 0])
                    figures(B, np.c_[fxy, T.h(fxy[:, 0], fxy[:, 1])], yaw, lean=np.full(len(ci), 0.35),
                            reach=np.full(len(ci), 0.8), cloth=np.array(CLOTH)[ci % 7], skin=np.array(SKIN)[ci % 4])
                    hand = np.c_[fxy + 0.45 * np.c_[np.cos(yaw), np.sin(yaw)], T.h(fxy[:, 0], fxy[:, 1]) + 1.05]
                    tip = np.c_[cxy + 0.3 * self.v[None] * side, cz + 0.05]
                    B.seg(hand, tip, 0.06, WOOD)                              # lever / crowbar (FOR SHOW)
                labels.append(("quarry crews: bedrock split along joints, levers" if self.ctx["quarry_real"] else
                               "quarry crews (Webster 1991 quarrying)", np.r_[self.q + self.u * 2, T.h(*self.q) + 4]))
        # ---- haul: loaded leg (sledge + block + crew in front), return leg (empty sledge)
        busy_h = (rp.t_hs <= t) & (rp.t_arr > t)
        for loaded in (True, False):
            if loaded:
                m = (rp.t_hs <= t) & (rp.t_yard > t)
                fr = np.clip((t - rp.t_hs) / np.maximum(rp.t_yard - rp.t_hs, 1e-6), 0, 1)
            else:
                m = (rp.t_yard <= t) & (rp.t_arr > t)
                fr = 1 - np.clip((t - rp.t_yard) / np.maximum(rp.t_arr - rp.t_yard, 1e-6), 0, 1)
            idx = np.where(m)[0]
            if not len(idx):
                continue
            lane = ((idx % 3) - 1) * 2.6 + (0 if loaded else 1.3)
            sxy = self.path_point(fr[idx], lane)
            sz = T.h(sxy[:, 0], sxy[:, 1])
            fwd = self.u if loaded else -self.u              # direction of travel
            yawf = math.atan2(fwd[1], fwd[0])
            Ls = rp.bL[idx] + 0.7
            # sledge: two runners + deck (FOR SHOW shapes; the method is from the spec)
            for sgn in (1, -1):
                rxy = sxy + self.v[None] * 0.42 * sgn
                B.add(np.c_[rxy, sz + 0.09], Rz(np.full(len(idx), yawf)), np.c_[Ls + 0.3, np.full(len(idx), 0.12), np.full(len(idx), 0.18)], WOOD)
            B.add(np.c_[sxy, sz + 0.22], Rz(np.full(len(idx), yawf)), np.c_[Ls, np.full(len(idx), 1.05), np.full(len(idx), 0.08)], np.array(WOOD) * 1.15)
            if loaded:
                B.add(np.c_[sxy, sz + 0.26 + rp.bH[idx] / 2], Rz(np.full(len(idx), yawf)),
                      np.c_[rp.bL[idx], rp.bD[idx], rp.bH[idx]], self.bcol[idx] * 0.9)
            # crew: rows of two ahead of the sledge on the rope
            for j, bi in enumerate(idx):
                n = int(self.n_h[bi]); rows = math.ceil(n / 2)
                k = np.arange(n)
                dist = Ls[j] / 2 + 1.6 + (k // 2) * 0.95
                side = np.where(k % 2 == 0, 0.45, -0.45)
                fxy = sxy[j][None] + dist[:, None] * fwd[None] + side[:, None] * self.v[None]
                fz = T.h(fxy[:, 0], fxy[:, 1])
                ph = anim * 2.2 + k * 0.9
                figures(B, np.c_[fxy, fz], np.full(n, yawf), lean=np.full(n, 0.30 if loaded else 0.05),
                        stride=np.sin(ph), reach=np.full(n, 0.45 if loaded else 0.0),
                        cloth=np.array(CLOTH)[(bi + k) % 7], skin=np.array(SKIN)[(bi + k) % 4])
                front = sxy[j] + fwd * (Ls[j] / 2)
                last = sxy[j] + fwd * dist[-1]
                for sgn in (1, -1):
                    B.seg(np.r_[front + self.v * 0.2 * sgn, sz[j] + 0.35][None],
                          np.r_[last + self.v * 0.32 * sgn, fz[-1] + 1.0][None], 0.035, ROPE)
            if loaded:
                p = sxy[0]
                labels.append(("sledge crews: 1 person per 100 kg" if not self.ctx["quarry_real"] else
                               "sledge crews on dry ground (mu 0.38)", np.r_[p, T.h(*p) + 3.5]))
        # ---- yard: arrived, being dressed, dressed (stone mauls)
        m = (rp.t_yard <= t) & (rp.t_bs > t)
        idx = np.where(m)[0]
        if len(idx):
            xy, layer = self.pile_xy(self.yard + self.u * 4.5, self.y_slot[idx], cols=14, rows=6, sp=1.5)
            z = T.h(xy[:, 0], xy[:, 1]) + layer * 0.7 + rp.bH[idx] / 2
            dressed = rp.t_d[idx] <= t
            B.add(np.c_[xy, z], Rz(np.full(len(idx), ua)), np.c_[rp.bL[idx], rp.bD[idx], rp.bH[idx]],
                  self.bcol[idx] * np.where(dressed, 1.04, 0.9)[:, None])
            dm = (rp.t_ds[idx] <= t) & (rp.t_d[idx] > t)
            di = idx[dm]
            if len(di):
                dxy = xy[dm]
                for k in range(2):
                    side = 1 if k == 0 else -1
                    fxy = dxy + self.v[None] * 0.75 * side
                    yaw = np.arctan2(dxy[:, 1] - fxy[:, 1], dxy[:, 0] - fxy[:, 0])
                    fz = T.h(fxy[:, 0], fxy[:, 1])
                    figures(B, np.c_[fxy, fz], yaw, lean=np.full(len(di), 0.3), reach=np.full(len(di), 0.7),
                            cloth=np.array(CLOTH)[(di + k) % 7], skin=np.array(SKIN)[(di + k + 1) % 4])
                    swing = 0.25 * np.sin(anim * 9 + di * 1.3 + k)
                    hx = fxy + 0.5 * np.c_[np.cos(yaw), np.sin(yaw)]
                    hz = fz + 1.0 + swing
                    B.add(np.c_[hx, hz], Rz(yaw), [0.16, 0.13, 0.13], np.array([0.45, 0.44, 0.42]))   # stone maul
                    B.seg(np.c_[hx, hz], np.c_[fxy + 0.25 * np.c_[np.cos(yaw), np.sin(yaw)], fz + 1.05], 0.04, WOOD)
                p = self.yard + self.u * 4.5
                labels.append(("dressing yard: stone mauls", np.r_[p, T.h(*p) + 3.0]))
        # ---- setting: block brought up (stair / lever), crew on the wall
        m = (rp.t_bs <= t) & (rp.t_p > t)
        idx = np.where(m)[0]
        lift = self.ctx["lift"]
        for bi in idx:
            tw = self.towers[int(rp.tower[bi])]
            f = (t - rp.t_bs[bi]) / max(rp.t_p[bi] - rp.t_bs[bi], 1e-6)
            th_slot = rp.pang[bi] - np.pi / 2
            rc = math.hypot(rp.px[bi] - tw["cx"], rp.py[bi] - tw["cy"])
            z_slot = rp.pz[bi]
            z_floor = z_slot - rp.pl_H[bi] / 2
            if lift == "stair":
                ths = self.stair_ang[tw["tid"]]
                # along the wall from the stair head to the slot (first 70%), then levered into place
                g = min(1.0, f / 0.7)
                dth = (th_slot - ths + np.pi) % (2 * np.pi) - np.pi
                th = ths + g * dth
                lift_z = 0.25 if f < 0.7 else 0.25 * (1 - (f - 0.7) / 0.3)
                bx, by, bz = tw["cx"] + rc * math.cos(th), tw["cy"] + rc * math.sin(th), z_slot + lift_z
            else:
                # levered up the outer face course by course, then moved in
                ro = tw["R0"] + (tw["R1"] - tw["R0"]) * z_floor / tw["H"]
                if f < 0.8:
                    steps = max(1, round(z_floor / 0.5))
                    zz = math.floor(f / 0.8 * steps) / steps * z_floor
                    r_ = ro + 0.6
                else:
                    zz = z_floor; r_ = ro + 0.6 + (rc - ro - 0.6) * (f - 0.8) / 0.2
                th = th_slot
                bx, by, bz = tw["cx"] + r_ * math.cos(th), tw["cy"] + r_ * math.sin(th), zz + rp.pl_H[bi] / 2
            B.add([[bx, by, bz]], Rz([th + np.pi / 2]), [[rp.pl_L[bi], rp.pl_D[bi], rp.pl_H[bi]]], self.bcol[bi] * 1.03)
            n = int(self.n_b[bi]); k = np.arange(n)
            # crew stands on the course below, along the ring on both sides of the block
            off = (k // 2 + 1) * 0.75 * np.where(k % 2 == 0, 1, -1)
            r_c = np.clip(rc + ((k % 3) - 1) * 0.5, 0.6, None)
            thc = th + off / max(rc, 1.0)
            fx, fy = tw["cx"] + r_c * np.cos(thc), tw["cy"] + r_c * np.sin(thc)
            yaw = np.arctan2(by - fy, bx - fx)
            figures(B, np.c_[fx, fy, np.full(n, z_floor)], yaw, lean=np.full(n, 0.25), reach=np.full(n, 0.7),
                    cloth=np.array(CLOTH)[(bi + k) % 7], skin=np.array(SKIN)[(bi + k) % 4])
            if lift != "stair" or f >= 0.7:
                for j in range(min(2, n)):   # levers (FOR SHOW shapes)
                    hand = np.array([fx[j] + 0.45 * math.cos(yaw[j]), fy[j] + 0.45 * math.sin(yaw[j]), z_floor + 1.1])
                    tip = np.array([bx, by, bz - rp.pl_H[bi] / 2])
                    B.seg(hand[None], tip[None], 0.06, WOOD)
            if bi == idx[0]:
                labels.append(({"stair": "setting crew: block up the internal stair, last metre levered",
                                "lever": "setting crew: block levered up course by course",
                                "lever_generic": "setting crew with levers"}[lift],
                               np.array([bx, by, bz + 3.0])))
        # stair heads (a few steps descending into the wall at the open course) - FOR SHOW shapes
        if lift == "stair":
            for tid, ts in self.towers.items():
                mt = (rp.tower == tid) & (rp.t_p <= t)
                if not mt.any() or (rp.t_p[rp.tower == tid] <= t).all():
                    continue
                ztop = float((rp.pz[mt] + rp.pl_H[mt] / 2).max())
                ths = self.stair_ang[tid]
                ro = ts["R0"] + (ts["R1"] - ts["R0"]) * ztop / ts["H"]
                r_st = ro - 1.2
                for s in range(4):
                    a_ = ths - s * 0.9 / max(r_st, 1)
                    B.add([[ts["cx"] + r_st * math.cos(a_), ts["cy"] + r_st * math.sin(a_), ztop - 0.12 - s * 0.25]],
                          Rz([a_ + np.pi / 2]), [[0.85, 0.9, 0.22]], self.stone * 0.8)
        # ---- idle builders, standing aside
        busy = (self.n_q * ((rp.t_qs <= t) & (rp.t_q > t))).sum() + (self.n_h * busy_h).sum() \
            + (self.n_d * ((rp.t_ds <= t) & (rp.t_d > t))).sum() + (self.n_b * ((rp.t_bs <= t) & (rp.t_p > t))).sum()
        idle = int(max(0, self.builders - busy)) if t < rp.T_end else self.builders
        n_show = min(idle, 80)
        if n_show:
            k = np.arange(n_show)
            r = 1.1 * np.sqrt(k + 1); a = k * 2.4
            fxy = self.idle_c[None] + np.c_[r * np.cos(a), r * np.sin(a)]
            yaw = np.full(n_show, math.atan2(-self.idle_c[1], -self.idle_c[0])) + np.sin(k) * 0.6
            figures(B, np.c_[fxy, T.h(fxy[:, 0], fxy[:, 1])], yaw, cloth=np.array(CLOTH)[k % 7], skin=np.array(SKIN)[k % 4])
            labels.append((f"idle builders ({idle})", np.r_[self.idle_c, 3.2]))
        # ---- rubble core (reuse Replay ring meshes)
        core = None
        parts = [(V, Tt) for (td, V, Tt) in rp.core_meshes if td <= t]
        if parts:
            Vs, Ts, base = [], [], 0
            for V, Tt in parts:
                Vs.append(V); Ts.append(Tt + base); base += len(V)
            core = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack(Vs)),
                                             o3d.utility.Vector3iVector(np.vstack(Ts).astype(np.int32)))
            core.compute_vertex_normals(); core.paint_uniform_color(self.stone * 0.55)
        # ---- neighbouring nuraghi at real positions (Nurnet's data); height by MR_P10 build progress
        nmeshes = []
        iday = None if self.island_start_day is None else self.island_start_day + t / rp.P["hours_per_day"]
        for r_ in self.nb.itertuples():
            if iday is None:
                frac = 1.0
            elif pd.isna(r_.start_day) or iday < r_.start_day:
                continue
            else:
                frac = float(np.clip((iday - r_.start_day) / max(r_.finish_day - r_.start_day, 1), 0, 1))
            col = np.array(STONE.get(str(r_.quarry_stone), (0.6, 0.57, 0.52)))
            z = float(self.T.h(r_.lx, r_.ly))
            hh = 14.0 * max(frac, 0.08)
            nmeshes.append(truncated_cone(r_.lx, r_.ly, z - 0.5, 6.0, 6.0 - 2.6 * hh / 14.0, hh + 0.5, col))
            for k in range(int(r_.TWR_N) - 1):
                a = -0.8 + 2 * np.pi * k / max(int(r_.TWR_N) - 1, 1)
                nmeshes.append(truncated_cone(r_.lx + 9.7 * math.cos(a), r_.ly + 9.7 * math.sin(a), z - 0.5, 4.0,
                                              4.0 - 1.2 * min(hh, 9) / 9, min(hh, 9) + 0.5, col * 0.97))
            if frac < 1:
                labels.append((f"{r_.NAME}: under construction in MR_P10", np.array([r_.lx, r_.ly, z + hh + 4])))
            else:
                labels.append((f"{r_.NAME} (Nurnet's data)", np.array([r_.lx, r_.ly, z + hh + 4])))
        nmesh = None
        for m_ in nmeshes:
            nmesh = m_ if nmesh is None else nmesh + m_
        self._nmesh = nmesh
        stats = dict(busy=int(busy), idle=idle, placed=int((rp.t_p <= t).sum()),
                     iday=iday)
        return B.mesh(), core, labels, stats

    def active(self, t, kind):
        rp = self.rp
        if kind == "haul":
            return ((rp.t_hs <= t) & (rp.t_yard > t)).sum()
        if kind == "quarry":
            return ((rp.t_qs <= t) & (rp.t_q > t)).sum()
        if kind in ("wall", "walk"):
            return ((rp.t_bs <= t) & (rp.t_p > t)).sum()
        return 1

    def next_active(self, t, kind):
        """First time >= t when `kind` work is going on (for slow-motion phases)."""
        rp = self.rp
        st = {"haul": rp.t_hs, "quarry": rp.t_qs, "wall": rp.t_bs, "walk": rp.t_bs}.get(kind)
        if st is None:
            return t
        cand = np.sort(st[st >= t])
        for c in cand[:400]:
            if self.active(c + 0.05, kind) >= (3 if kind == "haul" else 1):
                return c + 0.05
        return float(cand[0]) + 0.05 if len(cand) else t


# ---------------------------------------------------------------------------------------------------------
class R2:
    def __init__(self, W, H):
        self.r = rendering.OffscreenRenderer(W, H)
        self.W, self.H = W, H
        sc = self.r.scene
        sky = np.zeros((H, W, 3), np.uint8)
        g = np.linspace(0, 1, H)[:, None]
        top, hor = np.array([88, 128, 182]), np.array([238, 214, 186])
        sky[:] = (top * (1 - g) + hor * g).astype(np.uint8)[:, None, :].repeat(W, 1).reshape(H, W, 3) if False else \
            (top[None, None, :] * (1 - g[:, :, None]) + hor[None, None, :] * g[:, :, None]).repeat(W, 1).astype(np.uint8)
        sc.set_background([0.75, 0.83, 0.92, 1.0], o3d.geometry.Image(sky))
        sc.scene.set_sun_light([-0.62, 0.52, -0.42], [1.0, 0.86, 0.68], 88000)   # warm, low late-day sun
        sc.scene.enable_sun_light(True)
        sc.scene.set_indirect_light_intensity(26000)
        sc.view.set_post_processing(False)
        try:
            sc.view.set_shadowing(True, rendering.View.ShadowType.VSM)
        except Exception:
            pass
        self.mat = rendering.MaterialRecord(); self.mat.shader = "defaultLit"; self.mat.base_roughness = 0.95
        self.dyn = []

    def add_static(self, n, g):
        if g is not None:
            self.r.scene.add_geometry(n, g, self.mat)

    def set_dynamic(self, geoms):
        for n in self.dyn:
            self.r.scene.remove_geometry(n)
        self.dyn = []
        for i, g in enumerate(geoms):
            if g is not None:
                n = f"d{i}"; self.r.scene.add_geometry(n, g, self.mat); self.dyn.append(n)

    def render(self, centre, eye, fov=40.0, near=None, far=None):
        self.r.setup_camera(fov, centre, eye, [0, 0, 1])
        dist = float(np.linalg.norm(np.asarray(eye) - np.asarray(centre)))
        near = near if near is not None else 0.25
        far = far if far is not None else max(9000.0, dist * 8)
        self.r.scene.camera.set_projection(fov, self.W / self.H, near, far, rendering.Camera.FovType.Vertical)
        img = np.asarray(self.r.render_to_image())
        cam = self.r.scene.camera
        self.PV = np.asarray(cam.get_projection_matrix()) @ np.asarray(cam.get_view_matrix())
        return img

    def project(self, p, W=None, H=None):
        W = W or self.W; H = H or self.H
        c = self.PV @ np.r_[p, 1.0]
        if c[3] <= 0:
            return None
        n = c[:3] / c[3]
        if abs(n[0]) > 1 or abs(n[1]) > 1:
            return None
        return (n[0] + 1) / 2 * W, (1 - n[1]) / 2 * H


# ---------------------------------------------------------------------------------------------------------
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


PHASES = [("establish", 5, False), ("site", 8, False), ("haul", 5, True), ("quarry", 3, True), ("site2", 4, False),
          ("walk", 12, True), ("wall", 5, True), ("site3", 8, False), ("hold", 3, None)]
SLOW_DT = 0.5 / 60.0      # hours of work per frame in slow motion (30 s per frame)


def frame_plan(S, fps, phases=PHASES, t0=0.0):
    """List of (phase, f, t, slow). Normal phases share the remaining build time; slow phases jump forward to a
    moment when that kind of work is going on, then run at 30 s of work per frame."""
    T_end = S.rp.T_end
    n_norm_left = sum(int(s_ * fps) for _, s_, sl in phases if sl is False)
    out, t = [], t0
    for name, secs, slow in phases:
        n = int(secs * fps)
        if slow is True:
            t = min(S.next_active(t, name), T_end)
        for i in range(n):
            out.append((name, i / max(n - 1, 1), t, bool(slow)))
            if slow is True:
                t = min(T_end, t + SLOW_DT)
            elif slow is False:
                t = min(T_end, t + (T_end - t) / max(n_norm_left, 1))
                n_norm_left -= 1
        if slow is None:
            t = T_end
    return out


def camera(S, name, f, t, ctx_state):
    rp = S.rp
    H = max(tw["H"] for tw in rp.meta["towers"])
    site_c = np.array([0.0, 0.0, H * 0.45])
    sr = rp.site_r
    q3 = np.r_[S.q, S.T.h(*S.q)]
    side = np.r_[-S.v * 1.0, 0]
    if name == "establish":
        mid = np.r_[S.q * 0.45, 0.0]
        far = mid + np.r_[(-S.v * 0.9 - S.u * 0.6) * (np.linalg.norm(S.q) + 900), 650]
        near = site_c + np.r_[(-S.v * 0.75 - S.u * 0.65) * (sr * 3.4 + 30), sr * 1.6 + 18]
        e = ease(f)
        return mid * (1 - e) + site_c * e, far * (1 - e) + near * e
    if name.startswith("site") or name == "hold":
        a0 = math.atan2(-S.v[1], -S.v[0]) - 0.6
        a = a0 + {"site": 0.0, "site2": 0.9, "site3": 1.5, "hold": 2.3}[name] + 0.7 * f
        d = sr * 3.0 + 30 + (30 * f if name == "hold" else 0)
        return site_c, site_c + np.array([d * math.cos(a), d * math.sin(a), d * 0.40])
    if name == "haul":
        # follow one loaded sledge; keep the eye above the terrain
        bi = ctx_state.get("haul_bi")
        if bi is None or not (rp.t_hs[bi] <= t < rp.t_yard[bi]):
            act = np.where((rp.t_hs <= t) & (rp.t_yard > t))[0]
            if len(act):
                prev = ctx_state.get("haul_p")
                fr_a = np.clip((t - rp.t_hs[act]) / np.maximum(rp.t_yard[act] - rp.t_hs[act], 1e-6), 0, 1)
                pts = S.path_point(fr_a, ((act % 3) - 1) * 2.6)
                bi = int(act[np.argmin(np.linalg.norm(pts - prev, axis=1))] if prev is not None else act[np.argmin(fr_a)])
                ctx_state["haul_bi"] = bi
        if bi is not None:
            fr = np.clip((t - rp.t_hs[bi]) / max(rp.t_yard[bi] - rp.t_hs[bi], 1e-6), 0, 1)
            lane = ((bi % 3) - 1) * 2.6
            p2 = S.path_point(np.array([fr]), np.array([lane]))[0]
        else:
            p2 = S.q * 0.5
        ctx_state["haul_p"] = p2
        c = np.r_[p2, float(S.T.h(*p2)) + 1.0]
        exy = p2 + (-S.v) * 11 - S.u * 7
        ez = max(float(S.T.h(*exy)) + 4.5, c[2] + 4.0)
        return c, np.r_[exy, ez]
    if name == "quarry":
        exy = S.q - S.v * 18 - S.u * 14
        return q3 + np.r_[S.u * 3, 1.0], np.r_[exy, max(float(S.T.h(*exy)), q3[2]) + 9]
    if name == "walk":
        # eye height (1.6 m) walk from the haul line, past the dressing yard, to the foot of the wall
        p0 = S.u * (sr + 75) + S.v * 6
        p1 = S.yard + S.u * 4.5 + S.v * 15
        p2 = -S.v * (sr + 4) + S.u * 3
        e = ease(f)
        p = (1 - e) ** 2 * p0 + 2 * (1 - e) * e * p1 + e * e * p2
        z = float(S.T.h(*p)) + 1.6
        look = np.array([0.0, 0.0, 5.0]) * min(1, f * 2) + np.r_[S.yard, 1.0] * (1 - min(1, f * 2))
        return look, np.array([p[0], p[1], z])
    if name == "wall":
        if "wall_tid" not in ctx_state:
            act = np.where((rp.t_bs <= t) & (rp.t_p > t))[0]
            ctx_state["wall_tid"] = int(rp.tower[act[0]]) if len(act) else 0
        tw = rp.meta["towers"][ctx_state["wall_tid"]]
        m = (rp.t_p <= t) & (rp.tower == tw["tid"])
        z = float(rp.pz[m].max()) if m.any() else 1.0
        a = math.atan2(tw["cy"], tw["cx"]) if (tw["cx"] or tw["cy"]) else math.atan2(-S.v[1], -S.v[0])
        a += 0.5 * f
        c = np.array([tw["cx"], tw["cy"], z])
        d = tw["R0"] * 1.8 + 9
        return c, c + np.array([d * math.cos(a), d * math.sin(a), 6.5])
    raise ValueError(name)


def overlay(img, S, R, name, t, slow, labels, stats, inset):
    rp, ctx = S.rp, S.ctx
    W, H = img.size
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, W, 104], fill=(250, 248, 242, 205))
    d.text((14, 6), ctx["scen_line"], fill=(20, 20, 20), font=font(15, True))
    d.text((14, 26), ctx["site_line"], fill=(30, 30, 30), font=font(13))
    d.text((14, 44), ctx["reading"], fill=(30, 30, 30), font=font(13))
    d.text((14, 62), f"{ctx['quarry_txt']}  |  {ctx['haul_txt']}", fill=(45, 45, 45), font=font(11))
    d.text((14, 77), f"{ctx['lift_txt']}  |  model methods only (alternatives: see methods video)", fill=(45, 45, 45), font=font(11))
    day = int(min(t, rp.T_end) // rp.P["hours_per_day"]) + 1
    season = (day - 1) // rp.P["season_days"] + 1
    hh = t % rp.P["hours_per_day"]
    yr = "" if stats.get("iday") is None else f"Island year {int(stats['iday'] // 90) + 1} of MR_P10  |  "
    clock = yr + f"Site working day {day} (season {season}), hour {hh:4.1f}   placed {stats['placed']}/{rp.n}   " \
            f"working {stats['busy']}, idle {stats['idle']} of {S.builders}"
    if t >= rp.T_end:
        clock = f"Finished: working day {rp.S['working_days']} ({rp.S['seasons']} seasons of 90 days)   " \
                f"{rp.n} blocks, {rp.S['tonnes']:,.0f} t"
    d.rectangle([0, H - 34, W, H], fill=(250, 248, 242, 205))
    d.text((14, H - 27), clock, fill=(15, 15, 15), font=font(16, True))
    if slow:
        msg = "eye level (1.6 m), slow motion: 30 s of work per frame" if name == "walk" else "slow motion: 30 s of work per frame"
        tw_ = d.textlength(msg, font=font(14, True))
        d.rectangle([W - tw_ - 24, H - 62, W, H - 36], fill=(250, 248, 242, 205))
        d.text((W - tw_ - 14, H - 58), msg, fill=(150, 30, 20), font=font(14, True))
    # source captions
    caps = ["Sources", "Site, towers, stone: Nurnet's data", "Terrain: Copernicus DEM GLO-30 (ESA 2022), 1x",
            ctx["labour_src"], "Haul: sledge rates per spec (SCOPE 5 / A6.2)",
            {"stair": "Lift: internal stair (spec A6.6; Laner 1999)", "lever": "Lift: lever (spec A6.6)",
             "lever_generic": "Lift: unspecified (Webster); levers drawn"}[ctx["lift"]],
            ("Scenario: MR_P10 seed 1 (AIDI paper)" if ctx["quarry_real"] else "Scenario: SCOPE_v0 + S1 hypotheses"),
            "Neighbouring nuraghi: Nurnet's data; build dates MR_P10" if S.island_start_day else
            "Neighbouring nuraghi: Nurnet's data (dates not modelled)",
            "People, clothing, tools, plants, villages, animals: illustrative"]
    y0 = H - 34 - 16 * len(caps) - 10
    d.rectangle([0, y0, 330, H - 34], fill=(250, 248, 242, 185))
    for i, c in enumerate(caps):
        d.text((8, y0 + 5 + 16 * i), c, fill=(20, 20, 20), font=font(11, i == 0))
    # in-scene labels
    if name not in ("establish", "walk"):
        for txt, p in labels:
            xy = R.project(p)
            if xy is None:
                continue
            x, y = xy
            if y < 110 or y > H - 40:
                continue
            tw_ = d.textlength(txt, font=font(12))
            d.rectangle([x - 3, y - 2, x + tw_ + 3, y + 15], fill=(255, 255, 255, 170))
            d.text((x, y), txt, fill=(20, 20, 20), font=font(12))
    if inset is not None:
        iw, ih = inset.size
        img.paste(inset, (W - iw - 10, 112))
        d.rectangle([W - iw - 10, 112, W - 10, 112 + ih], outline=(40, 40, 40))


def inset_image(S, R, W, H):
    rp = S.rp
    q3 = np.r_[S.q, S.T.h(*S.q)]
    mid = np.r_[S.q * 0.5, 0.0]
    far = mid + np.r_[(-S.v * 0.8 - S.u * 0.5) * (np.linalg.norm(S.q) + 220), 260]
    big = R.render(mid, far, fov=45.0)
    im2 = Image.fromarray(big)
    d2 = ImageDraw.Draw(im2)
    for txt, p in (("site", np.array([0, 0, 18.0])), ("quarry", q3 + np.array([0, 0, 8.0]))):
        xy = R.project(p)
        if xy:
            d2.rectangle([xy[0] - 5, xy[1] - 5, xy[0] + 5, xy[1] + 5], fill=(200, 30, 20))
            d2.text((xy[0] + 10, xy[1] - 16), txt, fill=(255, 255, 255), font=font(32, True), stroke_width=3, stroke_fill=(0, 0, 0))
    d2.text((16, H - 52), f"overview: haul {rp.P['haul_m']:.0f} m"
            + (" (least-cost route length; line drawn straight)" if S.ctx["quarry_real"] else " (model distance)"),
            fill=(255, 255, 255), font=font(26, True), stroke_width=3, stroke_fill=(0, 0, 0))
    return im2.resize((W // 4, H // 4))


class Player:
    """Renders frames of one site scene (used by the v2 video and by the island zoom)."""

    def __init__(self, S, R, fps):
        self.S, self.R, self.fps = S, R, fps
        self.prev = None; self.blend = None; self.last_phase = None; self.inset = None; self.state = {}
        self.k = 0

    def render_frame(self, ph, f, t, slow, extra_dyn=(), show_inset=True, cam=None):
        S, R, fps = self.S, self.R, self.fps
        if ph != self.last_phase:
            self.state = {}
        mesh, core, labels, stats = S.frame(t, anim=self.k / fps)
        R.set_dynamic([mesh, core, S._nmesh, *extra_dyn])
        c, e = cam if cam is not None else camera(S, ph, f, t, self.state)
        c, e = np.asarray(c, float), np.asarray(e, float)
        if ph != self.last_phase:
            self.blend = ((c, e) if self.prev is None else self.prev, self.k)
            # cut (no blend) into and out of the eye-level walk and from the establishing shot
            if ph == "walk" or self.last_phase == "walk" or self.prev is None:
                self.blend = ((c, e), self.k)
        (pc, pe), k0 = self.blend
        b = ease((self.k - k0) / (fps * 1.2))
        c2, e2 = pc * (1 - b) + c * b, pe * (1 - b) + e * b
        self.prev = (c2, e2); self.last_phase = ph
        fov = 55.0 if ph == "walk" else 40.0
        if show_inset and ph not in ("establish", "walk") and (self.inset is None or self.k % 3 == 0):
            self.inset = inset_image(S, R, R.W, R.H)
        img = R.render(c2, e2, fov=fov)
        pil = Image.fromarray(img)
        overlay(pil, S, R, ph, t, slow, labels, stats,
                self.inset if (show_inset and ph not in ("establish", "walk")) else None)
        self.k += 1
        return pil


def ffmpeg_pipe(path, W, H, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def setup_scene(d, W, H):
    S = Scene2(d, W, H)
    R = R2(W, H)
    for n, g in S.static():
        R.add_static(n, g)
    return S, R


def render(d, W, H, fps, out_dir):
    t_start = time.time()
    S, R = setup_scene(d, W, H)
    rp = S.rp
    frames = frame_plan(S, fps)
    name = rp.S["scenario"]
    mp4 = os.path.join(out_dir, f"{name}_v2.mp4")
    proc = ffmpeg_pipe(mp4, W, H, fps)
    card = title_card(W, H, rp, S.ctx)
    card.save(os.path.join(out_dir, f"{name}_v2_card.png"))
    for _ in range(int(8 * fps)):
        proc.stdin.write(card.tobytes())
    P = Player(S, R, fps)
    want = {"establish": 0.95, "site": 0.6, "haul": 0.5, "quarry": 0.5, "walk": 0.35, "wall": 0.5, "site3": 0.5, "hold": 0.9}
    walk_stills = {0.15: "walk_a", 0.6: "walk_b", 0.95: "walk_c"}
    stills = set()
    for (ph, f, t, slow) in frames:
        pil = P.render_frame(ph, f, t, slow)
        proc.stdin.write(pil.tobytes())
        if ph in want and ph not in stills and f >= want[ph]:
            stills.add(ph); pil.save(os.path.join(out_dir, f"{name}_v2_{ph}.png"))
        if ph == "walk":
            for fw, nm in walk_stills.items():
                if nm not in stills and f >= fw:
                    stills.add(nm); pil.save(os.path.join(out_dir, f"{name}_v2_{nm}.png"))
    proc.stdin.close(); proc.wait()
    return mp4, len(frames) + int(8 * fps), time.time() - t_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(HERE, "videos"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mp4, n, dt = render(a.dir, a.w, a.h, a.fps, a.out)
    print(json.dumps(dict(video=mp4, frames=n, wall_s=round(dt, 1))))


if __name__ == "__main__":
    main()
