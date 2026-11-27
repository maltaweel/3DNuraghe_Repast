"""Geometry of a nuraghe for the block-level prototype.

Tower = truncated cone with a corbelled (tholos) chamber, built in horizontal courses of dressed blocks.
Each course is laid as concentric rings: outer face first, then the chamber face, then core rings from the
outside in, until the course's share of the dressed-stone volume is used; whatever is left of the wall
section is rubble core (facing-plus-core masonry).

Sources / labels
- Main tower: base diameter 12 m (FREE in the spec), height 14 m (Webster 1991), top diameter 6.8 m
  (Contu 2002) -- SPEC_PROTOCOL_v1.10_FROZEN A6.4 / A6.6 and S1 Table "literature family" (S4a_lever row).
- Course height: the spec default is 0.9 m (A6.6, FREE); it also names 0.5 m as an alternative key
  (`stages.geometry.course_height_m=0.5`). We use 0.5 m by default because it gives nearer-to-cubic blocks
  for a 450 kg median (0.19 m3, Webster 1991 via NUR 155). FREE either way.
- Stone density 2,386 kg/m3 (NUR 155, spec A6.1).
- ASSUMPTION: chamber floor radius 2.5 m (diameter 5 m), chamber height 9 m, superellipse corbel profile.
- ASSUMPTION: ring (block) depth 0.75 m; entrance corridor 1.2 m wide, 2.0 m high, facing SE.
- ASSUMPTION: multi-tower layout = central keep plus TWR_N-1 lateral towers (base 8 m, height 9 m, top 5.6 m,
  chamber r 1.6 m, h 6 m) abutting the keep; no curtain wall, courtyard or rifascio.
- DERIVED: the dressed-stone share of the wall section (fill fraction) = block volume / wall volume. With the
  spec dimensions the wall section is ~916 m3 and Webster's 1,350 t is 566 m3, so ~62% blocks, ~38% rubble core.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

DENSITY = 2386.0  # kg/m3, NUR 155 (spec A6.1)


@dataclass
class Tower:
    tid: int
    cx: float
    cy: float
    R0: float           # outer base radius (m)
    R1: float           # outer top radius (m)
    H: float            # height (m)
    rc0: float          # chamber floor radius (m)
    hc: float           # chamber height (m)
    door_angle: float | None = None   # radians; None = no entrance
    course_h: float = 0.5
    ring_d: float = 0.75
    fill: float = 1.0   # dressed-stone share of the wall section (set later)
    courses: list = field(default_factory=list)

    def r_out(self, z):
        return self.R0 + (self.R1 - self.R0) * min(max(z / self.H, 0.0), 1.0)

    def r_in(self, z):
        if z >= self.hc:
            return 0.0
        return self.rc0 * (1.0 - (z / self.hc) ** 2.5) ** 0.5   # ASSUMPTION corbel profile

    def course_edges(self):
        n = math.ceil(self.H / self.course_h - 1e-9)
        return [(k * self.course_h, min((k + 1) * self.course_h, self.H)) for k in range(n)]

    def wall_volume(self, samples=20):
        v = 0.0
        for z0, z1 in self.course_edges():
            v += self.course_area(z0, z1, samples) * (z1 - z0)
        return v

    def course_area(self, z0, z1, samples=20):
        a = 0.0
        for i in range(samples):
            z = z0 + (i + 0.5) * (z1 - z0) / samples
            a += math.pi * (self.r_out(z) ** 2 - self.r_in(z) ** 2)
        return a / samples


def make_layout(twr_n: int, course_h: float = 0.5) -> list[Tower]:
    se = math.radians(-45.0)   # ASSUMPTION: entrance facing SE (x east, y north)
    keep = Tower(0, 0.0, 0.0, 6.0, 3.4, 14.0, 2.5, 9.0, door_angle=se, course_h=course_h)
    towers = [keep]
    n_lat = max(0, twr_n - 1)
    if n_lat:
        dist = 6.0 + 4.0 - 0.3     # abutting the keep (ASSUMPTION)
        if n_lat == 1:
            angs = [se]
        elif n_lat == 2:
            angs = [se - math.radians(55), se + math.radians(55)]
        else:
            angs = [se + 2 * math.pi * i / n_lat + math.pi / n_lat for i in range(n_lat)]
        for i, a in enumerate(angs):
            towers.append(Tower(i + 1, dist * math.cos(a), dist * math.sin(a), 4.0, 2.8, 9.0, 1.6, 6.0,
                                door_angle=None, course_h=course_h))
    return towers


def assign_fill(towers: list[Tower], tonnes: float):
    """Split the site's stone over towers by wall volume; same dressed share in every tower.
    If the stone exceeds 95% of the wall section, scale all towers up (DERIVED; keeps the shape)."""
    vb = tonnes * 1000.0 / DENSITY
    vw = sum(t.wall_volume() for t in towers)
    f = vb / vw
    if f > 0.95:
        s = (f / 0.95) ** (1.0 / 3.0)
        for t in towers:
            t.cx *= s; t.cy *= s; t.R0 *= s; t.R1 *= s; t.H *= s; t.rc0 *= s; t.hc *= s
        vw = sum(t.wall_volume() for t in towers)
        f = vb / vw
    for t in towers:
        t.fill = f
    return vb, vw, f


class CourseCursor:
    """Hands out block positions in one course of one tower."""

    def __init__(self, tower: Tower, k: int, z0: float, z1: float):
        self.t, self.k, self.z0, self.z1 = tower, k, z0, z1
        self.h = z1 - z0
        zm = 0.5 * (z0 + z1)
        self.ro, self.ri = tower.r_out(zm), tower.r_in(zm)
        self.quota = tower.fill * tower.course_area(z0, z1) * self.h
        self.used = 0.0
        d = tower.ring_d
        rings = [self.ro - d / 2]                         # outer face
        if self.ri > 0:
            rings.append(self.ri + d / 2)                 # chamber face
        r = self.ro - 1.5 * d
        lim = (self.ri + 1.5 * d) if self.ri > 0 else d / 2
        while r >= lim - 1e-9:                            # core rings, outside in
            rings.append(r)
            r -= d
        if self.ri <= 0 and r > 0.05:
            rings.append(max(r, d / 4))                   # centre plug above the chamber
        self.rings = rings
        self.ring_i = 0
        self.theta = 0.0
        self.door = tower.door_angle if (tower.door_angle is not None and z0 < 2.0) else None
        self.core_r_out = self.ro - d                     # rubble core extent (for rendering), updated
        self.core_r_in = self.ri + d if self.ri > 0 else 0.0
        self.n_blocks = 0

    def full(self):
        return self.used >= self.quota - 1e-9

    def _door_skip(self, rc, th0, dth):
        if self.door is None:
            return th0
        half = 0.6 / max(rc, 0.3)
        a = (self.door - half) % (2 * math.pi)
        b = a + 2 * half
        for L, U in ((a - 2 * math.pi, b - 2 * math.pi), (a, b)):
            if th0 < U and th0 + dth > L:
                return U
        return th0

    def place(self, vol: float):
        """Return (rc, theta_mid, length, depth, ring_index) for a block of volume vol."""
        d = self.t.ring_d
        length = vol / (self.h * d)
        while True:
            ring_idx = min(self.ring_i, len(self.rings) - 1)
            rc = self.rings[ring_idx]
            circ_span = 2 * math.pi
            dth = min(length / max(rc, 0.2), circ_span)
            th0 = self._door_skip(rc, self.theta, dth)
            if th0 + dth <= circ_span + 1e-9 or self.ring_i >= len(self.rings) - 1:
                self.theta = th0 + dth
                if self.ring_i >= len(self.rings) - 1 and self.theta > circ_span:
                    self.theta -= circ_span          # overflow: wrap in the last ring (rare)
                break
            self.ring_i += 1
            self.theta = 0.0
        self.used += vol
        self.n_blocks += 1
        # rubble core = between the innermost used core ring and the chamber face ring
        if ring_idx >= (2 if self.ri > 0 else 1):
            self.core_r_out = min(self.core_r_out, rc - d / 2)
        return rc, th0 + dth / 2, length, d, ring_idx
