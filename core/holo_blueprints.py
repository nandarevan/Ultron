"""High-Detail Multi-Material 3D Mesh, Articulated Pose & Flight Engine for ULTRON Holo-Desk."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.config_loader import PROJECT_ROOT
from core.llm_router import LLMRouter, extract_json_object

logger = logging.getLogger("ultron.holo_blueprints")

# Blueprints that support the 5-Pose + Flight Motion interactive studio
POSEABLE_KEYS = frozenset({"ultron_suit", "batman_suit"})

POSE_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("heroic", "1. HEROIC POWER", "Commanding stance"),
    ("combat", "2. COMBAT GUARD", "Ready to strike"),
    ("attack", "3. ACTION STRIKE", "Aim & blast pose"),
    ("landing", "4. HERO LANDING", "3-point impact crouch"),
    ("command", "5. SKY COMMAND", "Arms wide dominance"),
)

FLIGHT_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("hover", "1. HOVER FLOAT", "Anti-gravity bob"),
    ("boost_up", "2. SKY LAUNCH", "Vertical jet boost"),
    ("cruise", "3. HYPER CRUISE", "Forward flight glide"),
    ("spiral", "4. ORBIT SPIRAL", "Banked aerial sweep"),
    ("none", "5. GROUNDED", "Static pose mode"),
)

# Material definitions shared by the live 3D renderer and Wavefront .MTL exporter for Blender
# Format: material_name -> (Kd_rgb_0_1, Ks_rgb_0_1, Ke_rgb_0_1, opacity_0_1)
MATERIAL_MTL_SPECS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float]] = {
    "titanium": ((0.68, 0.75, 0.84), (0.85, 0.90, 0.98), (0.0, 0.0, 0.0), 1.0),
    "chrome": ((0.84, 0.90, 0.97), (0.98, 0.99, 1.00), (0.0, 0.0, 0.0), 1.0),
    "gunmetal": ((0.28, 0.33, 0.41), (0.58, 0.65, 0.76), (0.0, 0.0, 0.0), 1.0),
    "carbon": ((0.11, 0.13, 0.17), (0.28, 0.32, 0.38), (0.0, 0.0, 0.0), 1.0),
    "stealth": ((0.20, 0.24, 0.31), (0.42, 0.48, 0.58), (0.0, 0.0, 0.0), 1.0),
    "bat_kevlar": ((0.22, 0.27, 0.36), (0.50, 0.58, 0.72), (0.0, 0.0, 0.0), 1.0),
    "bat_obsidian": ((0.09, 0.11, 0.16), (0.36, 0.42, 0.54), (0.0, 0.0, 0.0), 1.0),
    "bat_cape": ((0.10, 0.13, 0.22), (0.34, 0.42, 0.62), (0.0, 0.0, 0.0), 0.96),
    "bat_gold": ((0.96, 0.76, 0.18), (1.00, 0.92, 0.54), (0.08, 0.05, 0.0), 1.0),
    "pearl": ((0.89, 0.92, 0.96), (0.45, 0.48, 0.52), (0.0, 0.0, 0.0), 1.0),
    "warm_wood": ((0.70, 0.45, 0.24), (0.22, 0.18, 0.14), (0.0, 0.0, 0.0), 1.0),
    "pool_water": ((0.08, 0.80, 0.92), (0.90, 0.98, 1.00), (0.04, 0.30, 0.38), 0.86),
    "solar": ((0.09, 0.26, 0.62), (0.70, 0.82, 0.98), (0.0, 0.0, 0.0), 1.0),
    "emerald": ((0.16, 0.68, 0.38), (0.18, 0.30, 0.22), (0.0, 0.0, 0.0), 1.0),
    "copper": ((0.84, 0.47, 0.22), (0.92, 0.68, 0.48), (0.0, 0.0, 0.0), 1.0),
    "gold_metal": ((0.92, 0.74, 0.26), (0.98, 0.90, 0.60), (0.0, 0.0, 0.0), 1.0),
    "hyper_crimson": ((0.84, 0.10, 0.18), (0.95, 0.65, 0.70), (0.0, 0.0, 0.0), 1.0),
    "tire": ((0.09, 0.10, 0.12), (0.12, 0.12, 0.14), (0.0, 0.0, 0.0), 1.0),
    "glass": ((0.38, 0.80, 0.98), (0.95, 0.98, 1.00), (0.05, 0.14, 0.22), 0.58),
    "glass_warm": ((0.98, 0.78, 0.38), (0.95, 0.92, 0.82), (0.55, 0.38, 0.12), 0.88),
    "glass_dark": ((0.12, 0.20, 0.30), (0.90, 0.95, 1.00), (0.0, 0.0, 0.0), 0.78),
    "glass_gold": ((0.90, 0.66, 0.18), (0.98, 0.88, 0.55), (0.12, 0.08, 0.02), 0.84),
    "emissive_crimson": ((1.00, 0.14, 0.20), (1.00, 0.70, 0.70), (1.00, 0.16, 0.22), 1.0),
    "emissive_cyan": ((0.16, 0.92, 1.00), (0.90, 0.98, 1.00), (0.18, 0.94, 1.00), 1.0),
    "emissive_amber": ((1.00, 0.64, 0.14), (1.00, 0.90, 0.70), (1.00, 0.62, 0.12), 1.0),
    "emissive_white": ((0.92, 0.97, 1.00), (1.00, 1.00, 1.00), (0.90, 0.97, 1.00), 1.0),
    "emissive_emerald": ((0.18, 1.00, 0.62), (0.80, 1.00, 0.90), (0.18, 1.00, 0.62), 1.0),
    "blue": ((0.14, 0.56, 0.96), (0.70, 0.88, 1.00), (0.04, 0.16, 0.32), 0.92),
    "cyan": ((0.10, 0.78, 0.96), (0.80, 0.95, 1.00), (0.04, 0.24, 0.34), 0.92),
    "ice": ((0.55, 0.88, 1.00), (0.92, 0.98, 1.00), (0.10, 0.22, 0.30), 0.92),
    "gold": ((0.94, 0.76, 0.28), (0.98, 0.92, 0.65), (0.14, 0.10, 0.02), 0.96),
}


@dataclass
class HoloPart:
    """One grabbable 3D modular block/component belonging to a HoloBlueprint."""

    part_id: str
    name: str
    vertices: np.ndarray  # (N, 3) in blueprint-normalized space [-1, 1], y up
    faces: list[tuple[int, ...]]
    edges: list[tuple[int, int]]
    accent: str = "blue"
    face_materials: list[str] = field(default_factory=list)
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    layer: float = 0.0
    # Precomputed vectorized face triplets bound to this exact instance (zero id() reuse risk!)
    valid_faces: list[tuple[int, ...]] = field(init=False, repr=False)
    face_i0: np.ndarray = field(init=False, repr=False)
    face_i1: np.ndarray = field(init=False, repr=False)
    face_i2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.valid_faces = [f for f in self.faces if len(f) >= 3]
        if self.valid_faces:
            self.face_i0 = np.fromiter((f[0] for f in self.valid_faces), dtype=np.int32, count=len(self.valid_faces))
            self.face_i1 = np.fromiter((f[1] for f in self.valid_faces), dtype=np.int32, count=len(self.valid_faces))
            self.face_i2 = np.fromiter((f[2] for f in self.valid_faces), dtype=np.int32, count=len(self.valid_faces))
        else:
            empty = np.zeros(0, dtype=np.int32)
            self.face_i0 = empty
            self.face_i1 = empty
            self.face_i2 = empty


@dataclass
class HoloBlueprint:
    """Complete 3D project composed of modular grabbable parts + unified mesh data."""

    key: str
    title: str
    subtitle: str
    description: str
    parts: list[HoloPart]
    vertices: np.ndarray
    edges: list[tuple[int, int]]
    edge_colors: list[str]
    edge_layers: np.ndarray


class _PartMesh:
    """Builds a multi-material, richly sculpted 3D polygon mesh for one modular component."""

    def __init__(self, part_id: str, name: str, accent: str = "blue") -> None:
        self.part_id = part_id
        self.name = name
        self.accent = accent
        self._verts: list[tuple[float, float, float]] = []
        self._faces: list[tuple[int, ...]] = []
        self._face_mats: list[str] = []
        self._edges: set[tuple[int, int]] = set()

    def _add_v(self, x: float, y: float, z: float) -> int:
        idx = len(self._verts)
        self._verts.append((float(x), float(y), float(z)))
        return idx

    def _add_face(self, idxs: tuple[int, ...], mat: str | None = None) -> None:
        self._faces.append(idxs)
        self._face_mats.append(mat or self.accent)
        n = len(idxs)
        for i in range(n):
            a, b = idxs[i], idxs[(i + 1) % n]
            edge = (a, b) if a < b else (b, a)
            self._edges.add(edge)

    def transform_all(self, yaw: float = 0.0, pitch: float = 0.0, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        """Rotate and translate all vertices in this part (used for articulated torso/head poses)."""
        if not self._verts:
            return
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        ox, oy, oz = offset
        out: list[tuple[float, float, float]] = []
        for x, y, z in self._verts:
            # Pitch around X then yaw around Y
            y1 = y * cp - z * sp
            z1 = y * sp + z * cp
            x2 = x * cy + z1 * sy
            z2 = -x * sy + z1 * cy
            out.append((x2 + ox, y1 + oy, z2 + oz))
        self._verts = out

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        taper_top: float = 1.0,
        tilt_x: float = 0.0,
        tilt_z: float = 0.0,
        mat: str | None = None,
    ) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        tx, tz = hx * taper_top, hz * taper_top
        raw = [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz + hz),
            (cx - hx, cy - hy, cz + hz),
            (cx - tx, cy + hy - tilt_x - tilt_z, cz - tz),
            (cx + tx, cy + hy + tilt_x - tilt_z, cz - tz),
            (cx + tx, cy + hy + tilt_x + tilt_z, cz + tz),
            (cx - tx, cy + hy - tilt_x + tilt_z, cz + tz),
        ]
        v = [self._add_v(*p) for p in raw]
        self._add_face((v[0], v[1], v[2], v[3]), mat)
        self._add_face((v[4], v[7], v[6], v[5]), mat)
        self._add_face((v[3], v[2], v[6], v[7]), mat)
        self._add_face((v[1], v[0], v[4], v[5]), mat)
        self._add_face((v[0], v[3], v[7], v[4]), mat)
        self._add_face((v[2], v[1], v[5], v[6]), mat)

    def add_prism(
        self,
        cx: float,
        cy: float,
        cz: float,
        radius_bottom: float,
        radius_top: float,
        height: float,
        segments: int = 10,
        axis: str = "y",
        scale_z: float = 1.0,
        mat: str | None = None,
    ) -> None:
        h = height * 0.5
        bot: list[int] = []
        top: list[int] = []
        for i in range(segments):
            ang = (2.0 * math.pi * i) / segments
            ca, sa = math.cos(ang), math.sin(ang)
            if axis == "y":
                bot.append(self._add_v(cx + radius_bottom * ca, cy - h, cz + radius_bottom * sa * scale_z))
                top.append(self._add_v(cx + radius_top * ca, cy + h, cz + radius_top * sa * scale_z))
            elif axis == "z":
                bot.append(self._add_v(cx + radius_bottom * ca, cy + radius_bottom * sa * scale_z, cz - h))
                top.append(self._add_v(cx + radius_top * ca, cy + radius_top * sa * scale_z, cz + h))
            else:
                bot.append(self._add_v(cx - h, cy + radius_bottom * ca, cz + radius_bottom * sa * scale_z))
                top.append(self._add_v(cx + h, cy + radius_top * ca, cz + radius_top * sa * scale_z))

        for i in range(segments):
            ni = (i + 1) % segments
            self._add_face((bot[i], bot[ni], top[ni], top[i]), mat)
        if radius_bottom > 0.01:
            self._add_face(tuple(reversed(bot)), mat)
        if radius_top > 0.01:
            self._add_face(tuple(top), mat)

    def add_limb_segment(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        segments: int = 8,
        scale_depth: float = 1.0,
        mat: str | None = None,
    ) -> None:
        """Build an arbitrarily oriented tapered armor segment between two 3D joints."""
        a = np.array(p0, dtype=np.float32)
        b = np.array(p1, dtype=np.float32)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-5:
            return
        d = d / length
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(d[2])) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(d, up_ref)
        u = u / max(1e-6, float(np.linalg.norm(u)))
        v = np.cross(d, u)
        v = v / max(1e-6, float(np.linalg.norm(v)))

        ring0: list[int] = []
        ring1: list[int] = []
        for i in range(segments):
            ang = (2.0 * math.pi * i) / segments
            ca, sa = math.cos(ang), math.sin(ang) * scale_depth
            offset = u * ca + v * sa
            pt0 = a + offset * r0
            pt1 = b + offset * r1
            ring0.append(self._add_v(float(pt0[0]), float(pt0[1]), float(pt0[2])))
            ring1.append(self._add_v(float(pt1[0]), float(pt1[1]), float(pt1[2])))

        for i in range(segments):
            ni = (i + 1) % segments
            self._add_face((ring0[i], ring0[ni], ring1[ni], ring1[i]), mat)
        if r0 > 0.01:
            self._add_face(tuple(reversed(ring0)), mat)
        if r1 > 0.01:
            self._add_face(tuple(ring1), mat)

    def add_pyramid(
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        mat: str | None = None,
    ) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        b = [
            self._add_v(cx - hx, cy - hy, cz - hz),
            self._add_v(cx + hx, cy - hy, cz - hz),
            self._add_v(cx + hx, cy - hy, cz + hz),
            self._add_v(cx - hx, cy - hy, cz + hz),
        ]
        apex = self._add_v(cx, cy + hy, cz)
        self._add_face((b[0], b[1], b[2], b[3]), mat)
        for i in range(4):
            ni = (i + 1) % 4
            self._add_face((b[ni], b[i], apex), mat)

    def add_torus_segment(
        self,
        cx: float,
        cy: float,
        cz: float,
        major_r: float,
        minor_r: float,
        major_seg: int = 16,
        minor_seg: int = 6,
        axis: str = "z",
        mat: str | None = None,
    ) -> None:
        rings: list[list[int]] = []
        for i in range(major_seg):
            theta = (2.0 * math.pi * i) / major_seg
            ct, st = math.cos(theta), math.sin(theta)
            ring: list[int] = []
            for j in range(minor_seg):
                phi = (2.0 * math.pi * j) / minor_seg
                cp, sp = math.cos(phi), math.sin(phi)
                rr = major_r + minor_r * cp
                if axis == "z":
                    ring.append(self._add_v(cx + rr * ct, cy + rr * st, cz + minor_r * sp))
                else:
                    ring.append(self._add_v(cx + rr * ct, cy + minor_r * sp, cz + rr * st))
            rings.append(ring)

        for i in range(major_seg):
            ni = (i + 1) % major_seg
            for j in range(minor_seg):
                nj = (j + 1) % minor_seg
                self._add_face((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]), mat)

    def add_wedge(
        self,
        pts_left: list[tuple[float, float, float]],
        pts_right: list[tuple[float, float, float]],
        mat: str | None = None,
    ) -> None:
        """Build a closed 3D extruded solid between two matching 2D/3D loops."""
        n = min(len(pts_left), len(pts_right))
        if n < 3:
            return
        vl = [self._add_v(*p) for p in pts_left[:n]]
        vr = [self._add_v(*p) for p in pts_right[:n]]
        self._add_face(tuple(vl), mat)
        self._add_face(tuple(reversed(vr)), mat)
        for i in range(n):
            ni = (i + 1) % n
            self._add_face((vl[i], vl[ni], vr[ni], vr[i]), mat)


def _assemble_blueprint(
    key: str,
    title: str,
    subtitle: str,
    description: str,
    part_builders: list[_PartMesh],
) -> HoloBlueprint:
    """Normalize all parts together into [-0.95, 0.95] so they fit seamlessly when snapped."""
    all_raw = np.vstack([np.array(pm._verts, dtype=np.float32) for pm in part_builders if pm._verts])  # noqa: SLF001
    mins = all_raw.min(axis=0)
    maxs = all_raw.max(axis=0)
    center = (mins + maxs) * 0.5
    span = max(1e-5, float(np.max(maxs - mins)))
    scale = 1.92 / span

    y_min_norm = (float(mins[1]) - float(center[1])) * scale
    y_span_norm = max(1e-5, (float(maxs[1]) - float(mins[1])) * scale)

    parts: list[HoloPart] = []
    unified_verts: list[np.ndarray] = []
    unified_edges: list[tuple[int, int]] = []
    unified_colors: list[str] = []
    offset = 0

    for pm in part_builders:
        if not pm._verts:  # noqa: SLF001
            continue
        v = (np.array(pm._verts, dtype=np.float32) - center) * scale
        edges = sorted(pm._edges)  # noqa: SLF001
        part_center = v.mean(axis=0).astype(np.float32)
        layer = float(np.clip((float(part_center[1]) - y_min_norm) / y_span_norm, 0.0, 1.0))

        parts.append(
            HoloPart(
                part_id=pm.part_id,
                name=pm.name,
                vertices=v,
                faces=list(pm._faces),  # noqa: SLF001
                edges=edges,
                accent=pm.accent,
                face_materials=list(pm._face_mats),  # noqa: SLF001
                center=part_center,
                layer=layer,
            )
        )
        unified_verts.append(v)
        for a, b in edges:
            unified_edges.append((a + offset, b + offset))
            unified_colors.append(pm.accent)
        offset += len(v)

    verts_arr = np.vstack(unified_verts) if unified_verts else np.zeros((1, 3), dtype=np.float32)
    edge_layers = np.array(
        [((verts_arr[a, 1] + verts_arr[b, 1]) * 0.5 - y_min_norm) / y_span_norm for a, b in unified_edges],
        dtype=np.float32,
    )
    parts.sort(key=lambda p: p.layer)

    return HoloBlueprint(
        key=key,
        title=title,
        subtitle=subtitle,
        description=description,
        parts=parts,
        vertices=verts_arr,
        edges=unified_edges,
        edge_colors=unified_colors,
        edge_layers=edge_layers,
    )


# ---- ARTICULATED 5-POSE + FLIGHT SKELETON RIGS FOR ULTRON & BATMAN ARMORS ----

@dataclass(frozen=True)
class _ArmorRig:
    torso_yaw: float
    torso_pitch: float
    torso_offset: tuple[float, float, float]
    head_yaw: float
    head_pitch: float
    l_shoulder: tuple[float, float, float]
    l_elbow: tuple[float, float, float]
    l_wrist: tuple[float, float, float]
    r_shoulder: tuple[float, float, float]
    r_elbow: tuple[float, float, float]
    r_wrist: tuple[float, float, float]
    l_hip: tuple[float, float, float]
    l_knee: tuple[float, float, float]
    l_ankle: tuple[float, float, float]
    r_hip: tuple[float, float, float]
    r_knee: tuple[float, float, float]
    r_ankle: tuple[float, float, float]
    cape_spread: float  # 0.0 draped -> 1.0 wide bat-glider wingspan


_ARMOR_POSE_RIGS: dict[str, _ArmorRig] = {
    # Initial neutral assembly pose before user explicitly chooses 1 of the 5 poses
    "neutral": _ArmorRig(
        torso_yaw=0.0, torso_pitch=0.0, torso_offset=(0.0, 0.0, 0.0),
        head_yaw=0.0, head_pitch=0.0,
        l_shoulder=(-0.70, 0.34, 0.0), l_elbow=(-0.80, -0.14, -0.02), l_wrist=(-0.78, -0.58, 0.08),
        r_shoulder=(0.70, 0.34, 0.0), r_elbow=(0.80, -0.14, -0.02), r_wrist=(0.78, -0.58, 0.08),
        l_hip=(-0.22, -0.52, 0.0), l_knee=(-0.26, -1.12, 0.03), l_ankle=(-0.28, -1.72, -0.02),
        r_hip=(0.22, -0.52, 0.0), r_knee=(0.26, -1.12, 0.03), r_ankle=(0.28, -1.72, -0.02),
        cape_spread=0.18,
    ),
    # Pose 1: Commanding Heroic Power Stance
    "heroic": _ArmorRig(
        torso_yaw=0.10, torso_pitch=-0.04, torso_offset=(0.0, 0.02, 0.0),
        head_yaw=-0.08, head_pitch=0.04,
        l_shoulder=(-0.74, 0.36, 0.0), l_elbow=(-0.94, -0.08, -0.06), l_wrist=(-0.82, -0.46, 0.24),
        r_shoulder=(0.74, 0.36, 0.0), r_elbow=(0.94, -0.08, -0.06), r_wrist=(0.82, -0.46, 0.24),
        l_hip=(-0.24, -0.52, 0.0), l_knee=(-0.38, -1.10, 0.08), l_ankle=(-0.44, -1.70, 0.02),
        r_hip=(0.24, -0.52, 0.0), r_knee=(0.38, -1.10, 0.04), r_ankle=(0.44, -1.70, -0.06),
        cape_spread=0.42,
    ),
    # Pose 2: Martial Combat Guard (defensive front forearm, cocked power punch, braced stance)
    "combat": _ArmorRig(
        torso_yaw=-0.34, torso_pitch=0.10, torso_offset=(0.0, -0.08, 0.04),
        head_yaw=0.28, head_pitch=-0.05,
        l_shoulder=(-0.66, 0.34, 0.22), l_elbow=(-0.56, 0.06, 0.60), l_wrist=(-0.20, 0.36, 0.88),
        r_shoulder=(0.66, 0.34, -0.20), r_elbow=(0.92, -0.04, -0.34), r_wrist=(0.68, 0.14, 0.18),
        l_hip=(-0.24, -0.54, 0.12), l_knee=(-0.34, -1.04, 0.44), l_ankle=(-0.36, -1.66, 0.30),
        r_hip=(0.24, -0.54, -0.10), r_knee=(0.38, -1.08, -0.22), r_ankle=(0.48, -1.68, -0.46),
        cape_spread=0.58,
    ),
    # Pose 3: Signature Action Strike (Repulsor Blast / Batarang Throw forward!)
    "attack": _ArmorRig(
        torso_yaw=-0.26, torso_pitch=0.06, torso_offset=(0.0, 0.0, 0.04),
        head_yaw=0.22, head_pitch=-0.02,
        l_shoulder=(-0.70, 0.36, -0.14), l_elbow=(-1.06, 0.08, -0.36), l_wrist=(-1.24, -0.22, -0.42),
        r_shoulder=(0.68, 0.36, 0.14), r_elbow=(0.56, 0.32, 0.64), r_wrist=(0.38, 0.34, 1.16),
        l_hip=(-0.24, -0.52, -0.06), l_knee=(-0.36, -1.10, -0.16), l_ankle=(-0.44, -1.70, -0.32),
        r_hip=(0.24, -0.52, 0.08), r_knee=(0.30, -1.08, 0.34), r_ankle=(0.34, -1.68, 0.22),
        cape_spread=0.62,
    ),
    # Pose 4: Iconic Three-Point Superhero Landing Crouch!
    "landing": _ArmorRig(
        torso_yaw=0.14, torso_pitch=0.56, torso_offset=(0.0, -0.46, 0.24),
        head_yaw=-0.10, head_pitch=-0.38,
        l_shoulder=(-0.70, -0.12, 0.26), l_elbow=(-1.16, 0.12, -0.14), l_wrist=(-1.42, 0.38, -0.48),
        r_shoulder=(0.64, -0.12, 0.34), r_elbow=(0.48, -0.72, 0.56), r_wrist=(0.26, -1.32, 0.68),
        l_hip=(-0.26, -0.86, 0.06), l_knee=(-0.44, -0.82, 0.64), l_ankle=(-0.42, -1.44, 0.54),
        r_hip=(0.26, -0.86, -0.08), r_knee=(0.32, -1.40, 0.04), r_ankle=(0.40, -1.44, -0.56),
        cape_spread=0.82,
    ),
    # Pose 5: Sky Command / Victory Dominance (Arms spread wide & elevated, full Bat-Wings!)
    "command": _ArmorRig(
        torso_yaw=0.0, torso_pitch=-0.14, torso_offset=(0.0, 0.08, 0.0),
        head_yaw=0.0, head_pitch=0.12,
        l_shoulder=(-0.74, 0.42, 0.0), l_elbow=(-1.20, 0.58, 0.04), l_wrist=(-1.56, 0.88, 0.18),
        r_shoulder=(0.74, 0.42, 0.0), r_elbow=(1.20, 0.58, 0.04), r_wrist=(1.56, 0.88, 0.18),
        l_hip=(-0.24, -0.46, 0.0), l_knee=(-0.34, -1.04, 0.12), l_ankle=(-0.36, -1.66, -0.04),
        r_hip=(0.24, -0.46, 0.0), r_knee=(0.34, -1.04, 0.06), r_ankle=(0.38, -1.66, -0.12),
        cape_spread=1.0,
    ),
}


def _resolve_rig_with_flight(pose: str, flight_mode: str) -> tuple[_ArmorRig, bool]:
    """Combine the user's selected pose with aerodynamic flight posture & thruster state."""
    base = _ARMOR_POSE_RIGS.get((pose or "neutral").lower(), _ARMOR_POSE_RIGS["neutral"])
    fm = (flight_mode or "none").lower()
    if fm in ("boost_up", "cruise", "spiral"):
        # Blend aerodynamic swept wings/cape & thruster readiness while respecting the chosen pose!
        spread = max(base.cape_spread, 0.98 if fm == "cruise" else 0.78)
        if fm == "boost_up":
            return (
                _ArmorRig(
                    torso_yaw=base.torso_yaw * 0.4,
                    torso_pitch=-0.12,
                    torso_offset=(0.0, 0.06, 0.0),
                    head_yaw=base.head_yaw * 0.5,
                    head_pitch=0.14,
                    l_shoulder=base.l_shoulder,
                    l_elbow=(-0.88, -0.12, -0.16),
                    l_wrist=(-0.94, -0.58, -0.24),
                    r_shoulder=base.r_shoulder,
                    r_elbow=(0.88, -0.12, -0.16),
                    r_wrist=(0.94, -0.58, -0.24),
                    l_hip=(-0.21, -0.48, 0.0),
                    l_knee=(-0.24, -1.10, -0.06),
                    l_ankle=(-0.26, -1.74, -0.14),
                    r_hip=(0.21, -0.48, 0.0),
                    r_knee=(0.24, -1.10, 0.08),
                    r_ankle=(0.26, -1.72, -0.04),
                    cape_spread=spread,
                ),
                True,
            )
        return (
            _ArmorRig(
                torso_yaw=base.torso_yaw,
                torso_pitch=base.torso_pitch,
                torso_offset=base.torso_offset,
                head_yaw=base.head_yaw,
                head_pitch=base.head_pitch,
                l_shoulder=base.l_shoulder,
                l_elbow=base.l_elbow,
                l_wrist=base.l_wrist,
                r_shoulder=base.r_shoulder,
                r_elbow=base.r_elbow,
                r_wrist=base.r_wrist,
                l_hip=base.l_hip,
                l_knee=base.l_knee,
                l_ankle=base.l_ankle,
                r_hip=base.r_hip,
                r_knee=base.r_knee,
                r_ankle=base.r_ankle,
                cape_spread=spread,
            ),
            True,
        )
    if fm == "hover":
        return (
            _ArmorRig(
                torso_yaw=base.torso_yaw,
                torso_pitch=base.torso_pitch,
                torso_offset=base.torso_offset,
                head_yaw=base.head_yaw,
                head_pitch=base.head_pitch,
                l_shoulder=base.l_shoulder,
                l_elbow=base.l_elbow,
                l_wrist=base.l_wrist,
                r_shoulder=base.r_shoulder,
                r_elbow=base.r_elbow,
                r_wrist=base.r_wrist,
                l_hip=base.l_hip,
                l_knee=base.l_knee,
                l_ankle=base.l_ankle,
                r_hip=base.r_hip,
                r_knee=base.r_knee,
                r_ankle=base.r_ankle,
                cape_spread=max(base.cape_spread, 0.68),
            ),
            True,
        )
    return base, False


def _lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


# ---- 6 MODERN MULTI-MATERIAL HIGH-DETAIL 3D BLUEPRINTS ----

def build_ultron_suit(pose: str = "neutral", flight_mode: str = "none") -> HoloBlueprint:
    """6-Part Cinematic Full-Body Ultron Prime Armor supporting 5 Articulated Poses & Live Flight Thrusters."""
    rig, thrusters_on = _resolve_rig_with_flight(pose, flight_mode)
    tx, ty, tz = rig.torso_offset

    # 1. FULL ARMORED LEGS & BOOTS (ARTICULATED TO SELECTED POSE)
    p0 = _PartMesh("legs", "ARMORED LEGS & BOOTS", accent="titanium")
    pelvis_y = (rig.l_hip[1] + rig.r_hip[1]) * 0.5 + 0.08
    pelvis_z = (rig.l_hip[2] + rig.r_hip[2]) * 0.5
    p0.add_prism(0.0, pelvis_y + 0.02, pelvis_z, 0.28, 0.34, 0.22, segments=6, scale_z=0.66, mat="carbon")
    p0.add_box(0.0, pelvis_y + 0.06, pelvis_z + 0.01, 0.66, 0.11, 0.42, taper_top=0.95, mat="gunmetal")
    p0.add_box(0.0, pelvis_y - 0.06, pelvis_z + 0.08, 0.21, 0.22, 0.31, taper_top=0.76, mat="titanium")
    p0.add_box(0.0, pelvis_y + 0.03, pelvis_z + 0.235, 0.13, 0.075, 0.05, mat="chrome")
    p0.add_box(0.0, pelvis_y + 0.03, pelvis_z + 0.265, 0.075, 0.035, 0.03, mat="emissive_crimson")

    for side, hip, knee, ankle in (
        (-1.0, rig.l_hip, rig.l_knee, rig.l_ankle),
        (1.0, rig.r_hip, rig.r_knee, rig.r_ankle),
    ):
        p0.add_box(hip[0] + side * 0.14, pelvis_y - 0.03, hip[2], 0.11, 0.21, 0.30, taper_top=0.78, tilt_x=-side * 0.05, mat="titanium")
        # Articulated Thigh (carbon core + sculpted titanium armor + crimson outer vein)
        p0.add_limb_segment(hip, knee, 0.145, 0.120, segments=6, mat="carbon")
        p0.add_limb_segment(
            (hip[0] + side * 0.01, hip[1] - 0.04, hip[2] + 0.07),
            (knee[0], knee[1] + 0.06, knee[2] + 0.07),
            0.135, 0.105, segments=6, scale_depth=0.65, mat="titanium",
        )
        mid_t = _lerp3(hip, knee, 0.5)
        p0.add_box(mid_t[0] + side * 0.11, mid_t[1], mid_t[2] + 0.02, 0.06, 0.26, 0.16, mat="gunmetal")
        p0.add_box(mid_t[0] + side * 0.145, mid_t[1], mid_t[2] + 0.03, 0.025, 0.22, 0.045, mat="emissive_crimson")
        # Knee assembly + chrome guard + glowing crimson power cell
        p0.add_prism(knee[0], knee[1], knee[2], 0.11, 0.11, 0.15, segments=6, axis="x", mat="carbon")
        p0.add_box(knee[0], knee[1], knee[2] + 0.10, 0.19, 0.18, 0.14, taper_top=0.74, mat="chrome")
        p0.add_box(knee[0], knee[1], knee[2] + 0.175, 0.085, 0.052, 0.03, mat="emissive_crimson")
        # Articulated Shin + chrome ridge + rear calf thruster
        p0.add_limb_segment(knee, ankle, 0.125, 0.095, segments=6, mat="carbon")
        p0.add_limb_segment(
            (knee[0], knee[1] - 0.05, knee[2] + 0.07),
            (ankle[0], ankle[1] + 0.05, ankle[2] + 0.07),
            0.115, 0.085, segments=6, scale_depth=0.62, mat="titanium",
        )
        mid_s = _lerp3(knee, ankle, 0.5)
        p0.add_box(mid_s[0], mid_s[1], mid_s[2] - 0.12, 0.13, 0.28, 0.10, mat="gunmetal")
        p0.add_box(mid_s[0], mid_s[1] - 0.13, mid_s[2] - 0.15, 0.07, 0.06, 0.05, mat="emissive_crimson")
        # Heavy combat boot + chrome toe + optional blazing flight jet flame!
        p0.add_box(ankle[0], ankle[1] - 0.06, ankle[2] + 0.09, 0.22, 0.14, 0.42, taper_top=0.82, mat="gunmetal")
        p0.add_box(ankle[0], ankle[1] - 0.04, ankle[2] + 0.14, 0.18, 0.11, 0.25, taper_top=0.84, mat="titanium")
        p0.add_box(ankle[0], ankle[1] - 0.09, ankle[2] + 0.30, 0.19, 0.085, 0.14, taper_top=0.68, mat="chrome")
        p0.add_box(ankle[0] + side * 0.115, ankle[1] - 0.03, ankle[2] + 0.05, 0.025, 0.048, 0.15, mat="emissive_crimson")
        if thrusters_on:
            # Live molten crimson + amber boot jet flame!
            p0.add_limb_segment(
                (ankle[0], ankle[1] - 0.14, ankle[2] + 0.02),
                (ankle[0], ankle[1] - 0.50, ankle[2] - 0.06),
                0.085, 0.015, segments=6, mat="emissive_crimson",
            )
            p0.add_limb_segment(
                (ankle[0], ankle[1] - 0.14, ankle[2] + 0.02),
                (ankle[0], ankle[1] - 0.34, ankle[2] - 0.03),
                0.055, 0.012, segments=6, mat="emissive_amber",
            )

    # 2. SCULPTED TITANIUM TORSO (ROTATED & OFFSET TO POSE)
    p1 = _PartMesh("torso", "TITANIUM TORSO", accent="titanium")
    p1.add_prism(0.0, -0.18, 0.0, 0.29, 0.38, 0.32, segments=8, scale_z=0.64, mat="carbon")
    p1.add_prism(0.0, 0.18, 0.0, 0.40, 0.62, 0.48, segments=8, scale_z=0.66, mat="gunmetal")
    for idx, ay in enumerate((-0.28, -0.17, -0.06)):
        w_ab = 0.29 + idx * 0.055
        p1.add_box(0.0, ay, 0.22, w_ab, 0.082, 0.075, taper_top=0.92, mat="titanium")
        p1.add_box(-w_ab * 0.58, ay, 0.15, 0.085, 0.06, 0.15, mat="gunmetal")
        p1.add_box(w_ab * 0.58, ay, 0.15, 0.085, 0.06, 0.15, mat="gunmetal")
    for side in (-1.0, 1.0):
        p1.add_box(side * 0.33, -0.16, 0.15, 0.035, 0.10, 0.07, tilt_x=side * 0.02, mat="emissive_crimson")
        p1.add_box(side * 0.36, -0.03, 0.16, 0.035, 0.10, 0.07, tilt_x=side * 0.02, mat="emissive_crimson")
        p1.add_box(side * 0.28, 0.23, 0.26, 0.36, 0.29, 0.14, taper_top=0.84, tilt_x=-side * 0.06, mat="titanium")
        p1.add_box(side * 0.30, 0.38, 0.24, 0.30, 0.075, 0.13, tilt_x=-side * 0.05, mat="chrome")
        p1.add_box(side * 0.30, 0.10, 0.325, 0.20, 0.038, 0.035, tilt_x=side * 0.025, mat="emissive_crimson")
        p1.add_box(side * 0.25, 0.24, -0.27, 0.20, 0.38, 0.11, taper_top=0.76, mat="titanium")
        p1.add_box(side * 0.28, 0.28, -0.33, 0.04, 0.24, 0.035, mat="emissive_crimson")
    p1.add_prism(0.0, 0.48, 0.0, 0.54, 0.24, 0.15, segments=8, scale_z=0.64, mat="gunmetal")
    p1.add_box(0.0, 0.50, -0.14, 0.42, 0.15, 0.13, taper_top=0.78, mat="chrome")
    for sy in (-0.20, -0.02, 0.16, 0.34):
        p1.add_box(0.0, sy, -0.30, 0.095, 0.11, 0.085, mat="gunmetal")
        p1.add_box(0.0, sy, -0.35, 0.048, 0.055, 0.032, mat="emissive_crimson")
    p1.transform_all(yaw=rig.torso_yaw, pitch=rig.torso_pitch, offset=(tx, ty, tz))

    # 3. LIVING MOLTEN CRIMSON CHEST ARC CORE
    p2 = _PartMesh("core", "CRIMSON ARC CORE", accent="emissive_crimson")
    p2.add_prism(0.0, 0.23, 0.32, 0.20, 0.175, 0.075, segments=8, axis="z", mat="gunmetal")
    p2.add_torus_segment(0.0, 0.23, 0.36, major_r=0.145, minor_r=0.032, major_seg=10, minor_seg=4, axis="z", mat="chrome")
    p2.add_torus_segment(0.0, 0.23, 0.38, major_r=0.112, minor_r=0.028, major_seg=10, minor_seg=4, axis="z", mat="emissive_crimson")
    p2.add_prism(0.0, 0.23, 0.40, 0.082, 0.055, 0.055, segments=8, axis="z", mat="emissive_amber")
    p2.transform_all(yaw=rig.torso_yaw, pitch=rig.torso_pitch, offset=(tx, ty, tz))

    # 4 & 5. ARTICULATED LEFT & RIGHT ARMS, PAULDRONS & REPULSOR GAUNTLETS
    def _build_ultron_arm(
        part_id: str,
        title: str,
        side: float,
        sh: tuple[float, float, float],
        el: tuple[float, float, float],
        wr: tuple[float, float, float],
    ) -> _PartMesh:
        pa = _PartMesh(part_id, title, accent="titanium")
        pa.add_box(sh[0], sh[1] + 0.05, sh[2], 0.44, 0.20, 0.42, taper_top=0.70, tilt_x=-side * 0.11, mat="titanium")
        pa.add_box(sh[0] + side * 0.06, sh[1] + 0.15, sh[2], 0.30, 0.075, 0.34, taper_top=0.68, tilt_x=-side * 0.10, mat="chrome")
        pa.add_box(sh[0] + side * 0.21, sh[1] + 0.03, sh[2] + 0.05, 0.038, 0.085, 0.18, mat="emissive_crimson")
        # Articulated bicep & elbow
        pa.add_limb_segment(sh, el, 0.135, 0.112, segments=6, mat="carbon")
        pa.add_limb_segment(
            (sh[0] + side * 0.05, sh[1], sh[2] + 0.02),
            (el[0] + side * 0.04, el[1], el[2] + 0.02),
            0.115, 0.095, segments=6, scale_depth=0.72, mat="titanium",
        )
        pa.add_prism(el[0], el[1], el[2], 0.11, 0.11, 0.13, segments=8, axis="x", mat="gunmetal")
        # Articulated cyber forearm + crimson strip
        pa.add_limb_segment(el, wr, 0.125, 0.100, segments=6, mat="gunmetal")
        pa.add_limb_segment(
            (el[0] + side * 0.04, el[1], el[2] + 0.03),
            (wr[0] + side * 0.03, wr[1], wr[2] + 0.03),
            0.105, 0.085, segments=6, scale_depth=0.72, mat="titanium",
        )
        pa.add_limb_segment(
            (el[0] + side * 0.105, el[1], el[2] + 0.04),
            (wr[0] + side * 0.095, wr[1], wr[2] + 0.04),
            0.024, 0.024, segments=4, mat="emissive_crimson",
        )
        # Fist + palm repulsor (glowing repulsor burst in attack pose or flight!)
        pa.add_box(wr[0], wr[1], wr[2], 0.15, 0.16, 0.16, taper_top=0.86, mat="gunmetal")
        pa.add_box(wr[0], wr[1], wr[2] + 0.08, 0.12, 0.085, 0.045, mat="chrome")
        pa.add_box(wr[0], wr[1] - 0.04, wr[2] + 0.095, 0.065, 0.065, 0.035, mat="emissive_crimson")
        if pose == "attack" and side > 0:
            # Blazing right-palm repulsor energy beam cone!
            pa.add_limb_segment(
                (wr[0], wr[1], wr[2] + 0.12),
                (wr[0], wr[1], wr[2] + 0.60),
                0.08, 0.02, segments=6, mat="emissive_crimson",
            )
            pa.add_limb_segment(
                (wr[0], wr[1], wr[2] + 0.12),
                (wr[0], wr[1], wr[2] + 0.42),
                0.05, 0.015, segments=6, mat="emissive_amber",
            )
        elif thrusters_on:
            pa.add_limb_segment(
                (wr[0], wr[1] - 0.09, wr[2]),
                (wr[0] + side * 0.06, wr[1] - 0.34, wr[2] - 0.08),
                0.05, 0.012, segments=6, mat="emissive_amber",
            )
        return pa

    p3 = _build_ultron_arm("left_arm", "LEFT ARM & GAUNTLET", -1.0, rig.l_shoulder, rig.l_elbow, rig.l_wrist)
    p4 = _build_ultron_arm("right_arm", "RIGHT ARM & GAUNTLET", 1.0, rig.r_shoulder, rig.r_elbow, rig.r_wrist)

    # 6. SLEEK SCULPTED ULTRON PRIME HELMET
    p5 = _PartMesh("helmet", "ULTRON PRIME HELMET", accent="chrome")
    p5.add_prism(0.0, 0.06, 0.0, 0.125, 0.135, 0.15, segments=8, mat="carbon")
    p5.add_prism(-0.125, 0.05, 0.02, 0.028, 0.028, 0.14, segments=6, mat="gunmetal")
    p5.add_prism(0.125, 0.05, 0.02, 0.028, 0.028, 0.14, segments=6, mat="gunmetal")
    p5.add_prism(0.0, 0.23, 0.02, 0.145, 0.185, 0.19, segments=8, scale_z=1.12, mat="carbon")
    p5.add_box(0.0, 0.185, 0.195, 0.135, 0.034, 0.04, mat="emissive_crimson")
    p5.add_box(-0.07, 0.215, 0.185, 0.045, 0.025, 0.035, mat="emissive_crimson")
    p5.add_box(0.07, 0.215, 0.185, 0.045, 0.025, 0.035, mat="emissive_crimson")
    p5.add_box(0.0, 0.125, 0.17, 0.145, 0.068, 0.11, taper_top=0.72, mat="titanium")
    p5.add_box(0.0, 0.26, 0.21, 0.052, 0.12, 0.065, taper_top=0.75, mat="chrome")
    p5.add_box(-0.135, 0.215, 0.135, 0.10, 0.15, 0.13, taper_top=0.78, tilt_x=0.04, mat="titanium")
    p5.add_box(0.135, 0.215, 0.135, 0.10, 0.15, 0.13, taper_top=0.78, tilt_x=-0.04, mat="titanium")
    p5.add_prism(0.0, 0.37, 0.01, 0.205, 0.175, 0.17, segments=8, scale_z=1.12, mat="titanium")
    p5.add_prism(0.0, 0.50, -0.01, 0.165, 0.075, 0.14, segments=8, scale_z=1.06, mat="titanium")
    p5.add_box(0.0, 0.49, 0.02, 0.058, 0.17, 0.30, taper_top=0.72, mat="chrome")
    p5.add_box(-0.09, 0.35, 0.205, 0.13, 0.042, 0.07, tilt_x=-0.03, mat="chrome")
    p5.add_box(0.09, 0.35, 0.205, 0.13, 0.042, 0.07, tilt_x=0.03, mat="chrome")
    p5.add_box(-0.088, 0.305, 0.228, 0.108, 0.034, 0.038, tilt_x=-0.024, mat="emissive_crimson")
    p5.add_box(0.088, 0.305, 0.228, 0.108, 0.034, 0.038, tilt_x=0.024, mat="emissive_crimson")
    p5.add_box(0.0, 0.415, 0.20, 0.032, 0.06, 0.035, mat="emissive_crimson")
    for side in (-1.0, 1.0):
        p5.add_prism(side * 0.21, 0.30, 0.0, 0.062, 0.062, 0.07, segments=8, axis="x", mat="gunmetal")
        p5.add_box(side * 0.255, 0.34, -0.03, 0.046, 0.28, 0.14, taper_top=0.68, tilt_x=-side * 0.07, mat="chrome")
        p5.add_box(side * 0.265, 0.31, 0.03, 0.022, 0.11, 0.035, mat="emissive_crimson")
    # Position helmet cleanly atop posed neck/torso
    neck_y = 0.53 * math.cos(rig.torso_pitch) + ty
    neck_z = 0.53 * math.sin(rig.torso_pitch) + tz
    p5.transform_all(yaw=rig.torso_yaw + rig.head_yaw, pitch=rig.torso_pitch * 0.5 + rig.head_pitch, offset=(tx, neck_y, neck_z))

    return _assemble_blueprint(
        "ultron_suit",
        "ULTRON PRIME ARMOR",
        "6 FULL-BODY VIBRANIUM PARTS • 5 POSES",
        "Full-body modern Ultron Prime armor in brushed titanium, dark carbon, chrome, and living crimson energy",
        [p0, p1, p2, p3, p4, p5],
    )


def build_batman_suit(pose: str = "neutral", flight_mode: str = "none") -> HoloBlueprint:
    """6-Part Modern Tactical Batman Armor (Kevlar, Obsidian Cowl, Gold Utility Belt, Bat-Wings & Detective Lenses)."""
    rig, thrusters_on = _resolve_rig_with_flight(pose, flight_mode)
    tx, ty, tz = rig.torso_offset

    # 1. TACTICAL ARMORED LEGS & HEAVY COMBAT BOOTS
    p0 = _PartMesh("legs", "TACTICAL LEGS & BOOTS", accent="bat_kevlar")
    pelvis_y = (rig.l_hip[1] + rig.r_hip[1]) * 0.5 + 0.08
    pelvis_z = (rig.l_hip[2] + rig.r_hip[2]) * 0.5
    p0.add_prism(0.0, pelvis_y, pelvis_z, 0.30, 0.35, 0.24, segments=8, scale_z=0.68, mat="bat_obsidian")
    p0.add_box(0.0, pelvis_y - 0.05, pelvis_z + 0.06, 0.22, 0.22, 0.30, taper_top=0.80, mat="bat_kevlar")

    for side, hip, knee, ankle in (
        (-1.0, rig.l_hip, rig.l_knee, rig.l_ankle),
        (1.0, rig.r_hip, rig.r_knee, rig.r_ankle),
    ):
        # Armored Kevlar thighs + obsidian tactical holster strap
        p0.add_limb_segment(hip, knee, 0.15, 0.125, segments=6, mat="bat_obsidian")
        p0.add_limb_segment(
            (hip[0] + side * 0.01, hip[1] - 0.04, hip[2] + 0.06),
            (knee[0], knee[1] + 0.06, knee[2] + 0.06),
            0.14, 0.11, segments=6, scale_depth=0.68, mat="bat_kevlar",
        )
        mid_t = _lerp3(hip, knee, 0.45)
        p0.add_box(mid_t[0] + side * 0.12, mid_t[1], mid_t[2], 0.065, 0.18, 0.18, mat="gunmetal")
        p0.add_box(mid_t[0] + side * 0.155, mid_t[1], mid_t[2] + 0.03, 0.025, 0.09, 0.05, mat="bat_gold")  # thigh gadget clasp
        # Sculpted heavy knee armor + glowing cyan micro-sensor
        p0.add_box(knee[0], knee[1], knee[2] + 0.095, 0.20, 0.19, 0.15, taper_top=0.76, mat="bat_obsidian")
        p0.add_box(knee[0], knee[1] + 0.02, knee[2] + 0.17, 0.10, 0.05, 0.03, mat="titanium")
        # Layered combat greaves & armored boots
        p0.add_limb_segment(knee, ankle, 0.13, 0.10, segments=6, mat="bat_obsidian")
        p0.add_limb_segment(
            (knee[0], knee[1] - 0.05, knee[2] + 0.06),
            (ankle[0], ankle[1] + 0.05, ankle[2] + 0.07),
            0.12, 0.09, segments=6, scale_depth=0.66, mat="gunmetal",
        )
        p0.add_box(ankle[0], ankle[1] - 0.06, ankle[2] + 0.09, 0.23, 0.15, 0.44, taper_top=0.82, mat="bat_obsidian")
        p0.add_box(ankle[0], ankle[1] - 0.09, ankle[2] + 0.30, 0.19, 0.09, 0.15, taper_top=0.72, mat="gunmetal")
        p0.add_box(ankle[0] + side * 0.115, ankle[1] - 0.03, ankle[2] + 0.04, 0.025, 0.05, 0.14, mat="emissive_cyan")
        if thrusters_on:
            # Sleek blue-cyan WayneTech boot stabilizer plasma flames!
            p0.add_limb_segment(
                (ankle[0], ankle[1] - 0.14, ankle[2] + 0.01),
                (ankle[0], ankle[1] - 0.46, ankle[2] - 0.06),
                0.08, 0.015, segments=6, mat="emissive_cyan",
            )
            p0.add_limb_segment(
                (ankle[0], ankle[1] - 0.14, ankle[2] + 0.01),
                (ankle[0], ankle[1] - 0.30, ankle[2] - 0.03),
                0.048, 0.012, segments=6, mat="emissive_white",
            )

    # 2. MUSCULAR BAT-KEVLAR TORSO & ICONIC METALLIC GOLD UTILITY BELT
    p1 = _PartMesh("torso", "KEVLAR TORSO & BELT", accent="bat_kevlar")
    p1.add_prism(0.0, -0.18, 0.0, 0.31, 0.40, 0.34, segments=8, scale_z=0.66, mat="bat_obsidian")
    p1.add_prism(0.0, 0.19, 0.0, 0.42, 0.64, 0.48, segments=8, scale_z=0.68, mat="bat_kevlar")
    # Sculpted 6-pack Kevlar abdominal armor plates
    for idx, ay in enumerate((-0.26, -0.15, -0.04)):
        w_ab = 0.28 + idx * 0.05
        p1.add_box(-w_ab * 0.26, ay, 0.225, w_ab * 0.46, 0.082, 0.075, taper_top=0.90, mat="gunmetal")
        p1.add_box(w_ab * 0.26, ay, 0.225, w_ab * 0.46, 0.082, 0.075, taper_top=0.90, mat="gunmetal")
    # Heroic sculpted chest armor slabs + collar guard + back grapple/thruster pack
    for side in (-1.0, 1.0):
        p1.add_box(side * 0.28, 0.23, 0.24, 0.36, 0.30, 0.13, taper_top=0.84, tilt_x=-side * 0.05, mat="bat_kevlar")
        p1.add_box(side * 0.30, 0.39, 0.22, 0.28, 0.08, 0.13, tilt_x=-side * 0.04, mat="bat_obsidian")
        p1.add_box(side * 0.34, -0.10, 0.15, 0.032, 0.18, 0.06, mat="emissive_cyan")  # subtle WayneTech tactical accent
    p1.add_prism(0.0, 0.48, 0.0, 0.54, 0.25, 0.15, segments=8, scale_z=0.66, mat="bat_obsidian")
    # Iconic METALLIC GOLD MULTI-POUCH UTILITY BELT!
    p1.add_box(0.0, -0.35, 0.01, 0.72, 0.105, 0.47, mat="bat_gold")
    p1.add_box(0.0, -0.35, 0.26, 0.16, 0.115, 0.06, mat="gold_metal")               # center Bat-buckle
    p1.add_box(0.0, -0.35, 0.295, 0.09, 0.045, 0.025, mat="emissive_amber")          # glowing buckle emblem
    for px, pz in ((-0.26, 0.24), (-0.14, 0.25), (0.14, 0.25), (0.26, 0.24), (-0.36, 0.08), (0.36, 0.08)):
        p1.add_box(px, -0.35, pz, 0.09, 0.125, 0.085, mat="bat_gold")                # golden utility pouches
        p1.add_box(px, -0.30, pz + 0.03, 0.07, 0.025, 0.05, mat="bat_obsidian")      # pouch clasp trim
    # Back tactical jet-wing pack
    p1.add_box(0.0, 0.20, -0.29, 0.42, 0.38, 0.14, taper_top=0.84, mat="bat_obsidian")
    p1.add_box(-0.14, 0.12, -0.36, 0.09, 0.14, 0.06, mat="gunmetal")
    p1.add_box(0.14, 0.12, -0.36, 0.09, 0.14, 0.06, mat="gunmetal")
    if thrusters_on:
        p1.add_limb_segment((-0.14, 0.04, -0.36), (-0.18, -0.30, -0.44), 0.055, 0.014, segments=6, mat="emissive_cyan")
        p1.add_limb_segment((0.14, 0.04, -0.36), (0.18, -0.30, -0.44), 0.055, 0.014, segments=6, mat="emissive_cyan")
    p1.transform_all(yaw=rig.torso_yaw, pitch=rig.torso_pitch, offset=(tx, ty, tz))

    # 3. 3D BAT CHEST EMBLEM & DRAMATIC SCULPTED BAT-CAPE / GLIDER WINGS!
    p2 = _PartMesh("cape_emblem", "BAT EMBLEM & WINGS", accent="bat_gold")
    # Iconic 3D sculpted Bat-Symbol on the chest (gold glowing frame + dark obsidian bat wings silhouette!)
    p2.add_box(0.0, 0.24, 0.32, 0.46, 0.17, 0.032, taper_top=0.92, mat="emissive_amber")
    p2.add_box(0.0, 0.24, 0.34, 0.42, 0.13, 0.036, mat="bat_obsidian")
    p2.add_box(0.0, 0.24, 0.355, 0.11, 0.16, 0.036, taper_top=0.65, mat="bat_obsidian")  # bat body/ears
    p2.add_box(-0.18, 0.27, 0.35, 0.16, 0.10, 0.032, tilt_x=0.05, mat="bat_obsidian")     # bat wing L
    p2.add_box(0.18, 0.27, 0.35, 0.16, 0.10, 0.032, tilt_x=-0.05, mat="bat_obsidian")     # bat wing R
    # Dramatic Multi-Faceted Tactical Bat-Cape / Glider Wings (spreads wide in Command & Flight!)
    sp = rig.cape_spread
    wing_w = 0.62 + sp * 1.32
    wing_drop = -1.48 + sp * 0.96
    wing_back = -0.34 - sp * 0.18
    for side in (-1.0, 1.0):
        # Inner draped cape panel
        p2.add_wedge(
            [
                (side * 0.06, 0.46, -0.24),
                (side * (0.48 + sp * 0.32), 0.44, -0.26),
                (side * (0.64 + sp * 0.48), wing_drop * 0.72, wing_back - 0.12),
                (side * 0.08, wing_drop * 0.85, wing_back - 0.18),
            ],
            [
                (side * 0.06, 0.44, -0.28),
                (side * (0.48 + sp * 0.32), 0.42, -0.30),
                (side * (0.64 + sp * 0.48), wing_drop * 0.72 - 0.04, wing_back - 0.16),
                (side * 0.08, wing_drop * 0.85 - 0.04, wing_back - 0.22),
            ],
            mat="bat_cape",
        )
        # Outer scalloped Bat-Glider Wing panel (dramatic wide dark-knight wingspan!)
        p2.add_wedge(
            [
                (side * (0.46 + sp * 0.30), 0.44, -0.26),
                (side * wing_w, 0.28 + sp * 0.28, wing_back + 0.06),
                (side * (wing_w * 0.88), wing_drop * 0.56, wing_back - 0.08),
                (side * (0.62 + sp * 0.46), wing_drop * 0.72, wing_back - 0.12),
            ],
            [
                (side * (0.46 + sp * 0.30), 0.41, -0.30),
                (side * wing_w, 0.25 + sp * 0.28, wing_back + 0.02),
                (side * (wing_w * 0.88), wing_drop * 0.56 - 0.04, wing_back - 0.12),
                (side * (0.62 + sp * 0.46), wing_drop * 0.72 - 0.04, wing_back - 0.16),
            ],
            mat="bat_obsidian",
        )
        # Sleek metallic wing rib spar (lights up cyan when gliding/flying!)
        p2.add_limb_segment(
            (side * 0.34, 0.44, -0.26),
            (side * wing_w, 0.27 + sp * 0.28, wing_back + 0.05),
            0.032, 0.018, segments=5, mat="emissive_cyan" if thrusters_on else "gunmetal",
        )
    p2.transform_all(yaw=rig.torso_yaw, pitch=rig.torso_pitch, offset=(tx, ty, tz))

    # 4 & 5. TACTICAL ARMS & 3-BLADE RAZOR BAT-GAUNTLETS
    def _build_bat_arm(
        part_id: str,
        title: str,
        side: float,
        sh: tuple[float, float, float],
        el: tuple[float, float, float],
        wr: tuple[float, float, float],
    ) -> _PartMesh:
        pa = _PartMesh(part_id, title, accent="bat_obsidian")
        # Layered dark armored shoulder pauldron with sleek gunmetal edge
        pa.add_box(sh[0], sh[1] + 0.05, sh[2], 0.42, 0.20, 0.40, taper_top=0.72, tilt_x=-side * 0.10, mat="bat_obsidian")
        pa.add_box(sh[0] + side * 0.04, sh[1] + 0.14, sh[2], 0.28, 0.06, 0.32, taper_top=0.72, tilt_x=-side * 0.09, mat="gunmetal")
        # Kevlar bicep + elbow pad
        pa.add_limb_segment(sh, el, 0.14, 0.118, segments=6, mat="bat_kevlar")
        pa.add_prism(el[0], el[1], el[2], 0.11, 0.11, 0.13, segments=6, axis="x", mat="bat_obsidian")
        # Heavy obsidian Bat-Gauntlet + 3 iconic CHROME FOREARM FIN BLADES!
        pa.add_limb_segment(el, wr, 0.13, 0.105, segments=6, mat="bat_obsidian")
        for t_fin in (0.28, 0.52, 0.76):
            fp = _lerp3(el, wr, t_fin)
            pa.add_box(fp[0] + side * 0.13, fp[1], fp[2] - 0.04, 0.10, 0.042, 0.11, taper_top=0.45, mat="chrome")
        # Left forearm glowing cyan WayneTech Holo-Comm display
        if side < 0:
            mp = _lerp3(el, wr, 0.58)
            pa.add_box(mp[0] - 0.02, mp[1] + 0.04, mp[2] + 0.095, 0.085, 0.11, 0.03, mat="emissive_cyan")
        # Armored combat glove + gold knuckle accent (and glowing golden Batarang in right hand on Attack pose!)
        pa.add_box(wr[0], wr[1], wr[2], 0.15, 0.16, 0.16, taper_top=0.86, mat="bat_obsidian")
        pa.add_box(wr[0], wr[1], wr[2] + 0.08, 0.125, 0.075, 0.045, mat="gunmetal")
        if pose == "attack" and side > 0:
            # Iconic metallic-gold glowing Batarang held ready to throw!
            pa.add_box(wr[0], wr[1] + 0.02, wr[2] + 0.22, 0.38, 0.04, 0.12, taper_top=0.65, mat="bat_gold")
            pa.add_box(wr[0], wr[1] + 0.02, wr[2] + 0.26, 0.14, 0.045, 0.05, mat="emissive_cyan")
        return pa

    p3 = _build_bat_arm("left_arm", "LEFT BAT-GAUNTLET", -1.0, rig.l_shoulder, rig.l_elbow, rig.l_wrist)
    p4 = _build_bat_arm("right_arm", "RIGHT BAT-GAUNTLET", 1.0, rig.r_shoulder, rig.r_elbow, rig.r_wrist)

    # 6. ICONIC BATMAN TACTICAL COWL (POINTED BAT-EARS & GLOWING WHITE-CYAN DETECTIVE LENSES!)
    p5 = _PartMesh("helmet", "BATMAN TACTICAL COWL", accent="bat_obsidian")
    # Armored segmented Kevlar neck
    p5.add_prism(0.0, 0.06, 0.0, 0.135, 0.145, 0.16, segments=8, mat="bat_obsidian")
    p5.add_box(0.0, 0.06, 0.12, 0.16, 0.11, 0.06, mat="gunmetal")
    # Sculpted tactical jaw/chin plate + dark obsidian cowl skull
    p5.add_prism(0.0, 0.22, 0.02, 0.155, 0.185, 0.18, segments=8, scale_z=1.10, mat="bat_obsidian")
    p5.add_box(0.0, 0.145, 0.165, 0.15, 0.11, 0.10, taper_top=0.82, mat="titanium")          # armored tactical jaw/chin
    p5.add_box(0.0, 0.16, 0.215, 0.10, 0.022, 0.02, mat="gunmetal")                         # stern visor mouth line
    p5.add_prism(0.0, 0.36, 0.01, 0.20, 0.185, 0.18, segments=8, scale_z=1.10, mat="bat_obsidian")
    p5.add_prism(0.0, 0.49, -0.01, 0.175, 0.09, 0.13, segments=8, scale_z=1.06, mat="bat_obsidian")
    # Menacing furrowed Bat-cowl brow + fierce glowing WHITE-CYAN Detective Mode eye lenses!
    p5.add_box(-0.085, 0.34, 0.205, 0.13, 0.045, 0.075, tilt_x=-0.032, mat="bat_kevlar")
    p5.add_box(0.085, 0.34, 0.205, 0.13, 0.045, 0.075, tilt_x=0.032, mat="bat_kevlar")
    p5.add_box(0.0, 0.27, 0.215, 0.055, 0.12, 0.06, taper_top=0.72, mat="bat_obsidian")     # cowl nose bridge
    p5.add_box(-0.085, 0.295, 0.228, 0.105, 0.032, 0.036, tilt_x=-0.022, mat="emissive_white")
    p5.add_box(0.085, 0.295, 0.228, 0.105, 0.032, 0.036, tilt_x=0.022, mat="emissive_white")
    # ICONIC TALL SHARP POINTED BAT-EARS!
    for side in (-1.0, 1.0):
        p5.add_pyramid(side * 0.165, 0.62, -0.01, 0.075, 0.34, 0.12, mat="bat_obsidian")
        p5.add_box(side * 0.195, 0.46, 0.02, 0.03, 0.18, 0.07, mat="gunmetal")              # cowl cheek fin
    neck_y = 0.53 * math.cos(rig.torso_pitch) + ty
    neck_z = 0.53 * math.sin(rig.torso_pitch) + tz
    p5.transform_all(yaw=rig.torso_yaw + rig.head_yaw, pitch=rig.torso_pitch * 0.5 + rig.head_pitch, offset=(tx, neck_y, neck_z))

    return _assemble_blueprint(
        "batman_suit",
        "BATMAN TACTICAL ARMOR",
        "6 DARK KNIGHT PARTS • 5 POSES",
        "Modern full-body Batman Tactical Armor with obsidian cowl, Detective lenses, gold utility belt, and Bat-Wings",
        [p0, p1, p2, p3, p4, p5],
    )


def build_modern_house() -> HoloBlueprint:
    """5-Part Living Modern Luxury Villa (Pearl Concrete, Teak Wood, Turquoise Infinity Pool, Warm Glass & Trees)."""
    p1 = _PartMesh("foundation", "POOL DECK & GARDEN", accent="pearl")
    p1.add_box(0.0, -0.66, 0.0, 2.34, 0.10, 1.76, mat="gunmetal")
    p1.add_box(0.0, -0.58, 0.0, 2.26, 0.08, 1.68, mat="pearl")
    p1.add_box(-0.76, -0.52, 0.56, 0.64, 0.06, 0.50, mat="emerald")
    p1.add_box(-0.98, -0.45, -0.30, 0.22, 0.14, 0.86, mat="emerald")
    for tx, tz, th in ((-0.94, 0.66, 0.36), (1.02, -0.62, 0.42)):
        p1.add_prism(tx, -0.52 + th * 0.35, tz, 0.032, 0.024, th * 0.7, segments=6, mat="warm_wood")
        p1.add_pyramid(tx, -0.52 + th * 0.85, tz, 0.24, 0.26, 0.24, mat="emerald")
        p1.add_pyramid(tx, -0.52 + th * 1.15, tz, 0.17, 0.20, 0.17, mat="emerald")
    p1.add_box(0.56, -0.53, 0.38, 0.96, 0.05, 0.74, mat="warm_wood")
    p1.add_box(0.58, -0.50, 0.40, 0.82, 0.05, 0.58, mat="pool_water")
    p1.add_box(0.32, -0.48, 0.72, 0.26, 0.04, 0.11, mat="pearl")
    p1.add_box(-0.18, -0.52, 0.84, 0.68, 0.05, 0.24, mat="pearl")
    p1.add_box(-0.18, -0.555, 0.95, 0.64, 0.025, 0.03, mat="emissive_amber")
    p1.add_box(1.04, -0.44, 0.72, 0.05, 0.16, 0.05, mat="gunmetal")
    p1.add_box(1.04, -0.35, 0.72, 0.055, 0.05, 0.055, mat="emissive_amber")

    p2 = _PartMesh("ground_floor", "GROUND FLOOR SUITE", accent="pearl")
    p2.add_box(-0.22, -0.20, -0.10, 1.50, 0.68, 1.08, mat="pearl")
    p2.add_box(-0.22, 0.14, -0.10, 1.58, 0.06, 1.16, mat="gunmetal")
    p2.add_box(-0.22, 0.11, 0.45, 1.48, 0.03, 0.14, mat="warm_wood")
    p2.add_box(-0.26, -0.30, 0.455, 0.34, 0.46, 0.06, mat="warm_wood")
    p2.add_box(-0.26, -0.04, 0.48, 0.36, 0.03, 0.04, mat="emissive_amber")
    p2.add_box(0.24, -0.20, 0.455, 0.50, 0.44, 0.05, mat="glass_warm")
    p2.add_box(0.24, -0.20, 0.485, 0.035, 0.44, 0.03, mat="gunmetal")
    p2.add_box(-0.76, -0.20, 0.455, 0.34, 0.44, 0.05, mat="glass_warm")
    p2.add_box(-0.98, -0.20, -0.10, 0.04, 0.40, 0.66, mat="glass_warm")

    p3 = _PartMesh("pillars", "PILLARS & TERRACE", accent="warm_wood")
    for pz in (0.54, 0.05, -0.44):
        p3.add_prism(0.86, -0.20, pz, 0.052, 0.052, 0.68, segments=8, mat="gunmetal")
    for px in (0.52, 0.62, 0.72, 0.82):
        p3.add_box(px, 0.15, 0.05, 0.045, 0.045, 1.04, mat="warm_wood")
    p3.add_box(-0.68, 0.24, 0.18, 0.58, 0.14, 0.86, mat="glass")
    p3.add_box(-0.68, 0.32, 0.18, 0.60, 0.03, 0.88, mat="gunmetal")
    p3.add_box(-0.84, 0.22, 0.48, 0.24, 0.14, 0.22, mat="emerald")
    p3.add_box(0.16, 0.16, 0.66, 1.24, 0.045, 0.14, mat="warm_wood")

    p4 = _PartMesh("upper_floor", "UPPER CANTILEVER", accent="pearl")
    p4.add_box(0.22, 0.42, 0.06, 1.48, 0.54, 1.18, mat="pearl")
    p4.add_box(-0.52, 0.42, 0.06, 0.05, 0.52, 1.10, mat="warm_wood")
    p4.add_box(0.22, 0.42, 0.665, 1.08, 0.36, 0.045, mat="glass_warm")
    for mx in (-0.31, -0.06, 0.22, 0.50, 0.75):
        p4.add_box(mx, 0.42, 0.69, 0.035, 0.36, 0.03, mat="gunmetal")
    p4.add_box(0.97, 0.42, 0.06, 0.045, 0.34, 0.76, mat="glass_warm")
    p4.add_box(0.22, 0.16, 0.64, 1.38, 0.025, 0.04, mat="emissive_amber")

    p5 = _PartMesh("roof", "SLOPED ROOF & SOLAR", accent="gunmetal")
    p5.add_box(0.20, 0.76, 0.06, 1.84, 0.08, 1.48, tilt_x=0.10, mat="gunmetal")
    p5.add_box(0.20, 0.80, 0.06, 1.76, 0.04, 1.40, tilt_x=0.10, mat="pearl")
    p5.add_box(0.24, 0.87, 0.08, 0.66, 0.12, 0.52, taper_top=0.78, mat="glass")
    p5.add_box(0.24, 0.82, 0.08, 0.70, 0.035, 0.56, mat="gunmetal")
    p5.add_box(-0.34, 0.81, -0.22, 0.46, 0.045, 0.40, tilt_x=0.04, mat="solar")
    p5.add_box(-0.34, 0.835, -0.22, 0.48, 0.02, 0.02, mat="chrome")
    p5.add_box(-0.34, 0.80, 0.38, 0.34, 0.10, 0.24, mat="emerald")
    p5.add_box(0.20, 0.715, 0.78, 1.74, 0.025, 0.03, mat="emissive_amber")

    return _assemble_blueprint(
        "house",
        "MODERN CYBER VILLA",
        "5 ARCHITECTURAL LIVING BLOCKS",
        "Modern 2-story villa with pearl concrete, teak wood, turquoise infinity pool, warm glowing glass, and trees",
        [p1, p2, p3, p4, p5],
    )


def build_arc_reactor() -> HoloBlueprint:
    """4-Part Metallic & Glowing Plasma Arc Reactor."""
    p1 = _PartMesh("outer_ring", "TITANIUM CHASSIS RING", accent="gunmetal")
    p1.add_torus_segment(0, 0, 0, major_r=0.80, minor_r=0.145, major_seg=14, minor_seg=6, axis="z", mat="gunmetal")
    p1.add_torus_segment(0, 0, 0.06, major_r=0.66, minor_r=0.055, major_seg=14, minor_seg=5, axis="z", mat="titanium")
    p1.add_torus_segment(0, 0, 0.08, major_r=0.58, minor_r=0.030, major_seg=14, minor_seg=5, axis="z", mat="emissive_cyan")
    for i in range(4):
        ang = math.pi * 0.25 + i * math.pi * 0.5
        p1.add_box(math.cos(ang) * 0.94, math.sin(ang) * 0.94, 0.0, 0.14, 0.14, 0.22, mat="carbon")

    p2 = _PartMesh("coils", "COPPER INDUCTION COILS", accent="copper")
    for i in range(10):
        ang = (2.0 * math.pi * i) / 10.0
        cx, cy = math.cos(ang) * 0.80, math.sin(ang) * 0.80
        p2.add_box(cx, cy, 0.0, 0.15, 0.15, 0.38, mat="copper")
        p2.add_box(cx, cy, 0.20, 0.11, 0.11, 0.05, mat="gold_metal")
        p2.add_box(math.cos(ang) * 0.65, math.sin(ang) * 0.65, 0.12, 0.07, 0.07, 0.08, mat="carbon")

    p3 = _PartMesh("housing", "TRI-CORE HOUSING", accent="titanium")
    p3.add_prism(0, 0, -0.02, 0.48, 0.44, 0.18, segments=6, axis="z", mat="titanium")
    p3.add_prism(0, 0, 0.08, 0.40, 0.36, 0.08, segments=6, axis="z", mat="glass")
    for i in range(6):
        ang = (2.0 * math.pi * i) / 6.0
        p3.add_box(math.cos(ang) * 0.46, math.sin(ang) * 0.46, 0.09, 0.11, 0.06, 0.07, mat="chrome")
        p3.add_box(math.cos(ang) * 0.34, math.sin(ang) * 0.34, 0.14, 0.05, 0.05, 0.04, mat="emissive_cyan")

    p4 = _PartMesh("plasma_cell", "PLASMA FUSION CELL", accent="emissive_cyan")
    p4.add_torus_segment(0, 0, 0.08, major_r=0.26, minor_r=0.048, major_seg=12, minor_seg=5, axis="z", mat="emissive_cyan")
    p4.add_prism(0, 0, 0.06, 0.19, 0.16, 0.26, segments=10, axis="z", mat="emissive_white")
    p4.add_prism(0, 0, 0.20, 0.08, 0.06, 0.05, segments=6, axis="z", mat="gold_metal")

    return _assemble_blueprint(
        "reactor",
        "PLASMA ARC REACTOR",
        "4 HIGH-OUTPUT ENERGY UNITS",
        "Machined titanium reactor with copper induction coils, gold contacts, and living cyan plasma fusion core",
        [p1, p2, p3, p4],
    )


def build_stealth_drone() -> HoloBlueprint:
    """5-Part Next-Gen Stealth Cyber Fighter."""
    p1 = _PartMesh("fuselage", "STEALTH FUSELAGE", accent="stealth")
    p1.add_prism(0.0, 0.0, 0.0, 0.27, 0.22, 1.50, segments=6, axis="z", scale_z=0.52, mat="stealth")
    p1.add_box(0.0, 0.12, -0.08, 0.16, 0.07, 1.12, taper_top=0.70, mat="gunmetal")
    for side in (-1.0, 1.0):
        p1.add_box(side * 0.25, -0.02, 0.16, 0.15, 0.11, 0.74, taper_top=0.82, mat="titanium")
        p1.add_box(side * 0.26, -0.02, 0.54, 0.105, 0.065, 0.04, mat="emissive_cyan")

    p2 = _PartMesh("nose", "NOSE & GOLD CANOPY", accent="glass_gold")
    p2.add_prism(0.0, 0.0, 1.00, 0.22, 0.025, 0.62, segments=6, axis="z", scale_z=0.50, mat="stealth")
    p2.add_prism(0.0, 0.0, 1.28, 0.055, 0.014, 0.16, segments=6, axis="z", mat="titanium")
    p2.add_box(0.0, 0.14, 0.38, 0.24, 0.15, 0.60, taper_top=0.50, mat="glass_gold")
    p2.add_box(0.0, 0.19, 0.17, 0.16, 0.04, 0.16, mat="carbon")
    p2.add_box(0.0, 0.12, 0.60, 0.10, 0.04, 0.06, mat="emissive_cyan")

    p3 = _PartMesh("left_wing", "LEFT DELTA WING", accent="stealth")
    p3.add_wedge(
        [(-0.22, 0.04, 0.44), (-1.26, -0.02, -0.34), (-1.12, -0.02, -0.64), (-0.22, 0.04, -0.58)],
        [(-0.22, -0.04, 0.44), (-1.26, -0.06, -0.34), (-1.12, -0.06, -0.64), (-0.22, -0.04, -0.58)],
        mat="stealth",
    )
    p3.add_box(-0.70, 0.02, -0.04, 0.76, 0.04, 0.09, mat="titanium")
    p3.add_prism(-0.66, -0.09, -0.22, 0.034, 0.024, 0.54, segments=6, axis="z", mat="titanium")
    p3.add_prism(-0.66, -0.09, 0.07, 0.024, 0.008, 0.10, segments=6, axis="z", mat="emissive_crimson")
    p3.add_box(-1.20, -0.02, -0.46, 0.075, 0.042, 0.15, mat="emissive_crimson")

    p4 = _PartMesh("right_wing", "RIGHT DELTA WING", accent="stealth")
    p4.add_wedge(
        [(0.22, 0.04, 0.44), (0.22, 0.04, -0.58), (1.12, -0.02, -0.64), (1.26, -0.02, -0.34)],
        [(0.22, -0.04, 0.44), (0.22, -0.04, -0.58), (1.12, -0.06, -0.64), (1.26, -0.06, -0.34)],
        mat="stealth",
    )
    p4.add_box(0.70, 0.02, -0.04, 0.76, 0.04, 0.09, mat="titanium")
    p4.add_prism(0.66, -0.09, -0.22, 0.034, 0.024, 0.54, segments=6, axis="z", mat="titanium")
    p4.add_prism(0.66, -0.09, 0.07, 0.024, 0.008, 0.10, segments=6, axis="z", mat="emissive_crimson")
    p4.add_box(1.20, -0.02, -0.46, 0.075, 0.042, 0.15, mat="emissive_emerald")

    p5 = _PartMesh("thrusters", "V-TAIL & AFTERBURNERS", accent="emissive_amber")
    for side in (-1.0, 1.0):
        tx = side * 0.155
        p5.add_prism(tx, 0.0, -0.82, 0.11, 0.092, 0.30, segments=8, axis="z", mat="gunmetal")
        p5.add_prism(tx, 0.0, -1.02, 0.092, 0.060, 0.18, segments=8, axis="z", mat="emissive_amber")
        p5.add_prism(tx, 0.0, -1.20, 0.062, 0.012, 0.28, segments=8, axis="z", mat="emissive_cyan")
        p5.add_box(side * 0.31, 0.24, -0.78, 0.055, 0.40, 0.36, taper_top=0.70, tilt_x=-side * 0.09, mat="stealth")
        p5.add_box(side * 0.32, 0.38, -0.82, 0.062, 0.075, 0.24, mat="titanium")

    return _assemble_blueprint(
        "drone",
        "STEALTH CYBER JET",
        "5 AEROSPACE FIGHTER SECTIONS",
        "Stealth slate delta-wing fighter with gold canopy, wingtip nav lights, missiles, and twin plasma afterburners",
        [p1, p2, p3, p4, p5],
    )


def build_cyber_car() -> HoloBlueprint:
    """5-Part Razor-Low Exotic Cyber Hypercar."""
    p1 = _PartMesh("chassis", "HYPERCAR BODYWORK", accent="hyper_crimson")
    p1.add_box(0.0, -0.10, -0.04, 1.00, 0.20, 2.06, taper_top=0.92, mat="hyper_crimson")
    p1.add_wedge(
        [(-0.46, -0.19, 0.46), (-0.46, 0.01, 0.46), (-0.44, -0.07, 1.12), (-0.46, -0.19, 1.12)],
        [(0.46, -0.19, 0.46), (0.46, 0.01, 0.46), (0.44, -0.07, 1.12), (0.46, -0.19, 1.12)],
        mat="hyper_crimson",
    )
    p1.add_box(0.0, -0.21, 1.08, 1.02, 0.045, 0.22, mat="carbon")
    p1.add_box(0.0, -0.20, -0.02, 1.06, 0.055, 1.54, mat="carbon")
    p1.add_box(-0.54, -0.18, -0.02, 0.025, 0.03, 1.16, mat="emissive_cyan")
    p1.add_box(0.54, -0.18, -0.02, 0.025, 0.03, 1.16, mat="emissive_cyan")
    p1.add_box(0.0, -0.18, -1.06, 0.98, 0.10, 0.16, mat="carbon")
    p1.add_box(-0.34, -0.07, 1.12, 0.24, 0.042, 0.045, mat="emissive_white")
    p1.add_box(0.34, -0.07, 1.12, 0.24, 0.042, 0.045, mat="emissive_white")
    p1.add_box(0.0, -0.03, -1.08, 0.90, 0.052, 0.04, mat="emissive_crimson")
    for ex in (-0.22, -0.12, 0.12, 0.22):
        p1.add_prism(ex, -0.16, -1.12, 0.035, 0.035, 0.09, segments=6, axis="z", mat="chrome")

    p2 = _PartMesh("cabin", "SMOKED GLASS CANOPY", accent="glass_dark")
    p2.add_box(0.0, 0.11, -0.08, 0.78, 0.24, 1.08, taper_top=0.62, tilt_z=-0.04, mat="glass_dark")
    p2.add_box(0.0, 0.23, -0.14, 0.46, 0.038, 0.62, mat="carbon")
    p2.add_box(0.0, 0.09, -0.74, 0.68, 0.095, 0.42, taper_top=0.78, mat="gunmetal")
    p2.add_box(0.0, 0.07, 0.30, 0.38, 0.045, 0.07, mat="emissive_cyan")

    def _build_axle(part_id: str, title: str, z_pos: float, radius: float, width: float) -> _PartMesh:
        pw = _PartMesh(part_id, title, accent="gold_metal")
        for side in (-1.0, 1.0):
            wx = side * 0.51
            pw.add_prism(wx, -0.21, z_pos, radius, radius, width, segments=10, axis="x", mat="tire")
            pw.add_prism(wx + side * 0.015, -0.21, z_pos, radius * 0.65, radius * 0.65, width * 0.96, segments=8, axis="x", mat="gold_metal")
            pw.add_prism(wx + side * 0.025, -0.21, z_pos, radius * 0.25, radius * 0.25, width * 0.98, segments=6, axis="x", mat="chrome")
            pw.add_box(wx + side * 0.02, -0.15, z_pos - 0.055, width * 0.55, 0.085, 0.085, mat="emissive_crimson")
        return pw

    p3 = _build_axle("front_wheels", "FRONT ALLOY WHEELS", 0.66, 0.20, 0.16)
    p4 = _build_axle("rear_wheels", "REAR ALLOY WHEELS", -0.64, 0.22, 0.20)

    p5 = _PartMesh("spoiler", "CARBON AERO GT WING", accent="carbon")
    p5.add_box(0.0, 0.22, -0.99, 1.12, 0.045, 0.22, mat="carbon")
    p5.add_box(-0.57, 0.21, -0.99, 0.04, 0.14, 0.26, mat="hyper_crimson")
    p5.add_box(0.57, 0.21, -0.99, 0.04, 0.14, 0.26, mat="hyper_crimson")
    p5.add_box(-0.32, 0.10, -0.95, 0.045, 0.21, 0.12, mat="titanium")
    p5.add_box(0.32, 0.10, -0.95, 0.045, 0.21, 0.12, mat="titanium")
    p5.add_box(0.0, -0.19, -1.14, 0.085, 0.05, 0.03, mat="emissive_crimson")

    return _assemble_blueprint(
        "car",
        "CYBER INTERCEPTOR",
        "5 EXOTIC HYPERCAR MODULES",
        "Razor-low metallic crimson hypercar with carbon aero, smoked glass canopy, gold alloy rims, and LED light blades",
        [p1, p2, p3, p4, p5],
    )


PRESET_BUILDERS = {
    "ultron_suit": build_ultron_suit,
    "batman_suit": build_batman_suit,
    "house": build_modern_house,
    "reactor": build_arc_reactor,
    "drone": build_stealth_drone,
    "car": build_cyber_car,
}


def get_preset_blueprint(key: str, pose: str = "neutral", flight_mode: str = "none") -> HoloBlueprint:
    norm = (key or "").lower().strip()
    if norm == "ultron_suit":
        return build_ultron_suit(pose=pose, flight_mode=flight_mode)
    if norm == "batman_suit":
        return build_batman_suit(pose=pose, flight_mode=flight_mode)
    builder = PRESET_BUILDERS.get(norm, build_modern_house)
    return builder()


def create_free_block_part(block_index: int, shape: str = "box", pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> HoloPart:
    """Create a standalone grabbable 3D building block the user can add freely to any design."""
    mat_cycle = ("titanium", "emissive_cyan", "gold_metal", "hyper_crimson", "chrome")
    mat = mat_cycle[(block_index - 1) % len(mat_cycle)]
    pm = _PartMesh(f"free_{block_index}", f"HOLO BLOCK #{block_index}", accent=mat)
    x, y, z = pos
    if shape == "cylinder":
        pm.add_prism(x, y, z, 0.16, 0.16, 0.34, segments=10, mat=mat)
    elif shape == "pyramid":
        pm.add_pyramid(x, y, z, 0.32, 0.34, 0.32, mat=mat)
    else:
        pm.add_box(x, y, z, 0.32, 0.26, 0.32, mat=mat)
    v = np.array(pm._verts, dtype=np.float32)  # noqa: SLF001
    return HoloPart(
        part_id=pm.part_id,
        name=pm.name,
        vertices=v,
        faces=list(pm._faces),  # noqa: SLF001
        edges=sorted(pm._edges),  # noqa: SLF001
        accent=mat,
        face_materials=list(pm._face_mats),  # noqa: SLF001
        center=v.mean(axis=0).astype(np.float32),
        layer=0.5,
    )


def generate_custom_blueprint_via_ollama(prompt: str, router: LLMRouter) -> HoloBlueprint:
    """Ask local Ollama to compose ANY custom 3D object into 4-6 multi-material modular grabbable parts."""
    clean_prompt = (prompt or "futuristic structure").strip()
    sys_msg = (
        "You are a 3D modular CAD designer. Split the requested 3D object into 4 to 6 named modular blocks "
        "in [-1, 1] space (y is vertical up). Return ONLY JSON:\n"
        '{"title":"SHORT TITLE","parts":[{"name":"PART NAME","shape":"box|cylinder|pyramid|ring",'
        '"pos":[x,y,z],"size":[sx,sy,sz],"color":"titanium|gunmetal|chrome|gold_metal|hyper_crimson|emissive_cyan|emissive_crimson|pearl|warm_wood|emerald|glass"}]}\n'
        "No markdown, no explanation."
    )
    try:
        resp = router._session.post(  # noqa: SLF001
            f"{router.base_url}/api/chat",
            json={
                "model": router.active_model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"Design modular 3D components for: {clean_prompt}"},
                ],
                "stream": False,
                "format": "json",
                "keep_alive": router.keep_alive,
                "options": {"temperature": 0.25, "num_ctx": 1536, "num_predict": 420},
            },
            timeout=20.0,
        )
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "")
        parsed = extract_json_object(raw)
        if parsed and isinstance(parsed.get("parts"), list) and parsed["parts"]:
            return _compile_ai_parts(parsed, clean_prompt)
    except Exception as exc:
        logger.warning("Custom AI blueprint fell back to procedural: %s", exc)

    p1 = _PartMesh("base", "BASE PLINTH", "gunmetal")
    p1.add_box(0, -0.55, 0, 1.3, 0.26, 1.3, mat="gunmetal")
    p2 = _PartMesh("body", "CENTRAL CORE", "titanium")
    p2.add_prism(0, -0.05, 0, 0.45, 0.38, 0.72, segments=8, mat="titanium")
    p3 = _PartMesh("ring", "ENERGY RING", "emissive_cyan")
    p3.add_torus_segment(0, 0.05, 0, 0.72, 0.09, major_seg=14, minor_seg=6, axis="y", mat="emissive_cyan")
    p4 = _PartMesh("spire", "TOP SPIRE", "gold_metal")
    p4.add_pyramid(0, 0.58, 0, 0.62, 0.62, 0.62, mat="gold_metal")
    return _assemble_blueprint("custom", clean_prompt[:24].upper(), "4 MODULAR CUSTOM BLOCKS", clean_prompt, [p1, p2, p3, p4])


def _compile_ai_parts(spec: dict[str, Any], fallback_title: str) -> HoloBlueprint:
    title = str(spec.get("title") or fallback_title).strip()[:26].upper()
    raw_parts = spec.get("parts", [])[:7]
    builders: list[_PartMesh] = []
    accents = ("titanium", "emissive_cyan", "gunmetal", "gold_metal", "chrome", "emissive_crimson")

    for idx, item in enumerate(raw_parts):
        if not isinstance(item, dict):
            continue
        shape = str(item.get("shape", "box")).lower().strip()
        name = str(item.get("name") or f"MODULE {idx + 1}").strip()[:20].upper()
        pos = item.get("pos", [0, 0, 0])
        size = item.get("size", [0.5, 0.5, 0.5])
        accent = str(item.get("color", accents[idx % len(accents)])).lower()
        if accent not in MATERIAL_MTL_SPECS:
            accent = accents[idx % len(accents)]
        if not (isinstance(pos, list) and len(pos) >= 3 and isinstance(size, list) and len(size) >= 3):
            continue
        try:
            px, py, pz = [float(np.clip(float(v), -1.5, 1.5)) for v in pos[:3]]
            sx, sy, sz = [float(np.clip(abs(float(v)), 0.10, 2.0)) for v in size[:3]]
        except (ValueError, TypeError):
            continue

        pm = _PartMesh(f"ai_part_{idx}", name, accent=accent)
        if shape == "cylinder":
            pm.add_prism(px, py, pz, (sx + sz) * 0.25, (sx + sz) * 0.25, sy, segments=10, mat=accent)
        elif shape in ("pyramid", "cone"):
            pm.add_pyramid(px, py, pz, sx, sy, sz, mat=accent)
        elif shape == "ring":
            pm.add_torus_segment(px, py, pz, max(0.18, (sx + sz) * 0.25), max(0.05, sy * 0.2), axis="y", mat=accent)
        else:
            pm.add_box(px, py, pz, sx, sy, sz, mat=accent)
        builders.append(pm)

    if not builders:
        return build_modern_house()
    return _assemble_blueprint("custom", title, f"{len(builders)} AI-DESIGNED MODULAR BLOCKS", fallback_title, builders)


def export_parts_to_3d_files(
    title: str,
    parts: list[HoloPart],
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Export assembled 3D Holo-Desk parts to Wavefront .OBJ + .MTL (full materials for Blender) and .STL."""
    out_root = (output_dir or (PROJECT_ROOT / "exports")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    slug = re.sub(r"[^a-z0-9]+", "_", (title or "ultron_3d").lower()).strip("_")[:36] or "ultron_3d"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    obj_path = out_root / f"{slug}_{stamp}.obj"
    mtl_path = obj_path.with_suffix(".mtl")
    stl_path = out_root / f"{slug}_{stamp}.stl"

    used_materials: set[str] = set()
    obj_lines: list[str] = [
        f"# ULTRON 3D Holo-Desk Export: {title}",
        f"# Generated {stamp}",
        f"mtllib {mtl_path.name}",
    ]
    v_offset = 1
    stl_lines: list[str] = [f"solid {slug}"]

    for part in parts:
        safe_group = re.sub(r"[^A-Za-z0-9_]+", "_", part.name).strip("_") or "part"
        obj_lines.append(f"o {safe_group}")
        verts = part.vertices
        for vx, vy, vz in verts:
            obj_lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")

        mats = part.face_materials if len(part.face_materials) == len(part.faces) else [part.accent] * len(part.faces)
        last_mat = ""

        for face, mat in zip(part.faces, mats):
            if len(face) < 3:
                continue
            mat_name = mat if mat in MATERIAL_MTL_SPECS else "titanium"
            used_materials.add(mat_name)
            if mat_name != last_mat:
                obj_lines.append(f"usemtl {mat_name}")
                last_mat = mat_name

            face_indices = " ".join(str(idx + v_offset) for idx in face)
            obj_lines.append(f"f {face_indices}")

            v0 = verts[face[0]]
            for k in range(1, len(face) - 1):
                v1 = verts[face[k]]
                v2 = verts[face[k + 1]]
                n = np.cross(v1 - v0, v2 - v0)
                n_len = float(np.linalg.norm(n))
                if n_len > 1e-7:
                    n = n / n_len
                else:
                    n = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                stl_lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
                stl_lines.append("    outer loop")
                stl_lines.append(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}")
                stl_lines.append(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}")
                stl_lines.append(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}")
                stl_lines.append("    endloop")
                stl_lines.append("  endfacet")

        v_offset += len(verts)

    stl_lines.append(f"endsolid {slug}")

    mtl_lines: list[str] = [f"# ULTRON 3D Materials for {title}"]
    for mat_name in sorted(used_materials):
        kd, ks, ke, opacity = MATERIAL_MTL_SPECS.get(mat_name, MATERIAL_MTL_SPECS["titanium"])
        mtl_lines.extend(
            [
                f"newmtl {mat_name}",
                f"Ka {kd[0] * 0.25:.3f} {kd[1] * 0.25:.3f} {kd[2] * 0.25:.3f}",
                f"Kd {kd[0]:.3f} {kd[1]:.3f} {kd[2]:.3f}",
                f"Ks {ks[0]:.3f} {ks[1]:.3f} {ks[2]:.3f}",
                f"Ke {ke[0]:.3f} {ke[1]:.3f} {ke[2]:.3f}",
                "Ns 120.0",
                f"d {opacity:.2f}",
                "illum 2",
                "",
            ]
        )

    mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")
    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    stl_path.write_text("\n".join(stl_lines) + "\n", encoding="utf-8")
    logger.info("Exported 3D model to %s (+ %s) and %s", obj_path, mtl_path.name, stl_path)
    return obj_path, stl_path
