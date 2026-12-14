"""Celestial 3D Moonlight Halo, Orbital Rings & Waltzing Couple (dark theme, 60 FPS)."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
from PIL import Image

# -------- SETTINGS --------
SILHOUETTE = Path(__file__).resolve().parent / "couple_silhouette.png"
W, H = 1080, 1060
BG = (4, 3, 12)
FPS = 60
TRACE_SEC = 4.6
FILL_START = 3.4
# --------------------------

THEMES = [
    {
        "name": "Moonlit Rose",
        "fill_top": (255, 178, 226),
        "fill_mid": (205, 152, 255),
        "fill_bot": (130, 225, 255),
        "halo": (255, 165, 222),
        "ring1": (255, 115, 200),
        "ring2": (110, 225, 255),
        "spark": (255, 236, 210),
        "petal": (255, 155, 205),
    },
    {
        "name": "Celestial Cyan",
        "fill_top": (165, 245, 255),
        "fill_mid": (150, 162, 255),
        "fill_bot": (255, 145, 225),
        "halo": (145, 232, 255),
        "ring1": (75, 230, 255),
        "ring2": (195, 120, 255),
        "spark": (235, 252, 255),
        "petal": (165, 215, 255),
    },
    {
        "name": "Golden Starlight",
        "fill_top": (255, 232, 185),
        "fill_mid": (255, 152, 195),
        "fill_bot": (190, 125, 250),
        "halo": (255, 220, 160),
        "ring1": (255, 190, 125),
        "ring2": (255, 115, 185),
        "spark": (255, 245, 215),
        "petal": (255, 185, 175),
    },
]


@dataclass
class DanceAssets:
    couple_ox: int
    couple_oy: int
    couple_w: int
    couple_h: int
    floor_y: int
    grad_fills: list[pygame.Surface]
    contour_xy: np.ndarray
    halo_ang: np.ndarray
    halo_rad: np.ndarray
    halo_phase: np.ndarray
    orb_rad: np.ndarray
    orb_ang: np.ndarray
    orb_band: np.ndarray
    orb_phase: np.ndarray
    petals: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    fireflies: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    stars: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _build_couple_surfaces(path: Path) -> tuple[int, int, int, int, int, list[pygame.Surface], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing couple silhouette: {path}")

    img = Image.open(path).convert("L")
    arr0 = np.asarray(img, dtype=np.uint8)
    ys, xs = np.where(arr0 > 80)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = img.crop((x0, y0, x1, y1))

    target_h = 470
    target_w = max(80, int(round(cropped.width * (target_h / cropped.height))))
    resized = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    g = np.asarray(resized, dtype=np.float32) / 255.0

    alpha = np.clip((g - 0.12) / 0.72, 0.0, 1.0)
    solid = g > 0.45
    eroded = (
        np.roll(solid, 1, axis=0) & np.roll(solid, -1, axis=0)
        & np.roll(solid, 1, axis=1) & np.roll(solid, -1, axis=1)
    )
    eroded[0, :] = False
    eroded[-1, :] = False
    eroded[:, 0] = False
    eroded[:, -1] = False

    near_solid = (
        np.roll(solid, 2, axis=0) | np.roll(solid, -2, axis=0)
        | np.roll(solid, 2, axis=1) | np.roll(solid, -2, axis=1)
    )
    inner_lines = (~solid) & near_solid & (g < 0.35)
    contour_mask = (solid & ~eroded) | inner_lines

    cy_pts, cx_pts = np.where(contour_mask)
    ccx, ccy = target_w * 0.5, target_h * 0.48
    ang = np.arctan2(cy_pts - ccy, cx_pts - ccx)
    order = np.argsort(ang + 0.35 * (cy_pts / max(1, target_h)))
    ox = (W - target_w) // 2
    oy = 290
    floor_y = oy + target_h - 6
    contour_xy = np.stack([ox + cx_pts[order], oy + cy_pts[order]], axis=1).astype(np.int32)

    y_grad = np.linspace(0.0, 1.0, target_h, dtype=np.float32)[:, None]
    grad_fills: list[pygame.Surface] = []
    rim_mask = contour_mask[:, :, None]
    rim_alpha = np.maximum(alpha, contour_mask.astype(np.float32) * 0.92)
    for th in THEMES:
        c_top = np.array(th["fill_top"], dtype=np.float32)
        c_mid = np.array(th["fill_mid"], dtype=np.float32)
        c_bot = np.array(th["fill_bot"], dtype=np.float32)
        rim_rgb = np.array(th["spark"], dtype=np.float32)
        rgb = np.where(
            y_grad[:, :, None] < 0.5,
            c_top * (1.0 - 2.0 * y_grad[:, :, None]) + c_mid * (2.0 * y_grad[:, :, None]),
            c_mid * (2.0 - 2.0 * y_grad[:, :, None]) + c_bot * (2.0 * y_grad[:, :, None] - 1.0),
        )
        shaded_rgb = rgb * (0.35 + 0.65 * g[:, :, None])
        final_rgb = np.where(rim_mask, 0.45 * shaded_rgb + 0.72 * rim_rgb[None, None, :], shaded_rgb)
        rgba = np.zeros((target_h, target_w, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(final_rgb, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(rim_alpha * 255.0, 0, 255).astype(np.uint8)
        grad_fills.append(pygame.image.frombuffer(rgba.tobytes(), (target_w, target_h), "RGBA"))

    return ox, oy, target_w, target_h, floor_y, grad_fills, contour_xy


def build_dance_assets(seed: int = 37) -> DanceAssets:
    """Build waltz couple surfaces, celestial moonlight halo, 3D rings, petals & fireflies."""
    rng = np.random.default_rng(seed)
    ox, oy, cw, ch, floor_y, grad_fills, contour_xy = _build_couple_surfaces(SILHOUETTE)

    # Celestial Eclipse Halo particles (2,200 stardust points around glowing moonlit portal)
    n_halo = 2200
    halo_ang = rng.uniform(0.0, 2.0 * math.pi, n_halo).astype(np.float32)
    halo_rad = (252.0 + rng.normal(0.0, 17.0, n_halo) * rng.uniform(0.4, 1.8, n_halo)).astype(np.float32)
    halo_rad = np.clip(halo_rad, 212.0, 350.0)
    halo_phase = rng.uniform(0.0, 2.0 * math.pi, n_halo).astype(np.float32)

    # Twin tilted 3D orbital stardust rings (1,900 points)
    n_orb = 1900
    orb_band = rng.integers(0, 2, n_orb, dtype=np.int32)
    orb_rad = rng.uniform(1.42, 1.88, n_orb).astype(np.float32)
    orb_ang = rng.uniform(0.0, 2.0 * math.pi, n_orb).astype(np.float32)
    orb_phase = rng.uniform(0.0, 2.0 * math.pi, n_orb).astype(np.float32)

    # Drifting 3D glowing petals (30) & golden fireflies (58)
    petals = (
        rng.uniform(80, W - 80, 30).astype(np.float32),
        rng.uniform(180, floor_y + 40, 30).astype(np.float32),
        rng.uniform(24.0, 52.0, 30).astype(np.float32),
        rng.uniform(6.0, 12.0, 30).astype(np.float32),
        rng.uniform(0.0, 2.0 * math.pi, 30).astype(np.float32),
    )
    fireflies = (
        rng.uniform(110, W - 110, 58).astype(np.float32),
        rng.uniform(240, floor_y + 90, 58).astype(np.float32),
        rng.uniform(16.0, 42.0, 58).astype(np.float32),
        rng.uniform(0.55, 1.0, 58).astype(np.float32),
        rng.uniform(0.0, 2.0 * math.pi, 58).astype(np.float32),
    )
    stars = (
        rng.integers(2, W - 2, 185),
        rng.integers(2, floor_y - 10, 185),
        rng.uniform(0.35, 1.0, 185).astype(np.float32),
        rng.uniform(0.0, 2.0 * math.pi, 185).astype(np.float32),
    )

    return DanceAssets(
        couple_ox=ox,
        couple_oy=oy,
        couple_w=cw,
        couple_h=ch,
        floor_y=floor_y,
        grad_fills=grad_fills,
        contour_xy=contour_xy,
        halo_ang=halo_ang,
        halo_rad=halo_rad,
        halo_phase=halo_phase,
        orb_rad=orb_rad,
        orb_ang=orb_ang,
        orb_band=orb_band,
        orb_phase=orb_phase,
        petals=petals,
        fireflies=fireflies,
        stars=stars,
    )


def _project_orbit(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scale_px: float = 235.0,
    cy_screen: float = 525.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam_z, focal = 5.2, 4.6
    persp = focal / np.maximum(1.2, cam_z - z)
    sx = np.rint(W * 0.5 + x * scale_px * persp).astype(np.int32)
    sy = np.rint(cy_screen - y * scale_px * persp).astype(np.int32)
    return sx, sy, z


def draw_dance_frame(
    screen: pygame.Surface,
    assets: DanceAssets,
    theme_idx: int,
    t: float,
) -> None:
    """Render Celestial Moonlight Halo, 3D Orbital Rings, Mirror Floor & Waltzing Couple."""
    theme = THEMES[theme_idx]
    screen.fill(BG)
    floor_y = assets.floor_y

    # 1. Cosmic starfield + shooting star
    sx, sy, sb, sp = assets.stars
    star_buf = np.zeros((W, H, 3), dtype=np.uint8)
    tw = 0.42 + 0.58 * np.sin(t * 2.2 + sp)
    star_buf[sx, sy] = np.clip((sb * tw)[:, None] * np.array([[220.0, 220.0, 255.0]]), 0, 255).astype(np.uint8)
    screen.blit(pygame.surfarray.make_surface(star_buf), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    shoot_t = t % 5.2
    if 0.5 <= shoot_t <= 1.25:
        u = (shoot_t - 0.5) / 0.75
        x0, y0 = int(120 + u * 820), int(110 + u * 185)
        pygame.draw.line(screen, (255, 228, 244), (x0 - 70, y0 - 16), (x0, y0), 2)
        pygame.draw.circle(screen, (255, 252, 255), (x0, y0), 3)

    back_buf = np.zeros((W, H, 3), dtype=np.uint8)
    front_buf = np.zeros((W, H, 3), dtype=np.uint8)

    # 2. Celestial Moonlight Halo Portal behind the couple
    halo_p = min(1.0, max(0.0, t / 3.0))
    hu = 1.0 - (1.0 - halo_p) ** 2.0
    halo_cx, halo_cy = W * 0.5, 495.0
    if hu > 0.02:
        h_ang = assets.halo_ang + t * 0.14
        h_rad = assets.halo_rad * (0.75 + 0.25 * hu)
        hx = np.rint(halo_cx + h_rad * np.cos(h_ang)).astype(np.int32)
        hy = np.rint(halo_cy + h_rad * np.sin(h_ang)).astype(np.int32)
        hval = (hx >= 1) & (hx < W - 1) & (hy >= 1) & (hy < floor_y + 12)
        dist_rim = np.exp(-(((assets.halo_rad - 252.0) / 20.0) ** 2))
        h_tw = (0.42 + 0.58 * dist_rim) * (0.74 + 0.26 * np.sin(t * 2.8 + assets.halo_phase)) * hu
        h_col = np.clip(h_tw[:, None] * np.array(theme["halo"], dtype=np.float32)[None, :], 0, 255).astype(np.uint8)[hval]
        back_buf[hx[hval], hy[hval]] = np.maximum(back_buf[hx[hval], hy[hval]], h_col)

    # 3. Twin Tilted 3D Stardust Orbital Rings (front/back layered!)
    orb_p = min(1.0, max(0.0, (t - 0.8) / 2.8))
    ou = 1.0 - (1.0 - orb_p) ** 2.0
    if ou > 0.02:
        ang = assets.orb_ang + np.where(assets.orb_band == 0, t * 0.42, -t * 0.36)
        rad = assets.orb_rad * ou
        ox3 = rad * np.cos(ang)
        oz3 = rad * np.sin(ang)
        oy3 = np.zeros_like(ox3)

        # Two complementary diagonal orbital tilts
        pitch = np.where(assets.orb_band == 0, 1.12, 1.18)
        roll = np.where(assets.orb_band == 0, -0.42, 0.44)
        cp, sp_t = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)

        yp = oy3 * cp - oz3 * sp_t
        zp = oy3 * sp_t + oz3 * cp
        xf = ox3 * cr - yp * sr
        yf = ox3 * sr + yp * cr

        rsx, rsy, rz2 = _project_orbit(xf, yf, zp, scale_px=235.0, cy_screen=525.0)
        rval = (rsx >= 1) & (rsx < W - 1) & (rsy >= 1) & (rsy < H - 1)
        c1 = np.array(theme["ring1"], dtype=np.float32)
        c2 = np.array(theme["ring2"], dtype=np.float32)
        rc_base = np.where(assets.orb_band[:, None] == 0, c1, c2)
        depth_s = np.clip(0.58 + 0.50 * ((rz2 + 1.8) / 3.6), 0.35, 1.15) * ou
        r_tw = (0.85 + 0.30 * np.sin(t * 3.4 + assets.orb_phase)) * depth_s
        rc_u8 = np.clip(rc_base * r_tw[:, None], 0, 255).astype(np.uint8)

        rb = rval & (rz2 < 0)
        rf = rval & (rz2 >= 0)
        back_buf[rsx[rb], rsy[rb]] = np.maximum(back_buf[rsx[rb], rsy[rb]], rc_u8[rb])
        front_buf[rsx[rf], rsy[rf]] = np.maximum(front_buf[rsx[rf], rsy[rf]], rc_u8[rf])

    # 4. Expanding Glowing Mirror-Floor Water Ripples below feet
    rip_col = np.array(theme["ring2"], dtype=np.float32)
    for k in range(4):
        cyc = (t * 0.32 + k * 0.25) % 1.0
        rx_r = 95.0 + cyc * 310.0
        ry_r = rx_r * 0.20
        fade = ((1.0 - cyc) ** 1.6) * min(1.0, t / 2.0)
        a_r = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
        px_r = np.rint(W * 0.5 + rx_r * np.cos(a_r)).astype(np.int32)
        py_r = np.rint(floor_y + 10 + ry_r * np.sin(a_r)).astype(np.int32)
        val_r = (px_r >= 1) & (px_r < W - 1) & (py_r >= floor_y - 40) & (py_r < H - 1)
        rc_r = np.clip(rip_col * (0.72 * fade), 0, 255).astype(np.uint8)
        back_buf[px_r[val_r], py_r[val_r]] = np.maximum(back_buf[px_r[val_r], py_r[val_r]], rc_r)

    # Render BACK halo + rings + floor ripples behind the dancing couple
    back_surf = pygame.surfarray.make_surface(back_buf)
    # Crisp glowing eclipse rim circle behind them
    if hu > 0.05:
        halo_ring_col = tuple(int(c * 0.72 * hu) for c in theme["halo"])
        pygame.draw.circle(back_surf, halo_ring_col, (int(halo_cx), int(halo_cy)), int(252 * (0.75 + 0.25 * hu)), 2)

    back_med = pygame.transform.smoothscale(pygame.transform.smoothscale(back_surf, (W // 4, H // 4)), (W, H))
    back_wide = pygame.transform.smoothscale(pygame.transform.smoothscale(back_surf, (W // 10, H // 10)), (W, H))
    screen.blit(back_wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(back_med, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(back_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    # 5. Couple 360-degree 3D Waltz Spin + Rippled Liquid Mirror Reflection below feet
    spin_t = max(0.0, t - 4.8)
    spin_ang = 1.05 * spin_t * min(1.0, spin_t / 1.6)
    cos_a = math.cos(spin_ang)
    sin_a = math.sin(spin_ang)
    dance_ramp = min(1.0, spin_t / 1.4) if t > 4.8 else 0.0

    sway_deg = 3.0 * sin_a * dance_ramp
    bob_px = int(round(-10.0 * abs(math.sin(t * 2.4)) * dance_ramp))
    orbit_x = int(round(52.0 * sin_a * dance_ramp))
    fill_p = min(1.0, max(0.0, (t - FILL_START) / 2.2))

    if fill_p > 0.02:
        base_grad = assets.grad_fills[theme_idx]
        if cos_a < 0.0:
            base_grad = pygame.transform.flip(base_grad, True, False)
        depth_s = 1.0 + 0.065 * cos_a * dance_ramp
        proj_w = max(2, int(round(assets.couple_w * max(0.16, abs(cos_a)) * depth_s)))
        proj_h = max(2, int(round(assets.couple_h * depth_s)))
        persp = pygame.transform.smoothscale(base_grad, (proj_w, proj_h))
        rot = pygame.transform.rotozoom(persp, sway_deg, 1.0)
        rot.set_alpha(int(245 * (fill_p * fill_p * (3.0 - 2.0 * fill_p))))

        rx = assets.couple_ox + orbit_x + (assets.couple_w - rot.get_width()) // 2
        ry = assets.couple_oy + (assets.couple_h - rot.get_height()) // 2 + bob_px
        screen.blit(rot, (rx, ry))

        # Rippled mirror-floor reflection below floor_y synced to spinning couple
        refl_src = pygame.transform.flip(rot, False, True)
        refl_h = min(210, H - floor_y - 12, refl_src.get_height())
        if refl_h > 8:
            refl_y0 = floor_y + 4 - bob_px // 2
            for row in range(0, refl_h, 2):
                fade_row = max(0.0, 0.34 * (1.0 - row / refl_h) ** 1.45) * fill_p
                if fade_row <= 0.01:
                    continue
                shift = int(round(6.5 * math.sin(row * 0.14 - t * 4.2)))
                strip = refl_src.subsurface((0, row, refl_src.get_width(), min(2, refl_src.get_height() - row)))
                strip.set_alpha(int(255 * fade_row))
                screen.blit(strip, (rx + shift, refl_y0 + row))

    # 6. Couple Neon Contour Laser Trace (fades smoothly before 3D spin starts)
    trace_p = min(1.0, max(0.0, t / TRACE_SEC))
    rim_fade = max(0.0, 1.0 - max(0.0, (t - 4.0) / 1.2))
    n_pts = len(assets.contour_xy)
    heads = 6
    per_head = (n_pts + heads - 1) // heads
    drawn_count = int(trace_p * per_head)

    c_buf = np.zeros((W, H, 3), dtype=np.uint8)
    edge_col = np.array(theme["fill_top"], dtype=np.uint8)
    spark_col = np.array(theme["spark"], dtype=np.uint8)
    if drawn_count > 0 and rim_fade > 0.01:
        for h_i in range(heads):
            s_idx = h_i * per_head
            e_idx = min(n_pts, s_idx + drawn_count)
            if e_idx <= s_idx:
                continue
            pts_seg = assets.contour_xy[s_idx:e_idx]
            rim_k = (1.0 - 0.36 * fill_p) * rim_fade
            col_seg = (edge_col.astype(np.float32) * rim_k).astype(np.uint8)
            c_buf[pts_seg[:, 0], pts_seg[:, 1]] = np.maximum(c_buf[pts_seg[:, 0], pts_seg[:, 1]], col_seg)

            if trace_p < 0.995:
                hx_p, hy_p = int(pts_seg[-1, 0]), int(pts_seg[-1, 1])
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        if 0 <= hx_p + dx < W and 0 <= hy_p + dy < H:
                            c_buf[hx_p + dx, hy_p + dy] = spark_col

    # 7. Gown-hem Spin Stardust Trail + Drifting Glowing Petals & Golden Fireflies in FRONT buffer
    if t > 4.8:
        trail_fade = min(1.0, (t - 4.8) / 1.4)
        spark_rgb = np.array(theme["spark"], dtype=np.float32)
        hem_cx = W * 0.5 + orbit_x * 0.65
        hem_cy = float(floor_y - 30 + bob_px * 0.5)
        for k in range(44):
            trail_lag = spin_ang - k * 0.115
            tw = max(0.0, 1.0 - k / 44.0) * trail_fade * (0.65 + 0.35 * math.sin(t * 7.5 + k * 0.9))
            if tw <= 0.02:
                continue
            r_hem = 95.0 + 55.0 * (0.5 + 0.5 * math.sin(k * 1.7 + spin_ang * 0.7))
            sx_p = int(round(hem_cx + r_hem * math.cos(trail_lag)))
            sy_p = int(round(hem_cy + 16.0 * math.sin(trail_lag) - (k % 5) * 4.5))
            if 2 <= sx_p < W - 2 and 2 <= sy_p < H - 2:
                col_s = np.clip(spark_rgb * (0.95 * tw), 0, 255).astype(np.uint8)
                front_buf[sx_p, sy_p] = np.maximum(front_buf[sx_p, sy_p], col_s)
                front_buf[sx_p + 1, sy_p] = np.maximum(front_buf[sx_p + 1, sy_p], col_s // 2)
                front_buf[sx_p, sy_p + 1] = np.maximum(front_buf[sx_p, sy_p + 1], col_s // 2)

    if t > 2.2:
        pf = min(1.0, (t - 2.2) / 1.8)
        fx, fy, fv, fs, fp = assets.fireflies
        cur_fy = np.rint((fy - t * fv) % (floor_y - 40) + 60).astype(np.int32)
        cur_fx = np.rint((fx + 22.0 * np.sin(t * 1.1 + fp)) % (W - 6) + 3).astype(np.int32)
        ftw = (0.50 + 0.50 * np.sin(t * 3.6 + fp)) * pf * fs
        fcol = np.clip(ftw[:, None] * np.array(theme["spark"], dtype=np.float32)[None, :], 0, 255).astype(np.uint8)
        front_buf[cur_fx, cur_fy] = np.maximum(front_buf[cur_fx, cur_fy], fcol)
        front_buf[cur_fx + 1, cur_fy] = np.maximum(front_buf[cur_fx + 1, cur_fy], fcol // 2)
        front_buf[cur_fx - 1, cur_fy] = np.maximum(front_buf[cur_fx - 1, cur_fy], fcol // 2)

    front_surf = pygame.surfarray.make_surface(front_buf)
    if t > 2.4:
        pf = min(1.0, (t - 2.4) / 1.8)
        px_a, py_a, pv_a, ps_a, pp_a = assets.petals
        for i in range(len(px_a)):
            cur_y = float((py_a[i] + t * pv_a[i]) % (floor_y - 40) + 60)
            cur_x = float((px_a[i] + 34.0 * math.sin(t * 1.2 + pp_a[i])) % (W - 20) + 10)
            # Keep drifting petals softly outside the couple silhouette center
            if abs(cur_x - W * 0.5) < 145 and 290 < cur_y < 760:
                continue
            ang_p = float(t * 1.8 + pp_a[i])
            sz = float(ps_a[i]) * 0.72
            p_col = tuple(int(c * pf * (0.55 + 0.40 * math.sin(ang_p))) for c in theme["petal"])
            pygame.draw.circle(front_surf, p_col, (int(cur_x), int(cur_y)), max(2, int(sz * 0.42)))

    c_surf = pygame.surfarray.make_surface(c_buf)
    front_surf.blit(c_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    bloom_med = pygame.transform.smoothscale(pygame.transform.smoothscale(front_surf, (W // 4, H // 4)), (W, H))
    bloom_wide = pygame.transform.smoothscale(pygame.transform.smoothscale(front_surf, (W // 10, H // 10)), (W, H))
    screen.blit(bloom_wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(bloom_med, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(front_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Celestial 3D Moonlight Waltz preview.")
    parser.add_argument("--theme", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args(argv)

    pygame.init()
    try:
        win_w, win_h = 820, 805
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("Celestial Moonlight Waltz")
        canvas = pygame.Surface((W, H))
        assets = build_dance_assets()

        theme_idx = args.theme
        elapsed, paused = 0.0, False
        clock = pygame.time.Clock()
        last = time.monotonic()
        frames = 0
        running = True
        while running:
            now = time.monotonic()
            dt = min(0.1, now - last)
            last = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        elapsed = 0.0
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_c:
                        theme_idx = (theme_idx + 1) % len(THEMES)
            if not paused:
                elapsed += dt
            draw_dance_frame(canvas, assets, theme_idx, elapsed)
            screen.blit(pygame.transform.smoothscale(canvas, (win_w, win_h)), (0, 0))
            pygame.display.flip()
            frames += 1
            if args.frames is not None and frames >= args.frames:
                break
            clock.tick(FPS)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
