"""Full HD 1080x1920 @ 60 FPS 3D Couple Dance Reel Studio & H.264 MP4 Exporter."""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import subprocess
import time
from pathlib import Path

import pygame

import couple_dance_3d as cd

# -------- SETTINGS --------
SOURCE_FILE = Path(__file__).resolve().parent / "couple_dance_3d.py"
REEL_W, REEL_H = 1080, 1920
TOP_H = cd.H                  # 1060 px native 3D Couple Dance canvas
BOT_H = REEL_H - TOP_H        # 860 px VS Code Dark+ live-typing editor
TYPE_SPEED = 245.0
FONT_SIZE = 23
# --------------------------

ED_BG = (30, 30, 30)
ED_BAR = (24, 24, 24)
ED_GUTTER = (37, 37, 38)
ED_ACTIVE = (42, 45, 50)
ED_DIVIDER = (45, 45, 48)
ED_STATUS = (0, 122, 204)
ED_LINENO = (133, 133, 133)
ED_LINENO_ACT = (204, 204, 204)
ED_CURSOR = (180, 225, 255)

COL_DEFAULT = (212, 212, 212)
COL_COMMENT = (106, 153, 85)
COL_STRING = (206, 145, 120)
COL_CTRL = (197, 134, 192)
COL_KW = (86, 156, 214)
COL_FUNC = (220, 220, 170)
COL_NUM = (181, 206, 168)

_TOKEN_RE = re.compile(
    r'(#.*$)'
    r'|(f?(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'))'
    r'|(\b\d+(?:\.\d+)?\b)'
    r'|(\b[A-Za-z_][A-Za-z0-9_]*\b)'
)
_CTRL_WORDS = {
    "import", "from", "def", "return", "if", "elif", "else", "for", "in",
    "while", "try", "finally", "except", "as", "with", "raise", "break", "continue",
}
_KW_WORDS = {
    "True", "False", "None", "and", "or", "not", "is", "lambda", "class",
    "int", "float", "str", "bool", "list", "dict", "tuple", "set",
    "len", "range", "min", "max", "sum", "abs", "sorted", "any", "all",
}


def _load_code_font(size: int) -> pygame.font.Font:
    for name in ("cascadiamono", "consolas", "dejavusansmono", "monospace"):
        matched = pygame.font.match_font(name)
        if matched:
            return pygame.font.Font(matched, size)
    return pygame.font.SysFont("monospace", size)


def _tokenize_line(line: str) -> list[tuple[str, tuple[int, int, int]]]:
    tokens: list[tuple[str, tuple[int, int, int]]] = []
    pos = 0
    prev_word = ""
    for m in _TOKEN_RE.finditer(line):
        if m.start() > pos:
            tokens.append((line[pos:m.start()], COL_DEFAULT))
        text = m.group(0)
        if m.group(1):
            col = COL_COMMENT
        elif m.group(2):
            col = COL_STRING
        elif m.group(3):
            col = COL_NUM
        else:
            if text in _CTRL_WORDS:
                col = COL_CTRL
            elif text in _KW_WORDS:
                col = COL_KW
            elif prev_word == "def":
                col = COL_FUNC
            else:
                col = COL_DEFAULT
            prev_word = text
        tokens.append((text, col))
        pos = m.end()
    if pos < len(line):
        tokens.append((line[pos:], COL_DEFAULT))
    return tokens


def _visible_state(lines: list[str], char_budget: int) -> tuple[int, int]:
    rem = max(0, char_budget)
    for idx, line in enumerate(lines):
        step = len(line) + 1
        if rem <= len(line):
            return idx, rem
        rem -= step
    last = max(0, len(lines) - 1)
    return last, len(lines[last]) if lines else 0


def _draw_editor(
    surf: pygame.Surface,
    lines: list[str],
    tokenized: list[list[tuple[str, tuple[int, int, int]]]],
    code_font: pygame.font.Font,
    ui_font: pygame.font.Font,
    char_budget: int,
    scroll_y: float,
    t: float,
    theme_name: str,
) -> float:
    ew, eh = surf.get_size()
    surf.fill(ED_BG)

    tab_h = 54
    status_h = 38
    gutter_w = 84
    line_h = code_font.get_linesize() + 4
    cw = code_font.size("M")[0]

    pygame.draw.rect(surf, ED_BAR, (0, 0, ew, tab_h))
    for i, dot_col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        pygame.draw.circle(surf, dot_col, (28 + i * 26, tab_h // 2), 8)

    tab_rect = pygame.Rect(114, 6, 315, tab_h - 6)
    pygame.draw.rect(surf, ED_BG, tab_rect, border_top_left_radius=9, border_top_right_radius=9)
    pygame.draw.rect(surf, (86, 156, 214), (tab_rect.x, tab_rect.y, tab_rect.w, 3))
    tab_lbl = ui_font.render(f"py  {SOURCE_FILE.name}", True, (235, 238, 245))
    surf.blit(tab_lbl, (tab_rect.x + 22, tab_rect.y + 12))

    view_top = tab_h + 10
    view_bottom = eh - status_h
    view_h = view_bottom - view_top
    pygame.draw.rect(surf, ED_GUTTER, (0, tab_h, gutter_w, eh - tab_h - status_h))

    active_idx, active_col = _visible_state(lines, char_budget)
    target_scroll = max(0.0, (active_idx + 1) * line_h - view_h * 0.66)
    new_scroll = scroll_y + (target_scroll - scroll_y) * 0.14

    clip_prev = surf.get_clip()
    surf.set_clip(pygame.Rect(0, tab_h, ew, eh - tab_h - status_h))

    first_row = max(0, int(new_scroll // line_h) - 1)
    max_rows = int(view_h // line_h) + 3
    end_row = min(active_idx + 1, first_row + max_rows)
    code_x = gutter_w + 22

    for idx in range(first_row, end_row):
        py = int(round(view_top + idx * line_h - new_scroll))
        if idx == active_idx:
            pygame.draw.rect(surf, ED_ACTIVE, (gutter_w, py, ew - gutter_w, line_h))

        lno_col = ED_LINENO_ACT if idx == active_idx else ED_LINENO
        lno_surf = code_font.render(f"{idx + 1:>3}", True, lno_col)
        surf.blit(lno_surf, (gutter_w - lno_surf.get_width() - 16, py + 2))

        limit = active_col if idx == active_idx else len(lines[idx])
        cx = code_x
        drawn = 0
        for tok_text, tok_col in tokenized[idx]:
            if drawn >= limit:
                break
            chunk = tok_text[: max(0, limit - drawn)]
            drawn += len(chunk)
            if chunk:
                tok_surf = code_font.render(chunk, True, tok_col)
                surf.blit(tok_surf, (cx, py + 2))
                cx += tok_surf.get_width()

        if idx == active_idx and (int(t * 2.4) % 2 == 0):
            cur_x = code_x + active_col * cw
            pygame.draw.rect(surf, ED_CURSOR, (cur_x, py + 3, 3, line_h - 6))

    surf.set_clip(clip_prev)

    pygame.draw.rect(surf, ED_STATUS, (0, eh - status_h, ew, status_h))
    left_status = f"  Ln {active_idx + 1}, Col {active_col + 1}    Python 3.15"
    right_status = f"{theme_name}  |  UTF-8  "
    ls = ui_font.render(left_status, True, (245, 250, 255))
    rs = ui_font.render(right_status, True, (235, 245, 255))
    surf.blit(ls, (12, eh - status_h + 7))
    surf.blit(rs, (ew - rs.get_width() - 14, eh - status_h + 7))
    return new_scroll


def _place_centered(win_w: int, win_h: int) -> None:
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        return
    sw, sh = 1920, 1080
    if os.name == "nt":
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            sw = int(ctypes.windll.user32.GetSystemMetrics(0)) or 1920
            sh = int(ctypes.windll.user32.GetSystemMetrics(1)) or 1080
        except Exception:
            pass
    wx = max(0, (sw - win_w) // 2)
    wy = max(24, (sh - 48 - win_h) // 2)
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{wx},{wy}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full HD 1080x1920 @ 60 FPS 3D Couple Dance Reel.")
    parser.add_argument("--theme", type=int, default=0, choices=(0, 1, 2), help="Color theme index (0..2).")
    parser.add_argument("--speed", type=float, default=TYPE_SPEED, help="Typing speed in chars/sec.")
    parser.add_argument("--fps", type=int, default=cd.FPS, help="Video FPS (default: 60).")
    parser.add_argument("--duration", type=float, default=18.0, help="MP4 export duration in seconds.")
    parser.add_argument("--at", type=float, default=None, help="Render exact timestamp in seconds.")
    parser.add_argument("--snapshot", default=None, help="Save 1080x1920 PNG snapshot and exit.")
    parser.add_argument("--export", default=None, help="Export Full HD 1080x1920 MP4 to PATH and exit.")
    args = parser.parse_args(argv)

    source_lines = SOURCE_FILE.read_text(encoding="utf-8").splitlines()
    tokenized = [_tokenize_line(line) for line in source_lines]
    total_chars = sum(len(l) + 1 for l in source_lines)

    headless = bool(args.snapshot or args.export or os.environ.get("SDL_VIDEODRIVER") == "dummy")
    if not headless:
        _place_centered(500, 888)

    pygame.init()
    try:
        master = pygame.Surface((REEL_W, REEL_H))
        dance_surf = pygame.Surface((cd.W, cd.H))
        ed_surf = pygame.Surface((REEL_W, BOT_H))

        if headless:
            screen = master
        else:
            screen = pygame.display.set_mode((500, 888))
            pygame.display.set_caption("Celestial Moonlight Waltz — Preview")

        code_font = _load_code_font(FONT_SIZE)
        ui_font = _load_code_font(18)
        assets = cd.build_dance_assets()

        theme_idx = args.theme
        speed = max(40.0, float(args.speed))
        scroll_y = 0.0

        def render_once(cur_t: float) -> None:
            nonlocal scroll_y
            cd.draw_dance_frame(dance_surf, assets, theme_idx, cur_t)
            budget = min(total_chars, int(cur_t * speed))
            if args.snapshot:
                idx, _ = _visible_state(source_lines, budget)
                lh = code_font.get_linesize() + 4
                scroll_y = max(0.0, (idx + 1) * lh - (BOT_H - 102) * 0.66)
            scroll_y = _draw_editor(
                ed_surf, source_lines, tokenized, code_font, ui_font,
                budget, scroll_y, cur_t, cd.THEMES[theme_idx]["name"],
            )
            master.blit(dance_surf, (0, 0))
            master.blit(ed_surf, (0, TOP_H))
            pygame.draw.line(master, ED_DIVIDER, (0, TOP_H), (REEL_W, TOP_H), 3)

        if args.snapshot:
            render_once(args.at if args.at is not None else 11.4)
            out = Path(args.snapshot)
            out.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(master, str(out))
            return 0

        if args.export:
            import imageio_ffmpeg

            out_mp4 = Path(args.export)
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            fps = max(1, int(args.fps))
            total_frames = max(1, int(round(args.duration * fps)))
            cmd = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{REEL_W}x{REEL_H}",
                "-r", str(fps),
                "-i", "-",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "16",
                "-preset", "medium",
                "-movflags", "+faststart",
                str(out_mp4),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                assert proc.stdin is not None
                for idx in range(total_frames):
                    render_once(idx / fps)
                    proc.stdin.write(pygame.image.tobytes(master, "RGB"))
                proc.stdin.close()
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"ffmpeg failed with exit code {rc}")
            finally:
                if proc.poll() is None:
                    proc.kill()
            print(f"Exported {total_frames} frames ({args.duration:.1f}s @ {fps}fps, {REEL_W}x{REEL_H}) to {out_mp4}")
            return 0

        elapsed = args.at if args.at is not None else 0.0
        paused = False
        clock = pygame.time.Clock()
        last = time.monotonic()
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
                        elapsed, scroll_y = 0.0, 0.0
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_c:
                        theme_idx = (theme_idx + 1) % len(cd.THEMES)
            if not paused:
                elapsed += dt
            render_once(elapsed)
            screen.blit(pygame.transform.smoothscale(master, screen.get_size()), (0, 0))
            pygame.display.flip()
            clock.tick(args.fps)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
