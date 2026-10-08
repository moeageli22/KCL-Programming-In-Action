"""
FINGER-OS  -  your own hand-controlled holographic desktop (webcam).

Your pinch (thumb + index) is the mouse. Each hand is its own pointer, so you can use two at once.

  - Pinch a window's TITLE BAR      -> drag the window around
  - Pinch the DOCK buttons (bottom)  -> show / hide a window
  - Pinch + drag SLIDERS and KNOB    -> change values  (BRIGHTNESS really dims the camera,
                                                         the HUE knob really recolours the whole UI)
  - Pinch + move inside PAINT        -> draw in the air with glowing ink
  - HAND SCAN window                 -> shows which fingers you hold up + your gesture
Keys: c = clear paint, s = save screenshot, q / ESC = quit

Install:
  pip install opencv-python mediapipe==0.10.14 numpy
  (optional) pip install psutil     # real CPU meter in the SYSTEM window
"""

import colorsys
import math
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
FONT = cv2.FONT_HERSHEY_SIMPLEX
BRUSHES = [(255, 255, 0), (255, 60, 255), (0, 255, 255), (80, 255, 80), (255, 255, 255)]  # BGR


def put(L, s, x, y, sc=0.5, col=(255, 255, 255), th=1):
    cv2.putText(L, s, (int(x), int(y)), FONT, sc, col, th, cv2.LINE_AA)


def dim(c, k):
    return tuple(int(v * k) for v in c)


def accent(h):
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


# ====================================================== widgets
class Slider:
    def __init__(s, key, label, x, y, w):
        s.key, s.label, s.x, s.y, s.w = key, label, x, y, w

    def hit(s, lx, ly):
        return s.x - 12 <= lx <= s.x + s.w + 12 and s.y - 16 <= ly <= s.y + 16

    def press(s, ui, lx, ly):
        s.drag(ui, lx, ly)
        return True

    def drag(s, ui, lx, ly):
        ui.v[s.key] = float(min(1, max(0, (lx - s.x) / s.w)))

    def release(s, ui):
        pass

    def draw(s, L, ui, ox, oy):
        v, c = ui.v[s.key], ui.col
        x, y = ox + s.x, oy + s.y
        put(L, s.label, x, y - 12, 0.45, dim(c, 0.9))
        put(L, f"{int(v * 100)}", x + s.w - 24, y - 12, 0.45, (255, 255, 255))
        cv2.line(L, (x, y), (x + s.w, y), dim(c, 0.35), 2, cv2.LINE_AA)
        cv2.line(L, (x, y), (x + int(s.w * v), y), c, 3, cv2.LINE_AA)
        cv2.circle(L, (x + int(s.w * v), y), 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(L, (x + int(s.w * v), y), 13, c, 1, cv2.LINE_AA)


class Knob:
    def __init__(s, key, label, cx, cy, r):
        s.key, s.label, s.cx, s.cy, s.r = key, label, cx, cy, r

    def hit(s, lx, ly):
        return math.hypot(lx - s.cx, ly - s.cy) < s.r + 18

    def press(s, ui, lx, ly):
        s.drag(ui, lx, ly)
        return True

    def drag(s, ui, lx, ly):
        ang = math.degrees(math.atan2(ly - s.cy, lx - s.cx))
        v = ((ang - 135) % 360) / 270
        if v > 1:
            v = 1.0 if v < 1.1667 else 0.0
        ui.v[s.key] = v

    def release(s, ui):
        pass

    def draw(s, L, ui, ox, oy):
        v, c = ui.v[s.key], ui.col
        cx, cy = ox + s.cx, oy + s.cy
        cv2.ellipse(L, (cx, cy), (s.r, s.r), 0, 135, 405, dim(c, 0.3), 3, cv2.LINE_AA)
        cv2.ellipse(L, (cx, cy), (s.r, s.r), 0, 135, 135 + 270 * v, c, 4, cv2.LINE_AA)
        a = math.radians(135 + 270 * v)
        cv2.line(L, (cx, cy), (int(cx + (s.r - 6) * math.cos(a)), int(cy + (s.r - 6) * math.sin(a))),
                 (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(L, (cx, cy), 5, c, -1, cv2.LINE_AA)
        put(L, s.label, cx - 22, cy + s.r + 26, 0.45, dim(c, 0.9))


class Toggle:
    def __init__(s, key, label, x, y, w=130, h=30):
        s.key, s.label, s.x, s.y, s.w, s.h = key, label, x, y, w, h

    def hit(s, lx, ly):
        return s.x <= lx <= s.x + s.w and s.y <= ly <= s.y + s.h

    def press(s, ui, lx, ly):
        ui.v[s.key] = 1 - ui.v[s.key]
        return False

    def draw(s, L, ui, ox, oy):
        c, on = ui.col, ui.v[s.key] > 0.5
        x, y = ox + s.x, oy + s.y
        cv2.rectangle(L, (x, y), (x + s.w, y + s.h), c if on else dim(c, 0.35), 1, cv2.LINE_AA)
        cv2.rectangle(L, (x + 6, y + 8), (x + 20, y + s.h - 8), c if on else dim(c, 0.2), -1)
        put(L, s.label, x + 30, y + 20, 0.45, (255, 255, 255) if on else dim(c, 0.6))


class Button(Toggle):
    def __init__(s, label, x, y, w, h, fn):
        super().__init__(None, label, x, y, w, h)
        s.fn = fn

    def press(s, ui, lx, ly):
        s.fn(ui)
        return False

    def draw(s, L, ui, ox, oy):
        c = ui.col
        x, y = ox + s.x, oy + s.y
        cv2.rectangle(L, (x, y), (x + s.w, y + s.h), c, 1, cv2.LINE_AA)
        put(L, s.label, x + 14, y + s.h // 2 + 5, 0.45, (255, 255, 255))


class Swatch:
    def __init__(s, idx, x, y, size=30):
        s.idx, s.x, s.y, s.size = idx, x, y, size

    def hit(s, lx, ly):
        return s.x <= lx <= s.x + s.size and s.y <= ly <= s.y + s.size

    def press(s, ui, lx, ly):
        ui.brush = s.idx
        return False

    def draw(s, L, ui, ox, oy):
        x, y = ox + s.x, oy + s.y
        cv2.rectangle(L, (x, y), (x + s.size, y + s.size), dim(BRUSHES[s.idx], 0.85), -1)
        if ui.brush == s.idx:
            cv2.rectangle(L, (x - 4, y - 4), (x + s.size + 4, y + s.size + 4), (255, 255, 255), 1, cv2.LINE_AA)


class Canvas:
    def __init__(s, x, y, w, h):
        s.x, s.y, s.w, s.h = x, y, w, h
        s.img = np.zeros((h, w, 3), np.uint8)
        s.last = None

    def clear(s):
        s.img[:] = 0

    def hit(s, lx, ly):
        return s.x <= lx <= s.x + s.w and s.y <= ly <= s.y + s.h

    def _pt(s, ui, lx, ly):
        return (int(min(s.w - 1, max(0, lx - s.x))), int(min(s.h - 1, max(0, ly - s.y))))

    def press(s, ui, lx, ly):
        s.last = s._pt(ui, lx, ly)
        cv2.circle(s.img, s.last, 1 + int(ui.v['size'] * 7), BRUSHES[ui.brush], -1, cv2.LINE_AA)
        return True

    def drag(s, ui, lx, ly):
        p = s._pt(ui, lx, ly)
        cv2.line(s.img, s.last, p, BRUSHES[ui.brush], 2 + int(ui.v['size'] * 14), cv2.LINE_AA)
        s.last = p

    def release(s, ui):
        s.last = None

    def draw(s, L, ui, ox, oy):
        x, y = ox + s.x, oy + s.y
        roi = L[y:y + s.h, x:x + s.w]
        L[y:y + s.h, x:x + s.w] = cv2.add(roi, s.img)
        cv2.rectangle(L, (x, y), (x + s.w, y + s.h), dim(ui.col, 0.4), 1)


# ====================================================== panels
class Panel:
    def __init__(s, title, x, y, w, h, widgets=(), extra=None):
        s.title, s.x, s.y, s.w, s.h = title, x, y, w, h
        s.widgets, s.extra, s.visible = list(widgets), extra, True

    def contains(s, px, py):
        return s.x <= px <= s.x + s.w and s.y <= py <= s.y + s.h

    def draw(s, L, ui):
        c, x, y, w, h = ui.col, s.x, s.y, s.w, s.h
        cv2.rectangle(L, (x, y), (x + w, y + h), dim(c, 0.07), -1)
        cv2.rectangle(L, (x, y), (x + w, y + h), dim(c, 0.45), 1, cv2.LINE_AA)
        for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            cv2.line(L, (cx, cy), (cx + 16 * dx, cy), c, 2, cv2.LINE_AA)
            cv2.line(L, (cx, cy), (cx, cy + 16 * dy), c, 2, cv2.LINE_AA)
        cv2.line(L, (x, y + 28), (x + w, y + 28), dim(c, 0.4), 1)
        put(L, s.title, x + 14, y + 20, 0.5, c, 1)
        put(L, ":::", x + w - 36, y + 20, 0.5, dim(c, 0.6))
        if s.extra:
            s.extra(L, ui, x, y)
        for wd in s.widgets:
            wd.draw(L, ui, x, y)


def sys_extra(L, ui, ox, oy):
    c = ui.col
    put(L, time.strftime("%H:%M:%S"), ox + 18, oy + 80, 1.3, (255, 255, 255), 2)
    put(L, time.strftime("%A %d %B %Y").upper(), ox + 20, oy + 105, 0.45, dim(c, 0.9))
    put(L, "CPU", ox + 20, oy + 142, 0.45, c)
    cv2.rectangle(L, (ox + 60, oy + 130), (ox + 280, oy + 144), dim(c, 0.4), 1)
    cv2.rectangle(L, (ox + 60, oy + 130), (ox + 60 + int(220 * ui.cpu / 100), oy + 144), c, -1)
    put(L, f"FPS {ui.fps:4.1f}   HANDS {len(ui.hands)}", ox + 20, oy + 172, 0.45, (255, 255, 255))
    pts = [(ox + 20 + i * 5, oy + 200 + int(8 * math.sin(ui.t * 3 + i * 0.35) * math.sin(i * 0.1 + ui.t)))
           for i in range(55)]
    cv2.polylines(L, [np.array(pts, np.int32)], False, c, 1, cv2.LINE_AA)


def scan_extra(L, ui, ox, oy):
    c = ui.col
    if not ui.hands:
        put(L, "NO HAND DETECTED", ox + 18, oy + 80, 0.55, dim(c, 0.7))
        return
    for r, hd in enumerate(ui.hands[:2]):
        y = oy + 52 + r * 70
        put(L, f"HAND {hd['id'] + 1}", ox + 16, y + 14, 0.5, (255, 255, 255))
        put(L, hd['gesture'], ox + 16, y + 40, 0.55, c, 1)
        for i, (nm, on) in enumerate(zip("TIMRP", hd['ext'])):
            bx = ox + 150 + i * 28
            cv2.rectangle(L, (bx, y + 4), (bx + 20, y + 40), c if on else dim(c, 0.2), -1 if on else 1)
            put(L, nm, bx + 4, y + 58, 0.4, c if on else dim(c, 0.5))


def finger_states(lm, W, H):
    p = np.array([[l.x * W, l.y * H] for l in lm.landmark])
    n = np.linalg.norm
    ext = [n(p[4] - p[17]) > n(p[3] - p[17]) * 1.05]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        ext.append(n(p[tip] - p[0]) > n(p[pip] - p[0]) * 1.15)
    return ext, p


def gesture_name(ext, pinch):
    k = sum(ext)
    if pinch:
        return "PINCH"
    if k == 0:
        return "FIST"
    if ext == [False, True, False, False, False]:
        return "POINT"
    if ext[1] and ext[2] and not ext[3] and not ext[4]:
        return "PEACE"
    if ext[0] and not any(ext[1:]):
        return "THUMBS UP"
    if k == 5:
        return "OPEN PALM"
    return f"{k} FINGERS"


# ====================================================== UI
class UI:
    def __init__(s, W, H):
        s.W, s.H = W, H
        s.v = dict(vol=0.6, bright=0.35, hue=0.5, size=0.3, scan=1, glow=1)
        s.brush, s.hands, s.fps, s.cpu, s.t = 0, [], 0.0, 12.0, 0.0
        canvas = Canvas(15, 40, 410, 240)
        s.canvas = canvas
        s.panels = [
            Panel("SYSTEM", 40, 60, 300, 230, extra=sys_extra),
            Panel("HAND SCAN", 40, 320, 300, 170, extra=scan_extra),
            Panel("PAINT", W // 2 - 220, 110, 440, 390,
                  [canvas] + [Swatch(i, 18 + i * 42, 296) for i in range(5)] +
                  [Button("CLEAR", 330, 292, 95, 36, lambda ui: canvas.clear()),
                   Slider('size', "BRUSH SIZE", 20, 360, 400)]),
            Panel("CONTROL", W - 370, 60, 330, 340,
                  [Slider('vol', "VOLUME", 20, 76, 290), Slider('bright', "BRIGHTNESS", 20, 130, 290),
                   Knob('hue', "HUE", 80, 240, 42),
                   Toggle('scan', "SCANLINES", 170, 205), Toggle('glow', "GLOW", 170, 250)]),
        ]

    @property
    def col(s):
        return accent(s.v['hue'])

    def dock_rects(s):
        bw, gap = 130, 14
        total = len(s.panels) * bw + (len(s.panels) - 1) * gap
        x0 = (s.W - total) // 2
        y = s.H - 70
        return [((x0 + i * (bw + gap), y, x0 + i * (bw + gap) + bw, y + 38), p) for i, p in enumerate(s.panels)]

    def raise_panel(s, p):
        s.panels.remove(p)
        s.panels.append(p)

    def press(s, ptr):
        x, y = ptr['pos']
        for (x0, y0, x1, y1), p in s.dock_rects():
            if x0 <= x <= x1 and y0 <= y <= y1:
                p.visible = not p.visible
                if p.visible:
                    s.raise_panel(p)
                return
        for p in reversed(s.panels):
            if p.visible and p.contains(x, y):
                s.raise_panel(p)
                if y < p.y + 28:
                    ptr['drag'] = (p, x - p.x, y - p.y)
                else:
                    lx, ly = x - p.x, y - p.y
                    for w in reversed(p.widgets):
                        if w.hit(lx, ly):
                            if w.press(s, lx, ly):
                                ptr['widget'] = (p, w)
                            break
                return

    def drag(s, ptr):
        x, y = ptr['pos']
        if ptr.get('drag'):
            p, dx, dy = ptr['drag']
            p.x = int(min(max(0, x - dx), s.W - p.w))
            p.y = int(min(max(0, y - dy), s.H - p.h - 80))
        elif ptr.get('widget'):
            p, w = ptr['widget']
            w.drag(s, x - p.x, y - p.y)

    def release(s, ptr):
        if ptr.get('widget'):
            ptr['widget'][1].release(s)
        ptr['drag'] = ptr['widget'] = None

    def draw(s, L):
        for p in s.panels:
            if p.visible:
                p.draw(L, s)
        c = s.col
        for (x0, y0, x1, y1), p in s.dock_rects():
            cv2.rectangle(L, (x0, y0), (x1, y1), c if p.visible else dim(c, 0.3), 1, cv2.LINE_AA)
            if p.visible:
                cv2.rectangle(L, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), dim(c, 0.18), -1)
            put(L, p.title, x0 + 14, y0 + 25, 0.5, (255, 255, 255) if p.visible else dim(c, 0.6))
        put(L, "FINGER-OS", s.W // 2 - 70, 38, 0.9, c, 2)


# ====================================================== render
def compose(frame, layer, ui):
    h, w = frame.shape[:2]
    bg = cv2.convertScaleAbs(frame, alpha=0.10 + 0.9 * ui.v['bright'])
    bg = cv2.add(bg, (22, 8, 0, 0))
    if ui.v['scan'] > 0.5:
        layer[::3] >>= 1
    out = cv2.add(bg, layer)
    if ui.v['glow'] > 0.5:
        small = cv2.resize(layer, (w // 4, h // 4))
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 5), (w, h))
        out = cv2.addWeighted(out, 1.0, glow, 1.5, 0)
    return out


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not read from the camera.")
    H, W = frame.shape[:2]

    ui = UI(W, H)
    ptrs, pinch_prev = {}, {}
    t0 = last = time.time()
    cpu_t = 0

    with mp_hands.Hands(max_num_hands=2, model_complexity=0,
                        min_detection_confidence=0.7, min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.time()
            ui.t = now - t0
            ui.fps += (1 / max(now - last, 1e-3) - ui.fps) * 0.1
            last = now
            if psutil and now - cpu_t > 0.5:
                ui.cpu, cpu_t = psutil.cpu_percent(None), now
            elif not psutil:
                ui.cpu = 25 + 15 * math.sin(ui.t) + 8 * math.sin(ui.t * 2.7)

            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lms = res.multi_hand_landmarks or []
            ui.hands = []
            seen = set()
            for idx, lm in enumerate(lms):
                ext, p = finger_states(lm, W, H)
                hs = np.linalg.norm(p[0] - p[9]) + 1e-6
                ratio = np.linalg.norm(p[4] - p[8]) / hs
                was = pinch_prev.get(idx, False)
                down = bool(ratio < (0.40 if was else 0.28))
                pinch_prev[idx] = down
                ui.hands.append(dict(id=idx, ext=ext, gesture=gesture_name(ext, down)))

                target = (p[4] + p[8]) / 2
                ptr = ptrs.setdefault(idx, dict(pos=target.copy(), down=False, drag=None, widget=None,
                                                trail=deque(maxlen=14)))
                ptr['pos'] = ptr['pos'] + (target - ptr['pos']) * 0.55
                ptr['trail'].append(tuple(ptr['pos'].astype(int)))
                seen.add(idx)
                if down and not ptr['down']:
                    ui.press(ptr)
                elif down:
                    ui.drag(ptr)
                elif ptr['down']:
                    ui.release(ptr)
                ptr['down'] = down
            for idx in list(ptrs):
                if idx not in seen:
                    ui.release(ptrs[idx])
                    del ptrs[idx]
                    pinch_prev[idx] = False

            layer = np.zeros_like(frame)
            ui.draw(layer)
            c = ui.col
            for lm in lms:
                mp_draw.draw_landmarks(layer, lm, mp_hands.HAND_CONNECTIONS,
                                       mp_draw.DrawingSpec(color=dim(c, 0.9), thickness=1, circle_radius=2),
                                       mp_draw.DrawingSpec(color=dim(c, 0.5), thickness=1))
            for ptr in ptrs.values():
                tr = list(ptr['trail'])
                for i in range(1, len(tr)):
                    cv2.line(layer, tr[i - 1], tr[i], dim(c, i / len(tr)), 2, cv2.LINE_AA)
                pos = tuple(ptr['pos'].astype(int))
                cv2.circle(layer, pos, 16 if not ptr['down'] else 10,
                           (120, 255, 120) if ptr['down'] else (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(layer, pos, 3, (255, 255, 255), -1, cv2.LINE_AA)

            cv2.imshow("FINGER-OS", compose(frame, layer, ui))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break
            if k == ord('c'):
                ui.canvas.clear()
            if k == ord('s'):
                cv2.imwrite(f"finger_os_{int(time.time())}.png", compose(frame, layer, ui))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()