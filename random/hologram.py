"""
Holographic living cell-clusters you control with your hands (webcam).
Inspired by cell_clusters.py.

Hands
  - Move your fingertips near the cells    -> cells get pushed away (all 5 fingertips work)
  - PINCH (thumb + index) on a cluster      -> grab it and carry it around
  - PINCH it with BOTH hands                -> spread / close your hands to resize it
  - Push a cluster INTO another one         -> red COLLISION warning, hold it -> they MERGE
Keys:  r = reset   q / ESC = quit

Install:
  pip install opencv-python mediapipe==0.10.14 numpy
"""

import math
import time

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
rng = np.random.default_rng(7)


def hexbgr(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return np.array([b, g, r], np.float32)


# x, y (fraction of screen), nodes, radius (fraction of screen height), color, value
SPEC = [
    (0.18, 0.35, 90, 0.16, "#ff3b5c", 9.44),
    (0.38, 0.68, 45, 0.11, "#ffa04d", 4.47),
    (0.50, 0.30, 70, 0.14, "#e8f08a", 5.55),
    (0.68, 0.62, 80, 0.15, "#5ff0a0", 11.87),
    (0.82, 0.28, 50, 0.12, "#1ec0e0", 5.57),
    (0.20, 0.80, 25, 0.08, "#ff6a6a", 2.01),
    (0.90, 0.75, 30, 0.09, "#2a50e0", 4.32),
]
LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (2, 4), (0, 3), (1, 5), (3, 6)]
NP = 45  # signal pulses


class Scene:
    def __init__(self, W, H):
        self.W, self.H = W, H
        K = len(SPEC)
        self.ctr = np.array([[x * W, y * H] for x, y, *_ in SPEC], np.float32)
        self.R0 = np.array([r * H for _, _, _, r, _, _ in SPEC], np.float32)
        self.col = np.array([hexbgr(c) for *_, c, _ in SPEC])
        self.val = np.array([v for *_, v in SPEC], np.float32)
        self.spread = np.ones(K, np.float32)
        self.alive = np.ones(K, bool)

        cid, home, size = [], [], []
        for i, (_, _, n, _, _, _) in enumerate(SPEC):
            ang = rng.uniform(0, 2 * np.pi, n)
            rad = self.R0[i] * np.sqrt(rng.uniform(0, 1, n)) * 0.95
            home.append(np.c_[np.cos(ang) * rad, np.sin(ang) * rad])
            size.append(rng.lognormal(0.0, 0.6, n) * (1 + n / 90))
            cid += [i] * n
        self.cid = np.array(cid)
        self.home = np.vstack(home).astype(np.float32)
        self.size = np.concatenate(size).astype(np.float32)
        N = len(self.cid)
        self.pos = self.ctr[self.cid] + self.home + rng.normal(0, 2, (N, 2)).astype(np.float32)
        self.vel = np.zeros((N, 2), np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, (N, 2))
        self.ncol = self.col[self.cid].copy()      # per-node color (eases on merge)
        self.links = list(LINKS)
        self.ripple = None                          # (center, age)
        self.build_edges()
        for _ in range(40):
            self.step(0, [], set())

    # ---------- network ----------
    def build_edges(self):
        e = []
        for c in np.where(self.alive)[0]:
            ix = np.where(self.cid == c)[0]
            if len(ix) < 2:
                continue
            h = self.home[ix]
            d = np.linalg.norm(h[:, None, :] - h[None, :, :], axis=2)
            np.fill_diagonal(d, 1e9)
            k = min(3, len(ix) - 1)
            nb = np.argsort(d, 1)[:, :k]
            for a in range(len(ix)):
                for b in nb[a]:
                    e.append((ix[a], ix[b]))
        n_intra = len(e)
        for a, b in self.links:
            A, B = np.where(self.cid == a)[0], np.where(self.cid == b)[0]
            if len(A) and len(B):
                for _ in range(8):
                    e.append((rng.choice(A), rng.choice(B)))
        self.edges = np.array(e, np.int32)
        pool = np.arange(n_intra, len(e)) if len(e) > n_intra else np.arange(len(e))
        self.inter_pool = pool
        self.pe = rng.choice(pool, NP)
        self.ps = rng.uniform(0, 1, NP)
        self.pv = rng.uniform(0.008, 0.025, NP)

    def radius(self):
        return self.R0 * self.spread

    # ---------- physics ----------
    def step(self, t, tips, held):
        wob = 3.5 * np.c_[np.sin(t * 1.3 + self.phase[:, 0]), np.cos(t * 1.1 + self.phase[:, 1])]
        target = self.ctr[self.cid] + self.home * self.spread[self.cid][:, None] + wob
        self.vel = self.vel * 0.82 + (target - self.pos) * 0.10
        RT = 75.0
        for tip in tips:                                   # fingertips push cells away
            d = self.pos - tip
            dist = np.linalg.norm(d, axis=1) + 1e-6
            m = dist < RT
            if m.any():
                push = ((RT - dist[m]) / RT)[:, None]
                self.vel[m] += d[m] / dist[m][:, None] * push * 7
        self.pos += self.vel

        # clusters don't overlap by themselves (only the one you carry can overlap)
        rad = self.radius()
        idx = [i for i in np.where(self.alive)[0] if i not in held]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                d = self.ctr[j] - self.ctr[i]
                dist = np.linalg.norm(d) + 1e-6
                lim = (rad[i] + rad[j]) * 0.95
                if dist < lim:
                    push = d / dist * (lim - dist) * 0.06
                    self.ctr[i] -= push
                    self.ctr[j] += push
        for i in np.where(self.alive)[0]:
            m = rad[i] * 0.4
            self.ctr[i, 0] = np.clip(self.ctr[i, 0], m, self.W - m)
            self.ctr[i, 1] = np.clip(self.ctr[i, 1], m, self.H - m)

        self.ncol += (self.col[self.cid] - self.ncol) * 0.05
        self.ps += self.pv
        done = self.ps >= 1
        if done.any():
            self.pe[done] = rng.choice(self.inter_pool, done.sum())
            self.ps[done] = 0
        if self.ripple is not None:
            c, age = self.ripple
            self.ripple = (c, age + 1) if age < 40 else None

    # ---------- merge ----------
    def merge(self, g, k):
        cg, ck = (self.cid == g).sum(), (self.cid == k).sum()
        big, small = (k, g) if ck >= cg else (g, k)
        nb, ns = max(cg, ck), min(cg, ck)
        rb, rs = self.radius()[big], self.radius()[small]
        self.cid[self.cid == small] = big
        w = nb / (nb + ns)
        self.col[big] = self.col[big] * w + self.col[small] * (1 - w)
        self.val[big] += self.val[small]
        self.ctr[big] = self.ctr[big] * w + self.ctr[small] * (1 - w)
        self.R0[big] = math.sqrt(rb ** 2 + rs ** 2) * 0.9
        self.spread[big] = 1.0
        self.alive[small] = False
        ix = np.where(self.cid == big)[0]
        ang = rng.uniform(0, 2 * np.pi, len(ix))
        rad = self.R0[big] * np.sqrt(rng.uniform(0, 1, len(ix))) * 0.95
        self.home[ix] = np.c_[np.cos(ang) * rad, np.sin(ang) * rad]   # nodes swirl into a new blob
        new = []
        for a, b in self.links:
            a = big if a == small else a
            b = big if b == small else b
            if a != b and (a, b) not in new and (b, a) not in new:
                new.append((a, b))
        self.links = new
        self.build_edges()
        self.ripple = (self.ctr[big].copy(), 0)
        return big, small

    # ---------- drawing ----------
    def draw(self, layer, t, held, warn, merge_prog, blink):
        P = self.pos.astype(np.int32)
        Pl = [tuple(p) for p in P.tolist()]
        rad = self.radius()
        hot = set(warn) if warn else set()

        # membranes
        for c in np.where(self.alive)[0]:
            r = int(rad[c] * (1 + 0.02 * math.sin(t * 0.9 + c)))
            ctr = (int(self.ctr[c, 0]), int(self.ctr[c, 1]))
            if c in hot:
                col, th = (60, 60, 255), 2 + int(2 * blink)
            else:
                col, th = tuple(int(v) for v in self.col[c] * (0.8 if c in held else 0.3)), (3 if c in held else 1)
            cv2.circle(layer, ctr, r, col, th, cv2.LINE_AA)

        # links between cells (near = bright)
        ea, eb = self.edges[:, 0], self.edges[:, 1]
        L = np.linalg.norm(self.pos[ea] - self.pos[eb], axis=1)
        inten = (0.10 + 0.55 * np.exp(-L / 60))[:, None]
        cols = np.clip((self.ncol[ea] + self.ncol[eb]) / 2 * inten, 0, 255).astype(np.uint8).tolist()
        for (a, b), c in zip(self.edges.tolist(), cols):
            cv2.line(layer, Pl[a], Pl[b], tuple(c), 1)

        # cells
        core = np.clip(self.ncol * 0.5 + 130, 0, 255).astype(np.uint8).tolist()
        tw = 1 + 0.15 * np.sin(t * 2.2 + self.phase[:, 0])
        rr = np.maximum(1, (1 + self.size * 0.9) * tw).astype(int).tolist()
        for i in range(len(Pl)):
            cv2.circle(layer, Pl[i], rr[i], tuple(core[i]), -1, cv2.LINE_AA)

        # signal pulses
        a_, b_ = self.edges[self.pe, 0], self.edges[self.pe, 1]
        pp = self.pos[a_] * (1 - self.ps)[:, None] + self.pos[b_] * self.ps[:, None]
        fade = np.sin(np.pi * self.ps)
        for q in range(NP):
            c = (self.ncol[a_[q]] * fade[q]).astype(np.uint8).tolist()
            p = (int(pp[q, 0]), int(pp[q, 1]))
            cv2.circle(layer, p, 6, tuple(c), -1, cv2.LINE_AA)
            w = int(255 * fade[q])
            cv2.circle(layer, p, 2, (w, w, w), -1, cv2.LINE_AA)

        # labels
        for c in np.where(self.alive)[0]:
            txt = f"{self.val[c]:.2f}"
            org = (int(self.ctr[c, 0]) - 22, int(self.ctr[c, 1]) + 4)
            cv2.putText(layer, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 230), 1, cv2.LINE_AA)

        # merge ripple
        if self.ripple is not None:
            c, age = self.ripple
            q = age / 40
            v = int(255 * (1 - q))
            cv2.circle(layer, (int(c[0]), int(c[1])), int(20 + 160 * q), (v, 255 * (v > 0), v // 2), 2, cv2.LINE_AA)

        # collision warning
        if warn:
            g, k = warn
            cv2.line(layer, tuple(self.ctr[g].astype(int)), tuple(self.ctr[k].astype(int)),
                     (60, 60, 255), 2, cv2.LINE_AA)
            W = self.W
            msg1 = "WARNING  -  DATA CLUSTERING COLLISION"
            msg2 = (f"OVERLAP DETECTED - MERGING {int(merge_prog * 100)}%" if merge_prog > 0
                    else "keep pushing to merge")
            col = (80, 80 + int(80 * blink), 255)
            cv2.putText(layer, msg1, (W // 2 - 260, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            cv2.putText(layer, msg2, (W // 2 - 200, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
            cv2.rectangle(layer, (W // 2 - 200, 105), (W // 2 + 200, 117), (60, 60, 160), 1)
            cv2.rectangle(layer, (W // 2 - 200, 105),
                          (W // 2 - 200 + int(400 * min(merge_prog, 1)), 117), (60, 60, 255), -1)


def holo_compose(frame, layer, t):
    """Dim the camera, add the glowing layer, glow, scanlines and a moving scan band."""
    h, w = frame.shape[:2]
    bg = cv2.convertScaleAbs(frame, alpha=0.40)
    bg = cv2.add(bg, (28, 10, 0, 0))
    y = int((t * 160) % (h + 80)) - 40
    if 0 <= y < h - 10:
        bg[y:y + 10] = cv2.add(bg[y:y + 10], (22, 16, 0, 0))

    layer[::3] >>= 1                                               # scanlines
    small = cv2.resize(layer, (w // 4, h // 4))
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 5), (w, h))
    flick = 1.5 + 0.2 * math.sin(t * 37) * rng.random()
    out = cv2.add(bg, layer)
    return cv2.addWeighted(out, 1.0, glow, flick, 0)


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

    scene = Scene(W, H)
    holds, offs = {}, {}            # hand index -> cluster / grab offset
    pinch_prev = {}
    two_prev = set()
    scale_ref = None
    merge_prog = 0.0
    t0 = time.time()

    with mp_hands.Hands(max_num_hands=2, model_complexity=0,
                        min_detection_confidence=0.7, min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            t = time.time() - t0
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            pts, tips, started, lms = {}, [], set(), []
            if res.multi_hand_landmarks:
                for idx, lm in enumerate(res.multi_hand_landmarks):
                    lms.append(lm)
                    p = lambda i: np.array([lm.landmark[i].x * W, lm.landmark[i].y * H], np.float32)
                    hs = np.linalg.norm(p(0) - p(9)) + 1e-6
                    ratio = np.linalg.norm(p(4) - p(8)) / hs
                    was = pinch_prev.get(idx, False)
                    now = ratio < (0.40 if was else 0.28)
                    if now and not was:
                        started.add(idx)
                    pinch_prev[idx] = now
                    if now:
                        pts[idx] = (p(4) + p(8)) / 2
                    else:
                        tips += [p(i) for i in (4, 8, 12, 16, 20)]
            for k in list(pinch_prev):
                if k >= len(lms):
                    pinch_prev[k] = False

            # ---- grabbing ----
            for h_ in list(holds):
                if h_ not in pts:
                    del holds[h_]
            rad = scene.radius()
            for h_ in started:
                best, bd = None, 1e9
                for c in np.where(scene.alive)[0]:
                    d = np.linalg.norm(pts[h_] - scene.ctr[c])
                    if d < rad[c] * 1.15 and d < bd:
                        best, bd = c, d
                if best is not None:
                    holds[h_] = best
                    offs[h_] = scene.ctr[best] - pts[h_]

            held = set(holds.values())
            two_now = set()
            for c in held:
                hs_ = [h_ for h_, cc in holds.items() if cc == c]
                if len(hs_) == 2:                                   # two hands: move + resize
                    a, b = pts[hs_[0]], pts[hs_[1]]
                    d = float(np.linalg.norm(a - b))
                    if scale_ref is None or scale_ref[2] != c:
                        scale_ref = (d, float(scene.spread[c]), c)
                    scene.spread[c] = np.clip(scale_ref[1] * d / max(scale_ref[0], 1), 0.5, 2.8)
                    tgt = (a + b) / 2
                    two_now.add(c)
                else:
                    h_ = hs_[0]
                    if c in two_prev:
                        offs[h_] = scene.ctr[c] - pts[h_]
                    tgt = pts[h_] + offs[h_]
                    if scale_ref is not None and scale_ref[2] == c:
                        scale_ref = None
                scene.ctr[c] += (tgt - scene.ctr[c]) * 0.5
            two_prev = two_now
            if not held:
                scale_ref = None

            scene.step(t, tips, held)

            # ---- collision / merge ----
            warn = None
            if held:
                g = next(iter(held))
                rad = scene.radius()
                best, br = None, 1e9
                for k in np.where(scene.alive)[0]:
                    if k == g:
                        continue
                    r = np.linalg.norm(scene.ctr[k] - scene.ctr[g]) / max(rad[g] + rad[k], 1e-6)
                    if r < br:
                        best, br = k, r
                if best is not None and br < 0.95:
                    warn = (g, best)
                    merge_prog = merge_prog + 1 / 20 if br < 0.55 else max(0.0, merge_prog - 0.12)
                    if merge_prog >= 1:
                        big, small = scene.merge(g, best)
                        for h_, cc in list(holds.items()):
                            if cc == small:
                                holds[h_] = big
                            offs[h_] = scene.ctr[big] - pts[h_]
                        merge_prog, warn = 0.0, None
                else:
                    merge_prog = 0.0
            else:
                merge_prog = 0.0

            # ---- render ----
            layer = np.zeros_like(frame)
            blink = 0.5 + 0.5 * math.sin(t * 17)
            scene.draw(layer, t, held, warn, merge_prog, blink)
            for lm in lms:
                mp_draw.draw_landmarks(
                    layer, lm, mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(255, 230, 120), thickness=1, circle_radius=2),
                    mp_draw.DrawingSpec(color=(170, 120, 0), thickness=1))
            for h_, pt in pts.items():
                cv2.circle(layer, tuple(pt.astype(int)), 12, (120, 255, 120), 2, cv2.LINE_AA)

            out = holo_compose(frame, layer, t)
            cv2.putText(out, "HOLO-LINK ACTIVE  |  pinch a cluster to grab  |  r reset  |  q quit",
                        (15, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 120), 1, cv2.LINE_AA)
            cv2.imshow("Hologram Clusters", out)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("r"):
                scene = Scene(W, H)
                holds.clear()
                offs.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()