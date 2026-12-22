# -*- coding: utf-8 -*-
"""
EA66 V2.2 (130 mm front spine + 70 mm active hinged tail + 160 mm tilted neck)
2D Cross-Section Geometry & PCHIP Spline Collision Verification Engine
Pure Python 3 (zero external dependencies) - strictly 1:1 mm scale.
"""
import math
import json

# ==============================================================================
# 1. Pure-Python PCHIP (Fritsch-Carlson) & Natural Cubic Spline
# ==============================================================================
class PchipInterpolator:
    def __init__(self, x, y):
        self.x = [float(v) for v in x]
        self.y = [float(v) for v in y]
        n = len(self.x)
        h = [self.x[i+1] - self.x[i] for i in range(n - 1)]
        delta = [(self.y[i+1] - self.y[i]) / h[i] for i in range(n - 1)]
        d = [0.0] * n
        for i in range(1, n - 1):
            if delta[i-1] * delta[i] > 0:
                w1 = 2.0 * h[i] + h[i-1]
                w2 = h[i] + 2.0 * h[i-1]
                d[i] = (w1 + w2) / (w1 / delta[i-1] + w2 / delta[i])
            else:
                d[i] = 0.0
        # Endpoints (SciPy / MATLAB PCHIP edge formula)
        if n == 2:
            d[0] = delta[0]
            d[1] = delta[0]
        else:
            d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
            if d0 * delta[0] <= 0:
                d0 = 0.0
            elif delta[0] * delta[1] < 0 and abs(d0) > abs(3.0 * delta[0]):
                d0 = 3.0 * delta[0]
            d[0] = d0

            dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
            if dn * delta[-1] <= 0:
                dn = 0.0
            elif delta[-1] * delta[-2] < 0 and abs(dn) > abs(3.0 * delta[-1]):
                dn = 3.0 * delta[-1]
            d[-1] = dn
        self.h = h
        self.d = d

    def __call__(self, t):
        if t <= self.x[0]:
            return self.y[0]
        if t >= self.x[-1]:
            return self.y[-1]
        # locate segment
        i = 0
        for k in range(len(self.x) - 1):
            if self.x[k] <= t <= self.x[k+1]:
                i = k
                break
        hi = self.h[i]
        s = (t - self.x[i]) / hi
        h00 = (2*s**3 - 3*s**2 + 1)
        h10 = (s**3 - 2*s**2 + s)
        h01 = (-2*s**3 + 3*s**2)
        h11 = (s**3 - s**2)
        return h00 * self.y[i] + h10 * hi * self.d[i] + h01 * self.y[i+1] + h11 * hi * self.d[i+1]


class CubicSplineNotAKnot:
    """Natural cubic spline for overshoot comparison against PCHIP."""
    def __init__(self, x, y):
        self.x = [float(v) for v in x]
        self.y = [float(v) for v in y]
        n = len(self.x)
        h = [self.x[i+1] - self.x[i] for i in range(n - 1)]
        alpha = [0.0] * n
        for i in range(1, n - 1):
            alpha[i] = (3.0 / h[i]) * (self.y[i+1] - self.y[i]) - (3.0 / h[i-1]) * (self.y[i] - self.y[i-1])
        l = [1.0] + [0.0] * (n - 1)
        mu = [0.0] * n
        z = [0.0] * n
        for i in range(1, n - 1):
            l[i] = 2.0 * (self.x[i+1] - self.x[i-1]) - h[i-1] * mu[i-1]
            mu[i] = h[i] / l[i]
            z[i] = (alpha[i] - h[i-1] * z[i-1]) / l[i]
        l[n-1] = 1.0
        c = [0.0] * n
        b = [0.0] * (n - 1)
        d = [0.0] * (n - 1)
        for j in range(n - 2, -1, -1):
            c[j] = z[j] - mu[j] * c[j+1]
            b[j] = (self.y[j+1] - self.y[j]) / h[j] - h[j] * (c[j+1] + 2.0 * c[j]) / 3.0
            d[j] = (c[j+1] - c[j]) / (3.0 * h[j])
        self.b, self.c, self.d = b, c, d

    def __call__(self, t):
        if t <= self.x[0]:
            return self.y[0]
        if t >= self.x[-1]:
            return self.y[-1]
        i = 0
        for k in range(len(self.x) - 1):
            if self.x[k] <= t <= self.x[k+1]:
                i = k
                break
        dx = t - self.x[i]
        return self.y[i] + self.b[i]*dx + self.c[i]*dx*dx + self.d[i]*dx*dx*dx


# ==============================================================================
# 2. Geometry Primitives (2D Y-Z plane)
# ==============================================================================
def vadd(a, b): return (a[0] + b[0], a[1] + b[1])
def vsub(a, b): return (a[0] - b[0], a[1] - b[1])
def vmul(a, s): return (a[0] * s, a[1] * s)
def vdot(a, b): return a[0]*b[0] + a[1]*b[1]
def vnorm(a): return math.hypot(a[0], a[1])

def pt_seg_dist(p, a, b):
    ab = vsub(b, a)
    l2 = vdot(ab, ab)
    if l2 < 1e-12:
        return vnorm(vsub(p, a)), a
    t = max(0.0, min(1.0, vdot(vsub(p, a), ab) / l2))
    proj = (a[0] + t * ab[0], a[1] + t * ab[1])
    return vnorm(vsub(p, proj)), proj

def seg_seg_dist(a1, a2, b1, b2):
    # Check intersection first
    def ccw(p1, p2, p3):
        return (p3[1]-p1[1])*(p2[0]-p1[0]) - (p2[1]-p1[1])*(p3[0]-p1[0])
    d1, d2 = ccw(a1, a2, b1), ccw(a1, a2, b2)
    d3, d4 = ccw(b1, b2, a1), ccw(b1, b2, a2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return 0.0, a1, b1
    cands = []
    for p in (a1, a2):
        dist, q = pt_seg_dist(p, b1, b2)
        cands.append((dist, p, q))
    for q in (b1, b2):
        dist, p = pt_seg_dist(q, a1, a2)
        cands.append((dist, p, q))
    return min(cands, key=lambda x: x[0])

def sample_seg(a, b, n=25):
    return [(a[0] + (b[0]-a[0])*i/(n-1), a[1] + (b[1]-a[1])*i/(n-1)) for i in range(n)]

# ==============================================================================
# 3. Shoe Cavity & Tool Models (V2.2: 130 / 70 / 160 / 16 deg)
# ==============================================================================
class ShoeCavity:
    def __init__(self, rim_height_mm, name):
        self.name = name
        self.rim_height = rim_height_mm
        self.inner_length = 257.0
        self.insole_thickness = 5.0
        self.throat = (115.0, 56.0)
        self.roof_pts = [(115.0, 56.0), (145.0, 48.0), (180.0, 40.0), (215.0, 32.0), (240.0, 24.0), (257.0, 14.0)]
        if rim_height_mm <= 80.0:
            self.rear_pts = [(0.0, 0.0), (0.0, 30.0), (10.0, 78.0)]
        else:
            self.rear_pts = [(0.0, 0.0), (0.0, 30.0), (10.0, 78.0), (10.0, rim_height_mm)]

    def roof_z_at_y(self, y):
        if y < self.roof_pts[0][0]:
            return None
        if y >= self.roof_pts[-1][0]:
            return self.roof_pts[-1][1]
        for i in range(len(self.roof_pts) - 1):
            y0, z0 = self.roof_pts[i]
            y1, z1 = self.roof_pts[i+1]
            if y0 <= y <= y1:
                return z0 + (z1 - z0) * (y - y0) / (y1 - y0)
        return None

    def rear_y_at_z(self, z):
        if z < 0.0 or z > self.rim_height:
            return None
        for i in range(len(self.rear_pts) - 1):
            y0, z0 = self.rear_pts[i]
            y1, z1 = self.rear_pts[i+1]
            if z0 <= z <= z1:
                if abs(z1 - z0) < 1e-9:
                    return max(y0, y1)
                return y0 + (y1 - y0) * (z - z0) / (z1 - z0)
        return None


class ToolModelV22:
    def __init__(self, l_front=130.0, l_rear=70.0, neck_len=160.0, neck_width=18.0, neck_tilt_deg=16.0):
        self.l_front = l_front
        self.l_rear = l_rear
        self.neck_len = neck_len
        self.neck_width = neck_width
        self.neck_tilt_deg = neck_tilt_deg
        self.t_insert = 14.0    # insole 5 + bladder 5 + spine 4
        self.t_withdraw = 9.0   # deflated bladder 5 + spine 4
        self.t_tail = 4.0
        self.valve_w = 42.0
        self.valve_h = 24.0

    def geometry(self, y_tip, z_tip, pitch_deg, beta_deg, t_blade):
        th = math.radians(pitch_deg)
        ub = (-math.cos(th), math.sin(th))
        nu = (math.sin(th), math.cos(th))
        tip = (y_tip, z_tip)

        # Front spine outer envelope (bottom & top)
        sp_bot0 = tip
        sp_bot1 = vadd(tip, vmul(ub, self.l_front))
        sp_top0 = vadd(tip, vmul(nu, t_blade))
        sp_top1 = vadd(sp_bot1, vmul(nu, t_blade))

        # Active hinged rear tail (length 70 mm, thickness 4 mm)
        th2 = math.radians(pitch_deg + beta_deg)
        ut = (-math.cos(th2), math.sin(th2))
        nt = (math.sin(th2), math.cos(th2))
        hinge_bot = sp_bot1
        tail_bot1 = vadd(hinge_bot, vmul(ut, self.l_rear))
        tail_top1 = vadd(tail_bot1, vmul(nt, self.t_tail))
        tail_top0 = vadd(hinge_bot, vmul(nt, self.t_tail))

        # Extended tilted neck (length 160 mm, width 18 mm, tilted back 16 deg)
        gamma = math.radians(self.neck_tilt_deg - pitch_deg)
        un = (-math.sin(gamma), math.cos(gamma))
        nn = (math.cos(gamma), math.sin(gamma))
        p_elb_top = sp_top1
        p_nk_top = vadd(p_elb_top, vmul(un, self.neck_len))
        hw = self.neck_width / 2.0

        nk_back_bot = vsub(p_elb_top, vmul(nn, hw))
        nk_back_top = vsub(p_nk_top, vmul(nn, hw))
        nk_front_bot = vadd(p_elb_top, vmul(nn, hw))
        nk_front_top = vadd(p_nk_top, vmul(nn, hw))

        # Valve block bottom corners
        vb_l = vsub(p_nk_top, vmul(nn, self.valve_w / 2.0))
        vb_r = vadd(p_nk_top, vmul(nn, self.valve_w / 2.0))

        return {
            "tip": tip,
            "spine_bot": (sp_bot0, sp_bot1),
            "spine_top": (sp_top0, sp_top1),
            "tail_bot": (hinge_bot, tail_bot1),
            "tail_top": (tail_top0, tail_top1),
            "neck_center": (p_elb_top, p_nk_top),
            "neck_back": (nk_back_bot, nk_back_top),
            "neck_front": (nk_front_bot, nk_front_top),
            "valve_bot_z": min(vb_l[1], vb_r[1]),
        }


# ==============================================================================
# 4. Waypoints & Evaluation
# ==============================================================================
def get_waypoints(mode, phase):
    # Waypoints: (t, y_tip, z_tip, pitch_deg, beta_deg)
    if mode == "low_top":
        if phase == "insert":
            return [
                (0.00,  75.0, 72.0, 38.0, 72.0),  # P0: approach above throat
                (0.60, 108.0, 30.0, 37.0, 72.0),  # P1: throat entry
                (1.20, 148.0, 12.0, 26.0, 72.0),  # P2: mid-vamp leveling
                (1.80, 198.0,  6.0, 11.0, 72.0),  # P3: forefoot slide
                (2.40, 235.0,  4.0,  0.0, 72.0),  # P4: seated before tail drop
                (2.80, 235.0,  4.0,  0.0,  0.0),  # P5: active tail pressed down
            ]
        else:  # withdraw (relative to insole top Z=5)
            return [
                (0.00, 235.0,  5.0,  0.0,  0.0),  # W0: deflated & release start
                (0.40, 235.0,  9.0,  0.0, 72.0),  # W1: micro-lift 4mm + active tail lift
                (1.00, 195.0, 11.0, 11.0, 72.0),  # W2: forefoot reverse
                (1.70, 145.0, 16.0, 26.0, 72.0),  # W3: mid-vamp reverse
                (2.40, 108.0, 34.0, 36.5, 72.0),  # W4: throat exit
                (3.00,  75.0, 76.0, 38.0, 72.0),  # W5: clear above collar
            ]
    else:  # high_top (125 mm collar -> steeper entry 46-48 deg)
        if phase == "insert":
            return [
                (0.00,  81.0, 82.0, 47.0, 72.0),  # P0: high-collar steep approach
                (0.60, 110.0, 31.0, 45.5, 72.0),  # P1: steep throat entry
                (1.20, 150.0, 12.0, 29.0, 72.0),  # P2: mid-vamp leveling
                (1.80, 198.0,  6.0, 12.0, 72.0),  # P3: forefoot slide
                (2.40, 235.0,  4.0,  0.0, 72.0),  # P4: seated before tail drop
                (2.80, 235.0,  4.0,  0.0,  0.0),  # P5: active tail pressed down
            ]
        else:  # withdraw
            return [
                (0.00, 235.0,  5.0,  0.0,  0.0),  # W0: deflated & release start
                (0.40, 235.0,  9.0,  0.0, 72.0),  # W1: micro-lift 4mm + active tail lift
                (1.00, 195.0, 11.0, 12.0, 72.0),  # W2: forefoot reverse
                (1.70, 148.0, 16.0, 28.5, 72.0),  # W3: mid-vamp reverse
                (2.40, 110.0, 35.0, 45.0, 72.0),  # W4: steep throat exit
                (3.00,  81.0, 86.0, 47.0, 72.0),  # W5: clear above 125mm collar
            ]


def signed_roof_clearance(g, shoe):
    """Minimum signed clearance from spine top edge to vamp roof / throat lip."""
    # Check spine_top samples against roof_z_at_y, and distance to throat lip (115, 56)
    s0, s1 = g["spine_top"]
    b0, b1 = g["spine_bot"]
    min_d = 999.0
    best_pt = s0
    best_wall = shoe.throat

    # 1. Points along spine top inside Y >= 115 (under vamp roof)
    for p in sample_seg(s0, s1, 41):
        if p[0] >= 115.0:
            rz = shoe.roof_z_at_y(p[0])
            if rz is not None:
                # Normal distance approximated by vertical gap * cos(roof_slope) or exact seg dist
                if p[1] > rz:
                    d = -(p[1] - rz)
                    w = (p[0], rz)
                else:
                    # exact distance to roof polyline
                    d_seg = 999.0
                    w_seg = (p[0], rz)
                    for i in range(len(shoe.roof_pts) - 1):
                        dd, qq = pt_seg_dist(p, shoe.roof_pts[i], shoe.roof_pts[i+1])
                        if dd < d_seg:
                            d_seg, w_seg = dd, qq
                    d, w = d_seg, w_seg
                if d < min_d:
                    min_d, best_pt, best_wall = d, p, w

    # 2. Throat lip (115, 56) vs spine_top segment
    d_th, q_th = pt_seg_dist(shoe.throat, s0, s1)
    # Check if throat lip penetrates below spine_top (above spine_bot)
    # Vector from s0 to s1 is along ub (backward-up). Normal nu points up-forward.
    u = vsub(s1, s0)
    lu = vnorm(u)
    un = (u[0]/lu, u[1]/lu)
    # upward normal to spine_top: since u goes (-cos, sin), upward normal is (sin, cos) = (u[1]/lu, -u[0]/lu)
    nu = (un[1], -un[0])
    proj_along = vdot(vsub(shoe.throat, s0), un)
    proj_norm = vdot(vsub(shoe.throat, s0), nu)
    if 0.0 <= proj_along <= lu and proj_norm < 0.0:
        d_th = proj_norm  # negative = penetration
    if d_th < min_d:
        min_d, best_pt, best_wall = d_th, q_th, shoe.throat

    return min_d, best_pt, best_wall


def signed_rear_clearance(seg, shoe):
    """Minimum signed horizontal/Euclidean clearance from a tool segment to heel rear wall (Z in [0, rim_height])."""
    p0, p1 = seg
    min_d = 999.0
    best_pt = p0
    best_wall = (10.0, shoe.rim_height)
    for p in sample_seg(p0, p1, 41):
        if 0.0 <= p[1] <= shoe.rim_height:
            ry = shoe.rear_y_at_z(p[1])
            if ry is not None:
                if p[0] < ry:
                    d = p[0] - ry  # negative = collision behind heel wall
                    w = (ry, p[1])
                else:
                    # Euclidean distance to rear_pts polyline
                    d_seg = 999.0
                    w_seg = (ry, p[1])
                    for i in range(len(shoe.rear_pts) - 1):
                        dd, qq = pt_seg_dist(p, shoe.rear_pts[i], shoe.rear_pts[i+1])
                        if dd < d_seg:
                            d_seg, w_seg = dd, qq
                    d, w = d_seg, w_seg
                if d < min_d:
                    min_d, best_pt, best_wall = d, p, w
    # Also check distance from top rim point (10, rim_height) to segment if segment passes near rim
    rim_pt = (10.0, shoe.rim_height)
    d_rim, q_rim = pt_seg_dist(rim_pt, p0, p1)
    if q_rim[1] <= shoe.rim_height + 2.0 and q_rim[0] >= 10.0:
        if d_rim < min_d:
            min_d, best_pt, best_wall = d_rim, q_rim, rim_pt
    return min_d, best_pt, best_wall


def signed_neck_throat_clearance(g, shoe):
    """Clearance from neck_front segment to throat lip (115, 56)."""
    f0, f1 = g["neck_front"]
    d, q = pt_seg_dist(shoe.throat, f0, f1)
    # If neck front crosses past Y=115 at Z=56, negative
    for p in sample_seg(f0, f1, 41):
        if abs(p[1] - 56.0) < 2.0 and p[0] > 115.0:
            d = min(d, 115.0 - p[0])
    return d, q, shoe.throat


def evaluate(mode, phase, tool, spline_type="pchip", dt=0.02):
    shoe = ShoeCavity(78.0 if mode == "low_top" else 125.0, mode)
    wps = get_waypoints(mode, phase)
    ts = [w[0] for w in wps]
    cls = PchipInterpolator if spline_type == "pchip" else CubicSplineNotAKnot
    fy = cls(ts, [w[1] for w in wps])
    fz = cls(ts, [w[2] for w in wps])
    fp = cls(ts, [w[3] for w in wps])
    fb = cls(ts, [w[4] for w in wps])

    t_blade = tool.t_insert if phase == "insert" else tool.t_withdraw
    floor_z = 0.0 if phase == "insert" else shoe.insole_thickness

    t_end = ts[-1]
    n_steps = int(round(t_end / dt)) + 1
    frames = []
    mins = {
        "roof": (999.0, 0),
        "floor": (999.0, 0),
        "toe": (999.0, 0),
        "heel_spine": (999.0, 0),
        "heel_tail": (999.0, 0),
        "neck_heel": (999.0, 0),
        "neck_throat": (999.0, 0),
        "valve_rim": (999.0, 0),
    }

    for idx in range(n_steps):
        t = min(t_end, idx * dt)
        y, z, pitch, beta = fy(t), fz(t), fp(t), fb(t)
        g = tool.geometry(y, z, pitch, beta, t_blade)

        d_roof, p_roof, w_roof = signed_roof_clearance(g, shoe)
        d_floor = min(g["spine_bot"][0][1], g["spine_bot"][1][1], g["tail_bot"][1][1]) - floor_z
        d_toe = shoe.inner_length - max(g["spine_bot"][0][0], g["spine_top"][0][0])

        # Spine vs heel (check both bottom & top edges of spine)
        ds1, ps1, ws1 = signed_rear_clearance(g["spine_bot"], shoe)
        ds2, ps2, ws2 = signed_rear_clearance(g["spine_top"], shoe)
        if ds1 <= ds2:
            d_hs, p_hs, w_hs = ds1, ps1, ws1
        else:
            d_hs, p_hs, w_hs = ds2, ps2, ws2

        # Active tail vs heel
        dt1, pt1, wt1 = signed_rear_clearance(g["tail_bot"], shoe)
        dt2, pt2, wt2 = signed_rear_clearance(g["tail_top"], shoe)
        if dt1 <= dt2:
            d_ht, p_ht, w_ht = dt1, pt1, wt1
        else:
            d_ht, p_ht, w_ht = dt2, pt2, wt2

        # Neck back vs heel
        d_nh, p_nh, w_nh = signed_rear_clearance(g["neck_back"], shoe)

        # Neck front vs throat
        d_nt, p_nt, w_nt = signed_neck_throat_clearance(g, shoe)

        # Valve clearance above rim
        d_vr = g["valve_bot_z"] - shoe.rim_height

        rec = {
            "t": t, "y": y, "z": z, "pitch": pitch, "beta": beta,
            "roof": (d_roof, p_roof, w_roof),
            "floor": d_floor,
            "toe": d_toe,
            "heel_spine": (d_hs, p_hs, w_hs),
            "heel_tail": (d_ht, p_ht, w_ht),
            "neck_heel": (d_nh, p_nh, w_nh),
            "neck_throat": (d_nt, p_nt, w_nt),
            "valve_rim": d_vr,
        }
        frames.append(rec)

        vals = {
            "roof": d_roof, "floor": d_floor, "toe": d_toe,
            "heel_spine": d_hs, "heel_tail": d_ht,
            "neck_heel": d_nh, "neck_throat": d_nt, "valve_rim": d_vr
        }
        for k, v in vals.items():
            if v < mins[k][0]:
                mins[k] = (v, idx)

    return frames, mins, wps


if __name__ == "__main__":
    tool = ToolModelV22(l_front=130.0, l_rear=70.0, neck_len=160.0, neck_width=18.0, neck_tilt_deg=16.0)
    for mode in ("low_top", "high_top"):
        for phase in ("insert", "withdraw"):
            frames, mins, _ = evaluate(mode, phase, tool, "pchip", 0.02)
            _, mins_cs, _ = evaluate(mode, phase, tool, "cubic", 0.02)
            print(f"\n=== {mode.upper()} | {phase.upper()} (V2.2: 130/70/160, tilt=16 deg) ===")
            for k in ("roof", "floor", "toe", "heel_spine", "heel_tail", "neck_heel", "neck_throat", "valve_rim"):
                val, idx = mins[k]
                f = frames[idx]
                print(f"  {k:12s}: {val:+7.2f} mm @ t={f['t']:.2f}s (Y={f['y']:.1f}, Z={f['z']:.1f}, th={f['pitch']:.1f}, b={f['beta']:.1f})")
            print(f"  cubic_floor : {mins_cs['floor'][0]:+7.2f} mm (vs PCHIP {mins['floor'][0]:+7.2f} mm)")
