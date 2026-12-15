"""
Robot 2 bánh tự cân bằng, chân là cơ cấu bốn khâu A-B-C-D (mô hình phẳng, đối xứng 2 bên).

Hệ toạ độ suy rộng   q = [s, theta, phi]
  s     : vị trí tâm bánh xe theo phương x (m), bánh lăn không trượt
  theta : góc nghiêng thân, DƯƠNG = nghiêng về phía trước (rad)
  phi   : góc hông (thân - đùi AB), đo từ phương thẳng đứng hướng xuống, DƯƠNG = đùi quay ra sau
Đầu vào  u = [tau_w, tau_h]   (tổng 2 bên)
  tau_w : mô-men động cơ bánh (dương = đẩy robot tiến)
  tau_h : mô-men động cơ hông (dương = tăng phi)
"""
import numpy as np
import sympy as sp
from scipy.linalg import solve_continuous_are
from scipy.optimize import brentq

# ----------------------------------------------------------------------------------
# 1. Ký hiệu
# ----------------------------------------------------------------------------------
th, ph, ps, ps1, ps2 = sp.symbols('th ph ps ps1 ps2', real=True)
sd, thd, phd = sp.symbols('sd thd phd', real=True)
(lt, ls, lc, Dx, Dy, l4, r, g, mb, bx, by, Ib, mt, ms, m4, mw, Iw, sc, Is, Irw, Irh) = sp.symbols(
    'lt ls lc Dx Dy l4 r g mb bx by Ib mt ms m4 mw Iw sc Is Irw Irh', real=True)
PSYM = [lt, ls, lc, Dx, Dy, l4, r, g, mb, bx, by, Ib, mt, ms, m4, mw, Iw, sc, Is, Irw, Irh]
PNAMES = ['lt', 'ls', 'lc', 'Dx', 'Dy', 'l4', 'r', 'g', 'mb', 'bx', 'by', 'Ib', 'mt', 'ms', 'm4', 'mw', 'Iw', 'sc', 'Is', 'Irw', 'Irh']


# ---- Thông số động cơ RobStride RS02 (theo datasheet các nhà bán: Seeed, openelab, aifitlab) ----
RS02 = dict(mass=0.405, tau_rated=6.0, tau_peak=17.0, w_noload=410 * 2 * np.pi / 60, ratio=7.75,
            diam=0.0785, Irefl=1.8e-3)   # Irefl: QUÁN TÍNH rotor quy đổi ra trục ra (ƯỚC LƯỢNG, datasheet không công bố)


def default_params():
    """Hình học theo tỉ lệ hình vẽ (1 px = 1.5 mm). Khối lượng/quán tính là TỔNG của 2 bên.
    4 động cơ RS02: 2 chiếc ở hông (nằm trong thân, tại A), 2 chiếc ở bánh (đặt tại W, gắn lên cẳng chân)."""
    p = dict(lt=0.23, ls=0.23, lc=0.06, Dx=-0.057, Dy=0.1125, r=0.075, g=9.81)
    mot = RS02['mass']
    # thân: khung + pin + mạch (1.6 kg) + 2 động cơ hông
    p.update(mb=1.6 + 2 * mot, bx=0.0, by=0.055, Ib=0.0135)
    p.update(mt=0.16, m4=0.08)
    # cẳng chân = thanh nhôm 0.2 kg (khối tâm ở giữa W-C) + 2 động cơ bánh dồn tại W
    m_link, m_mot = 0.20, 2 * mot
    c_link, c_mot = (p['ls'] - p['lc']) / 2, p['ls']
    ms = m_link + m_mot
    sc = (m_link * c_link + m_mot * c_mot) / ms
    I_link = m_link * (p['ls'] + p['lc']) ** 2 / 12 + m_link * (sc - c_link) ** 2
    I_mot = m_mot * (sc - c_mot) ** 2 + 0.5 * m_mot * (RS02['diam'] / 2) ** 2
    p.update(ms=ms, sc=sc, Is=I_link + I_mot)
    # bánh (không gồm động cơ): 2 x 0.25 kg, đĩa đặc
    p.update(mw=0.50, Iw=0.5 * 0.50 * p['r'] ** 2)
    # quán tính rotor quy đổi: bánh (2 động cơ) và hông (2 động cơ)
    p.update(Irw=2 * RS02['Irefl'], Irh=2 * RS02['Irefl'])
    # chiều dài khâu 4 được chọn để cơ cấu khép kín đúng tại cấu hình trong hình (phi0 = 47.4 deg, bánh nằm ngay dưới A)
    phi0 = np.deg2rad(47.4)
    B = p['lt'] * np.array([-np.sin(phi0), -np.cos(phi0)])
    W = np.array([0.0, -2 * p['lt'] * np.cos(phi0)])
    u = (W - B) / p['ls']
    C = B - p['lc'] * u
    p['l4'] = float(np.linalg.norm(C - np.array([p['Dx'], p['Dy']])))
    p['phi0'] = float(phi0)
    return p


def pvec(p):
    return [p[n] for n in PNAMES]


# ----------------------------------------------------------------------------------
# 2. Động học vòng kín: psi(phi) = góc cẳng chân (trong hệ thân)
# ----------------------------------------------------------------------------------
_B = sp.Matrix([-lt * sp.sin(ph), -lt * sp.cos(ph)])
_v = _B - sp.Matrix([Dx, Dy])
_vn = sp.sqrt(_v.dot(_v))
_k = (_v.dot(_v) + lc ** 2 - l4 ** 2) / (2 * lc)
_psi = sp.atan2(_v[1], _v[0]) + sp.acos(_k / _vn)
_psi_f = sp.lambdify((ph, lt, ls, lc, Dx, Dy, l4), [_psi, sp.diff(_psi, ph), sp.diff(_psi, ph, 2)], 'numpy')


def psi_all(phi, p):
    """trả về psi, dpsi/dphi, d2psi/dphi2"""
    return _psi_f(phi, p['lt'], p['ls'], p['lc'], p['Dx'], p['Dy'], p['l4'])


def leg_points(phi, p):
    """toạ độ A,B,C,D,W trong hệ thân (x ra trước, y lên trên)"""
    psi = psi_all(phi, p)[0]
    B = p['lt'] * np.array([-np.sin(phi), -np.cos(phi)])
    u = np.array([np.cos(psi), np.sin(psi)])
    W = B + p['ls'] * u
    C = B - p['lc'] * u
    return dict(A=np.zeros(2), B=B, C=C, D=np.array([p['Dx'], p['Dy']]), W=W)


# ----------------------------------------------------------------------------------
# 3. Phương trình Lagrange (sinh bằng sympy)
# ----------------------------------------------------------------------------------
def _build():
    u = sp.Matrix([sp.cos(ps), sp.sin(ps)])
    B = _B
    Wb = B + ls * u
    C = B - lc * u
    D = sp.Matrix([Dx, Dy])
    pts = {'body': sp.Matrix([bx, by]), 'thigh': B / 2, 'shank': B + sc * u, 'l4': (C + D) / 2}
    mass = {'body': mb, 'thigh': mt, 'shank': ms, 'l4': m4}
    R = sp.Matrix([[sp.cos(th), sp.sin(th)], [-sp.sin(th), sp.cos(th)]])   # thân -> thế giới (quay thuận chiều kim đồng hồ theta)

    def Dt(f):
        return thd * sp.diff(f, th) + phd * (sp.diff(f, ph) + ps1 * sp.diff(f, ps))

    rel = {k: R * (v - Wb) for k, v in pts.items()}       # vị trí so với tâm bánh xe, hệ thế giới
    Cph = C.diff(ph) + ps1 * C.diff(ps)
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    w4 = cross(C - D, Cph) / l4 ** 2
    omega = {'body': -thd, 'thigh': -thd - phd, 'shank': -thd + ps1 * phd, 'l4': -thd + w4 * phd}
    inertia = {'body': Ib, 'thigh': mt * lt ** 2 / 12, 'shank': Is, 'l4': m4 * l4 ** 2 / 12}

    T = (sp.Rational(1, 2) * mw * sd ** 2 + sp.Rational(1, 2) * Iw * (sd / r) ** 2
         + sp.Rational(1, 2) * Irh * phd ** 2 + sp.Rational(1, 2) * Irw * (sd / r - thd + ps1 * phd) ** 2)
    V = 0
    for k in pts:
        vel = sp.Matrix([sd, 0]) + rel[k].applyfunc(Dt)
        T += sp.Rational(1, 2) * mass[k] * vel.dot(vel) + sp.Rational(1, 2) * inertia[k] * omega[k] ** 2
        V += mass[k] * g * (r + rel[k][1])

    qd = sp.Matrix([sd, thd, phd])
    M = sp.hessian(T, list(qd))

    def dq(f, k):  # đạo hàm toàn phần theo q_k
        if k == 0:
            return sp.zeros(*f.shape) if hasattr(f, 'shape') else 0
        if k == 1:
            return f.diff(th)
        return f.diff(ph) + ps1 * f.diff(ps) + ps2 * f.diff(ps1)

    dM = [dq(M, k) for k in range(3)]
    Mdot = sum((dM[k] * qd[k] for k in range(3)), sp.zeros(3, 3))
    h = Mdot * qd - sp.Rational(1, 2) * sp.Matrix([(qd.T * dM[i] * qd)[0] for i in range(3)])
    G = sp.Matrix([0, sp.diff(V, th), sp.diff(V, ph) + ps1 * sp.diff(V, ps)])
    px = rel['body'][0]
    Jb = sp.Matrix([1, sp.diff(px, th), sp.diff(px, ph) + ps1 * sp.diff(px, ps)])   # Jacobian của x tâm khối thân (cho lực ngoài)
    args = (th, ph, ps, ps1, ps2, sd, thd, phd) + tuple(PSYM)
    f = lambda e: sp.lambdify(args, e, 'numpy', cse=True)
    return f(M), f(h), f(G), f(Jb)


_Mf, _hf, _Gf, _Jf = _build()


class Robot:
    def __init__(self, p):
        self.p = p
        self.P = pvec(p)

    def _mats(self, x):
        _, th_, ph_, sd_, thd_, phd_ = x
        ps_, ps1_, ps2_ = psi_all(ph_, self.p)
        a = (th_, ph_, ps_, ps1_, ps2_, sd_, thd_, phd_, *self.P)
        return np.array(_Mf(*a), float), np.array(_hf(*a), float).ravel(), np.array(_Gf(*a), float).ravel(), \
            np.array(_Jf(*a), float).ravel(), ps1_

    def f(self, x, u, F=0.0):
        """x = [s, th, ph, sd, thd, phd]; u = [tau_w, tau_h]; F = lực ngang ngoài đặt tại tâm khối thân (N)"""
        M, h, G, Jb, ps1_ = self._mats(x)
        tw, tauh = u
        Q = np.array([tw / self.p['r'], -tw, tauh + tw * ps1_]) + F * Jb
        qdd = np.linalg.solve(M, Q - h - G)
        return np.concatenate([x[3:], qdd])

    def equilibrium(self, phi):
        """theta cân bằng (trọng tâm hệ nằm trên trục bánh) và mô-men hông giữ tĩnh"""
        def Gth(t):
            return self._mats([0, t, phi, 0, 0, 0])[2][1]
        t_eq = brentq(Gth, -0.6, 0.6)
        tau_h = self._mats([0, t_eq, phi, 0, 0, 0])[2][2]
        return t_eq, tau_h

    def linearize(self, phi):
        t_eq, tau_h = self.equilibrium(phi)
        x0 = np.array([0, t_eq, phi, 0, 0, 0.0])
        u0 = np.array([0.0, tau_h])
        n, m, e = 6, 2, 1e-6
        A = np.zeros((n, n)); B = np.zeros((n, m))
        for i in range(n):
            d = np.zeros(n); d[i] = e
            A[:, i] = (self.f(x0 + d, u0) - self.f(x0 - d, u0)) / (2 * e)
        for j in range(m):
            d = np.zeros(m); d[j] = e
            B[:, j] = (self.f(x0, u0 + d) - self.f(x0, u0 - d)) / (2 * e)
        return A, B, x0, u0


# ----------------------------------------------------------------------------------
# 4. LQR + gain scheduling theo góc hông
# ----------------------------------------------------------------------------------
class Scheduler:
    def __init__(self, robot, phi_grid, Qw, Rw):
        self.phi = np.asarray(phi_grid)
        self.K, self.th_eq, self.tau_eq, self.poles_ol, self.poles_cl = [], [], [], [], []
        for phi in self.phi:
            A, B, x0, u0 = robot.linearize(phi)
            P = solve_continuous_are(A, B, np.diag(Qw), np.diag(Rw))
            K = np.linalg.solve(np.diag(Rw), B.T @ P)
            self.K.append(K); self.th_eq.append(x0[1]); self.tau_eq.append(u0[1])
            self.poles_ol.append(np.linalg.eigvals(A)); self.poles_cl.append(np.linalg.eigvals(A - B @ K))
            self.ctrb_rank = np.linalg.matrix_rank(np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(6)]))
        self.K = np.array(self.K); self.th_eq = np.array(self.th_eq); self.tau_eq = np.array(self.tau_eq)

    def at(self, phi_ref):
        phi_ref = np.clip(phi_ref, self.phi[0], self.phi[-1])
        K = np.array([[np.interp(phi_ref, self.phi, self.K[:, i, j]) for j in range(6)] for i in range(2)])
        return K, np.interp(phi_ref, self.phi, self.th_eq), np.interp(phi_ref, self.phi, self.tau_eq)


# ----------------------------------------------------------------------------------
# 5. Mô phỏng phi tuyến vòng kín
# ----------------------------------------------------------------------------------
def simulate(plant, sched, scenario, x0, T=13.0, dt=0.002, sub=4, tau_max=(2.0, 10.0)):
    """plant: Robot (có thể sai khác thông số so với mô hình điều khiển). scenario(t) -> (v_ref, phi_ref, F_ext)"""
    N = int(T / dt)
    x = np.array(x0, float)
    s_ref = x[0]
    log = {k: [] for k in ['t', 'x', 'u', 'xref', 'F']}
    for i in range(N):
        t = i * dt
        v_ref, phi_ref, F = scenario(t)
        s_ref += v_ref * dt
        K, th_eq, tau_eq = sched.at(phi_ref)
        xref = np.array([s_ref, th_eq, phi_ref, v_ref, 0.0, 0.0])
        u = np.array([0.0, tau_eq]) - K @ (x - xref)
        u = np.clip(u, -np.array(tau_max), np.array(tau_max))
        log['t'].append(t); log['x'].append(x.copy()); log['u'].append(u.copy()); log['xref'].append(xref); log['F'].append(F)
        h = dt / sub
        for _ in range(sub):
            k1 = plant.f(x, u, F); k2 = plant.f(x + h / 2 * k1, u, F)
            k3 = plant.f(x + h / 2 * k2, u, F); k4 = plant.f(x + h * k3, u, F)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if abs(x[1]) > 0.9:
            log['fell_at'] = t
            break
    return {k: (np.array(v) if k != 'fell_at' else v) for k, v in log.items()}
