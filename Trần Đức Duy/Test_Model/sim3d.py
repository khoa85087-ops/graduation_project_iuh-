"""
Mô phỏng 3D robot 2 bánh chân bốn khâu (wheel-legged) bằng MuJoCo, động cơ RobStride RS02.

  python sim3d.py              # chạy kịch bản, xuất video + đồ thị
  python sim3d.py --viewer     # mở cửa sổ MuJoCo tương tác (cần máy có màn hình)

Bộ điều khiển:
  * LQR gain-scheduling (tính từ mô hình phẳng wl_model.py) cho  [s, θ, φ, ṡ, θ̇, φ̇] -> [τ_bánh, τ_hông] (tổng 2 bên)
  * Vòng yaw : chênh lệch mô-men 2 bánh (bám tốc độ quay)
  * Vòng roll: chênh lệch mô-men 2 hông (giữ thân nằm ngang)
  * Mỗi động cơ bị chặn theo đường đặc tính mô-men-tốc độ tuyến tính của RS02 (17 N·m ở 0 rpm -> 0 ở 410 rpm)
"""
import os, sys
if sys.platform.startswith('linux') and 'DISPLAY' not in os.environ:
    os.environ.setdefault('MUJOCO_GL', 'egl')   # chỉ cần khi chạy Linux không có màn hình; Windows/macOS dùng mặc định (GLFW)
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot
from wl_model import default_params, Robot, Scheduler, psi_all, leg_points, RS02

Y_LEG = 0.15          # khoảng cách từ mặt phẳng đối xứng tới mỗi chân (m)  -> vết bánh 0.30 m


# ----------------------------------------------------------------------------------
# 1. Sinh file MJCF từ thông số
# ----------------------------------------------------------------------------------
def build_xml(p):
    ph0 = p['phi0']
    psi0 = float(psi_all(ph0, p)[0])
    pt = leg_points(ph0, p)
    A, B, C, D, W = (pt[k] for k in 'ABCDW')
    u0 = np.array([np.cos(psi0), np.sin(psi0)])
    f = lambda v: f"{v[0]:.6f} 0 {v[1]:.6f}"
    Irf = RS02['Irefl']; tp = RS02['tau_peak']
    Ixx = 0.024; Iyy = p['Ib']; Izz = 0.0275            # quán tính thân (roll, pitch, yaw)
    Iy_t = p['mt'] / 2 * p['lt'] ** 2 / 12
    Iy_s = p['Is'] / 2
    Iy_w = p['Iw'] / 2
    Iy_4 = p['m4'] / 2 * p['l4'] ** 2 / 12

    def leg(side, y):
        n = side
        return f"""
      <body name="thigh_{n}" pos="0 {y} 0">
        <joint name="hip_{n}" type="hinge" axis="0 1 0" armature="{Irf}" damping="0.02" limited="true" range="-20 25"/>
        <inertial pos="{f(B/2)}" mass="{p['mt']/2}" diaginertia="{Iy_t} {Iy_t} {Iy_t}"/>
        <geom type="capsule" fromto="0 0 0 {f(B)}" size="0.013" rgba="0.35 0.42 0.85 1" contype="0" conaffinity="0"/>
        <body name="shank_{n}" pos="{f(B)}">
          <joint name="knee_{n}" type="hinge" axis="0 1 0" damping="0.003"/>
          <inertial pos="{f(p['sc']*u0)}" mass="{p['ms']/2}" diaginertia="{Iy_s} {Iy_s} {Iy_s}"/>
          <geom type="capsule" fromto="{f(-p['lc']*u0)} {f(p['ls']*u0)}" size="0.012" rgba="0.55 0.62 0.95 1" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="{f(p['ls']*u0)}" size="0.039 0.0225" euler="90 0 0" rgba="0.2 0.2 0.25 1" contype="0" conaffinity="0"/>
          <body name="wheel_{n}" pos="{f(p['ls']*u0)}">
            <joint name="wheel_{n}" type="hinge" axis="0 1 0" armature="{Irf}" damping="0.002"/>
            <inertial pos="0 0 0" mass="{p['mw']/2}" diaginertia="{Iy_w/2} {Iy_w} {Iy_w/2}"/>
            <geom name="tire_{n}" type="cylinder" size="{p['r']} 0.022" euler="90 0 0" friction="1.0 0.005 0.0001"
                  rgba="0.08 0.08 0.08 1" contype="2" conaffinity="1"/>
            <geom type="box" size="{p['r']*0.8} 0.0235 0.007" rgba="0.95 0.75 0.1 1" contype="0" conaffinity="0"/>
            <geom type="box" size="0.007 0.0235 {p['r']*0.8}" rgba="0.95 0.75 0.1 1" contype="0" conaffinity="0"/>
          </body>
        </body>
      </body>
      <body name="link4_{n}" pos="{D[0]:.6f} {y} {D[1]:.6f}">
        <joint name="d_{n}" type="hinge" axis="0 1 0" damping="0.003"/>
        <inertial pos="{f((C-D)/2)}" mass="{p['m4']/2}" diaginertia="{Iy_4} {Iy_4} {Iy_4}"/>
        <geom type="capsule" fromto="0 0 0 {f(C-D)}" size="0.009" rgba="0.35 0.7 0.35 1" contype="0" conaffinity="0"/>
      </body>"""

    xml = f"""
<mujoco model="wheel_legged_4bar_RS02">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1="0.22 0.26 0.32" rgb2="0.30 0.35 0.42"/>
    <material name="grid" texture="grid" texrepeat="12 12" texuniform="true" reflectance="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="2 -2 2" dir="-1 1 -1" diffuse="0.4 0.4 0.4"/>
    <geom name="floor" type="plane" size="60 60 0.1" material="grid" friction="1 0.005 0.0001" contype="1" conaffinity="6"/>
    <body name="base" pos="0 0 0.4">
      <freejoint name="root"/>
      <inertial pos="{p['bx']} 0 {p['by']}" mass="{p['mb']}" diaginertia="{Ixx} {Iyy} {Izz}"/>
      <geom type="box" pos="0 0 {p['by']}" size="0.095 0.105 0.075" rgba="0.2 0.45 1 0.85" contype="4" conaffinity="0"/>
      <geom type="box" pos="0.10 0 {p['by']+0.02}" size="0.008 0.05 0.02" rgba="1 0.3 0.2 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 {Y_LEG} 0" size="0.039 0.0225" euler="90 0 0" rgba="0.15 0.15 0.2 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 {-Y_LEG} 0" size="0.039 0.0225" euler="90 0 0" rgba="0.15 0.15 0.2 1" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="{D[0]:.5f} {Y_LEG} {D[1]:.5f}" size="0.01" rgba="0.3 0.8 0.3 1" contype="0" conaffinity="0"/>
      <geom type="sphere" pos="{D[0]:.5f} {-Y_LEG} {D[1]:.5f}" size="0.01" rgba="0.3 0.8 0.3 1" contype="0" conaffinity="0"/>
      {leg('L', Y_LEG)}
      {leg('R', -Y_LEG)}
    </body>
  </worldbody>
  <equality>
    <connect name="loop_L" body1="link4_L" body2="shank_L" anchor="{f(C-D)}" solref="0.003 1"/>
    <connect name="loop_R" body1="link4_R" body2="shank_R" anchor="{f(C-D)}" solref="0.003 1"/>
  </equality>
  <actuator>
    <motor name="hip_L" joint="hip_L" ctrlrange="-{tp} {tp}"/>
    <motor name="hip_R" joint="hip_R" ctrlrange="-{tp} {tp}"/>
    <motor name="wheel_L" joint="wheel_L" ctrlrange="-{tp} {tp}"/>
    <motor name="wheel_R" joint="wheel_R" ctrlrange="-{tp} {tp}"/>
  </actuator>
</mujoco>"""
    return xml


# ----------------------------------------------------------------------------------
# 2. Điều khiển 3D
# ----------------------------------------------------------------------------------
class Controller3D:
    def __init__(self, m, p, sched, kr=(30.0, 1.5), kyaw=2.0):
        self.m, self.p, self.S = m, p, sched
        self.kr, self.kyaw = kr, kyaw
        g = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.q_hip = [m.jnt_qposadr[g('hip_L')], m.jnt_qposadr[g('hip_R')]]
        self.v_hip = [m.jnt_dofadr[g('hip_L')], m.jnt_dofadr[g('hip_R')]]
        self.v_whl = [m.jnt_dofadr[g('wheel_L')], m.jnt_dofadr[g('wheel_R')]]
        self.b = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.base, self.wl, self.wr = self.b('base'), self.b('wheel_L'), self.b('wheel_R')
        self.s = 0.0; self.s_ref = 0.0
        self.res = np.zeros(6)

    def wheel_vel(self, d, bid):
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, bid, self.res, 0)
        return self.res[3:].copy()

    def state(self, d):
        R = d.xmat[self.base].reshape(3, 3)
        yaw, pitch, roll = Rot.from_matrix(R).as_euler('ZYX')
        wb = d.qvel[3:6]                                     # vận tốc góc trong hệ thân
        vw = 0.5 * (self.wheel_vel(d, self.wl) + self.wheel_vel(d, self.wr))
        v_fwd = vw[0] * np.cos(yaw) + vw[1] * np.sin(yaw)
        phi = self.p['phi0'] + 0.5 * (d.qpos[self.q_hip[0]] + d.qpos[self.q_hip[1]])
        phid = 0.5 * (d.qvel[self.v_hip[0]] + d.qvel[self.v_hip[1]])
        wz = (R @ wb)[2]
        return dict(yaw=yaw, pitch=pitch, roll=roll, wb=wb, wz=wz, v=v_fwd, phi=phi, phid=phid)

    def step(self, d, v_ref, w_ref, phi_ref, dt):
        st = self.state(d)
        self.s += st['v'] * dt; self.s_ref += v_ref * dt
        K, th_eq, tau_eq = self.S.at(phi_ref)
        x = np.array([self.s, st['pitch'], st['phi'], st['v'], st['wb'][1], st['phid']])
        xr = np.array([self.s_ref, th_eq, phi_ref, v_ref, 0.0, 0.0])
        u = np.array([0.0, tau_eq]) - K @ (x - xr)            # [tau_w, tau_h] tổng 2 bên
        t_roll = self.kr[0] * st['roll'] + self.kr[1] * st['wb'][0]
        t_yaw = self.kyaw * (w_ref - st['wz'])
        tau_h = np.array([u[1] / 2 + t_roll, u[1] / 2 - t_roll])       # [L, R]
        tau_w = np.array([u[0] / 2 - t_yaw, u[0] / 2 + t_yaw])
        # giới hạn từng động cơ theo đặc tính mô-men - tốc độ
        w0, tp = RS02['w_noload'], RS02['tau_peak']
        lim = lambda w: tp * max(0.0, 1.0 - abs(w) / w0)
        for i in range(2):
            tau_h[i] = np.clip(tau_h[i], -lim(d.qvel[self.v_hip[i]]), lim(d.qvel[self.v_hip[i]]))
            tau_w[i] = np.clip(tau_w[i], -lim(d.qvel[self.v_whl[i]]), lim(d.qvel[self.v_whl[i]]))
        d.ctrl[:] = [tau_h[0], tau_h[1], tau_w[0], tau_w[1]]
        return st, xr, np.array([tau_h[0], tau_h[1], tau_w[0], tau_w[1]])


def set_initial(m, d, p, theta0, s0=0.0):
    """đặt robot ở cấu hình tham chiếu (phi0), nghiêng theta0, bánh chạm đất"""
    mujoco.mj_resetData(m, d)
    Wb = np.array([0.0, -2 * p['lt'] * np.cos(p['phi0'])])
    c, s_ = np.cos(theta0), np.sin(theta0)
    Rw = np.array([c * Wb[0] + s_ * Wb[1], -s_ * Wb[0] + c * Wb[1]])
    xA, zA = s0 - Rw[0], p['r'] - Rw[1]
    d.qpos[0:3] = [xA, 0.0, zA + 1e-4]
    d.qpos[3:7] = [np.cos(theta0 / 2), 0.0, np.sin(theta0 / 2), 0.0]
    mujoco.mj_forward(m, d)


# ----------------------------------------------------------------------------------
# 3. Kịch bản + chạy mô phỏng
# ----------------------------------------------------------------------------------
def ramp(t, t0, t1, a, b):
    return a + (b - a) * np.clip((t - t0) / (t1 - t0), 0, 1)


def scenario(t):
    v = ramp(t, 2, 2.5, 0, .5) - ramp(t, 5.5, 6.0, 0, .5)                     # chạy tiến 0.5 m/s
    w = ramp(t, 3.5, 3.8, 0, 0.8) - ramp(t, 5.0, 5.3, 0, 0.8)                  # rẽ trái 0.8 rad/s (trong lúc chạy)
    phi = 47.4 + ramp(t, 7, 8.5, 0, 10.6) - ramp(t, 11, 12.5, 0, 20)            # nâng thân rồi hạ thân
    fx = 6.0 if 9.5 <= t < 9.6 else 0.0                                         # đẩy dọc 6 N / 0.1 s
    fy = 3.0 if 13.2 <= t < 13.3 else 0.0                                       # đẩy ngang 3 N / 0.1 s
    return v, w, np.deg2rad(phi), fx, fy


def run(T=15.0, theta_init_deg=6.0, record=True, fps=30, size=(640, 360), viewer=False, quiet=False):
    p = default_params()
    xml = build_xml(p)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    R = Robot(p)
    grid = np.deg2rad(np.arange(30, 63, 4))
    S = Scheduler(R, grid, [8, 40, 100, 4, 1, 3], [2.0, 0.2])
    th_eq0 = R.equilibrium(p['phi0'])[0]
    set_initial(m, d, p, th_eq0 + np.deg2rad(theta_init_deg))
    ctl = Controller3D(m, p, S)
    base = ctl.base
    dt_c = 0.002; n_sub = int(dt_c / m.opt.timestep)
    log = {k: [] for k in ['t', 'pitch', 'pitch_ref', 'roll', 'yaw', 'wz', 'wz_ref', 'v', 'v_ref', 'phi', 'phi_ref', 'tau', 'x', 'y', 'h']}
    frames = []
    if record:
        rend = mujoco.Renderer(m, size[1], size[0])
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        n_per_frame = int(round(1 / fps / dt_c))
    fell = None
    N = int(T / dt_c)
    for i in range(N):
        t = i * dt_c
        v_ref, w_ref, phi_ref, fx, fy = scenario(t)
        d.xfrc_applied[base, :3] = [fx, fy, 0.0]
        st, xr, tau = ctl.step(d, v_ref, w_ref, phi_ref, dt_c)
        for _ in range(n_sub): mujoco.mj_step(m, d)
        if i % 5 == 0:
            com = d.xpos[base]
            for k, v in zip(log.keys(), [t, st['pitch'], xr[1], st['roll'], st['yaw'], st['wz'], w_ref, st['v'], v_ref, st['phi'], phi_ref, tau, com[0], com[1], com[2]]):
                log[k].append(v)
        if record and i % n_per_frame == 0:
            cam.lookat[:] = d.xpos[base] + np.array([0, 0, -0.05]); cam.distance = 1.5; cam.azimuth = -50 + 0.0 * t; cam.elevation = -14
            rend.update_scene(d, camera=cam); frames.append(rend.render().copy())
        if abs(st['pitch']) > 0.9 or abs(st['roll']) > 0.7:
            fell = t; break
    out = {k: np.array(v) for k, v in log.items()}; out['fell'] = fell
    return out, frames, (m, d, p)


if __name__ == '__main__':
    if '--viewer' in sys.argv:
        import mujoco.viewer, time
        p = default_params(); m = mujoco.MjModel.from_xml_string(build_xml(p)); d = mujoco.MjData(m)
        R = Robot(p); S = Scheduler(R, np.deg2rad(np.arange(30, 63, 4)), [8, 40, 100, 4, 1, 3], [2.0, 0.2])
        set_initial(m, d, p, R.equilibrium(p['phi0'])[0] + np.deg2rad(6)); ctl = Controller3D(m, p, S)
        with mujoco.viewer.launch_passive(m, d) as vw:
            t0 = time.time(); k = 0
            while vw.is_running():
                t = d.time; v_ref, w_ref, phi_ref, fx, fy = scenario(t % 15)
                d.xfrc_applied[ctl.base, :3] = [fx, fy, 0]
                ctl.step(d, v_ref, w_ref, phi_ref, 0.002)
                for _ in range(2): mujoco.mj_step(m, d)
                vw.sync(); time.sleep(max(0, d.time - (time.time() - t0)))
    else:
        out, frames, _ = run()
        print("fell:", out['fell'])