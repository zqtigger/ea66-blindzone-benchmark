"""Simulation-side MuJoCo Studio plugin for EA66 V2.2 Insole Assembly (130/70/160 mm).

Builds the complete 3D procedural MjSpec in Python:
  - Shoe cavity (Anta EU40 / CHN250 conservative inner profile, 78 mm low-top + 125 mm high-top)
  - External constant-force tongue depressor + rear heel shoehorn guide fixture
  - EA66 V2.2 EOAT (130 mm quick-change front spine, 70 mm active hinged tail,
    160 mm 16-deg tilted neck, valve block, Orbbec Gemini 215 + LED strobe, D-bladder)
  - Free-body 3D insole driven by vacuum grasp during insertion and released onto sole
    with real MuJoCo contact physics for zero-lift withdrawal verification.
"""

import math
import os

import mujoco
import numpy as np

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'scene.xml'
)

# Table surface offset so outer sole rests cleanly on Z = 0
FLOOR_Z0 = 0.012  # 12 mm outer sole thickness -> inner footbed at Z = 0.012 m


class _Pchip:
  """Fritsch-Carlson monotone piecewise cubic Hermite interpolator."""

  def __init__(self, x, y):
    self.x = [float(v) for v in x]
    self.y = [float(v) for v in y]
    n = len(self.x)
    h = [self.x[i + 1] - self.x[i] for i in range(n - 1)]
    delta = [(self.y[i + 1] - self.y[i]) / h[i] for i in range(n - 1)]
    d = [0.0] * n
    for i in range(1, n - 1):
      if delta[i - 1] * delta[i] > 0:
        w1 = 2.0 * h[i] + h[i - 1]
        w2 = h[i] + 2.0 * h[i - 1]
        d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    if n == 2:
      d[0] = d[1] = delta[0]
    else:
      d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
      if d0 * delta[0] <= 0:
        d0 = 0.0
      elif delta[0] * delta[1] < 0 and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
      d[0] = d0
      dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (
          h[-1] + h[-2]
      )
      if dn * delta[-1] <= 0:
        dn = 0.0
      elif delta[-1] * delta[-2] < 0 and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
      d[-1] = dn
    self.h = h
    self.d = d

  def __call__(self, t: float) -> float:
    if t <= self.x[0]:
      return self.y[0]
    if t >= self.x[-1]:
      return self.y[-1]
    i = 0
    for k in range(len(self.x) - 1):
      if self.x[k] <= t <= self.x[k + 1]:
        i = k
        break
    hi = self.h[i]
    s = (t - self.x[i]) / hi
    return (
        (2 * s**3 - 3 * s**2 + 1) * self.y[i]
        + (s**3 - 2 * s**2 + s) * hi * self.d[i]
        + (-2 * s**3 + 3 * s**2) * self.y[i + 1]
        + (s**3 - s**2) * hi * self.d[i + 1]
    )


def _get_waypoints(high_top: bool, phase: str):
  if not high_top:
    if phase == 'insert':
      return [
          (0.00, 75.0, 72.0, 38.0, 72.0),
          (0.60, 108.0, 30.0, 37.0, 72.0),
          (1.20, 148.0, 12.0, 26.0, 72.0),
          (1.80, 198.0, 6.0, 11.0, 72.0),
          (2.40, 235.0, 4.0, 0.0, 72.0),
          (2.80, 235.0, 4.0, 0.0, 0.0),
      ]
    return [
        (0.00, 235.0, 5.0, 0.0, 0.0),
        (0.40, 235.0, 9.0, 0.0, 72.0),
        (1.00, 195.0, 11.0, 11.0, 72.0),
        (1.70, 145.0, 16.0, 26.0, 72.0),
        (2.40, 108.0, 34.0, 36.5, 72.0),
        (3.00, 75.0, 76.0, 38.0, 72.0),
    ]
  else:
    if phase == 'insert':
      return [
          (0.00, 81.0, 82.0, 47.0, 72.0),
          (0.60, 110.0, 31.0, 45.5, 72.0),
          (1.20, 150.0, 12.0, 29.0, 72.0),
          (1.80, 198.0, 6.0, 12.0, 72.0),
          (2.40, 235.0, 4.0, 0.0, 72.0),
          (2.80, 235.0, 4.0, 0.0, 0.0),
      ]
    return [
        (0.00, 235.0, 5.0, 0.0, 0.0),
        (0.40, 235.0, 9.0, 0.0, 72.0),
        (1.00, 195.0, 11.0, 12.0, 72.0),
        (1.70, 148.0, 16.0, 28.5, 72.0),
        (2.40, 110.0, 35.0, 45.0, 72.0),
        (3.00, 81.0, 86.0, 47.0, 72.0),
    ]


def _quat_from_x_angle(rad: float):
  """Rotation around +X axis: maps +Y toward +Z when rad > 0."""
  return [math.cos(rad / 2.0), math.sin(rad / 2.0), 0.0, 0.0]


def _add_segment_box(parent, name, y0, z0, y1, z1, width_x, thick, rgba,
                     contype=1, conaffinity=1, x_offset=0.0):
  """Add a 3D box aligned with a 2D (Y, Z) profile segment."""
  dy = y1 - y0
  dz = z1 - z0
  length = math.hypot(dy, dz)
  angle = math.atan2(dz, dy)
  ym = 0.5 * (y0 + y1)
  zm = 0.5 * (z0 + z1) + FLOOR_Z0
  parent.add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x_offset, ym, zm],
      quat=_quat_from_x_angle(angle),
      size=[width_x / 2.0, length / 2.0, thick / 2.0],
      rgba=rgba,
      contype=contype,
      conaffinity=conaffinity,
  )


class SimPlugin:
  """EA66 V2.2 3D MuJoCo simulation plugin with live PCHIP insertion & hot reload."""

  # Structural parameters (hot-rebuilt via EA66SceneConfig)
  high_top: bool = True
  l_front_mm: float = 130.0
  l_rear_mm: float = 70.0
  neck_len_mm: float = 160.0
  neck_tilt_deg: float = 16.0
  cutaway_right: bool = True

  # Playback state
  playing: bool = True
  speed: float = 1.0
  full_cycle: bool = True
  cycle_t: float = 0.0

  # EA66-WM World Model & Disturbance Injection state
  wm_enabled: bool = True
  misalign_z_mm: float = 0.0
  ood_jam_mode: bool = False
  force_spike_active: bool = False
  wm_ctrl: object = None
  wm_accum_dt: float = 0.0
  wm_delta: tuple = (0.0, 0.0, 0.0)
  wm_metrics: dict | None = None

  spec: mujoco.MjSpec | None = None
  reset_requested: bool = False


  def _read_eoat_contact_force(self, model, data) -> np.ndarray:
    """Aggregate real MuJoCo external contact force between EOAT/insole and shoe_fixture."""
    f_acc = np.zeros(3, dtype=np.float64)
    c_force = np.zeros(6, dtype=np.float64)
    fixture_id = model.body('shoe_fixture').id
    eoat_insole_bodies = {
        model.body('eoat_tcp').id,
        model.body('d_bladder').id,
        model.body('active_tail').id,
        model.body('tilted_neck').id,
        model.body('insole').id,
        model.body('insole_heel').id,
    }
    for i in range(data.ncon):
      con = data.contact[i]
      b1 = model.geom_bodyid[con.geom1]
      b2 = model.geom_bodyid[con.geom2]
      # Only count external contact against the shoe cavity / fixture (exclude internal grasp force)
      if (b1 == fixture_id and b2 in eoat_insole_bodies) or (
          b2 == fixture_id and b1 in eoat_insole_bodies
      ):
        mujoco.mj_contactForce(model, data, i, c_force)
        nrm = con.frame[:3]
        f_world = c_force[0] * nrm
        sign = 1.0 if b1 == fixture_id else -1.0
        f_acc[0] += sign * f_world[1]
        f_acc[1] += sign * f_world[2]
        f_acc[2] += 0.05 * sign * (f_world[2] - f_world[1])
    return np.clip(f_acc, -60.0, 60.0)

  def _make_splines(self):
    def mk(phase):
      wps = _get_waypoints(self.high_top, phase)
      ts = [w[0] for w in wps]
      return (
          _Pchip(ts, [w[1] for w in wps]),
          _Pchip(ts, [w[2] for w in wps]),
          _Pchip(ts, [w[3] for w in wps]),
          _Pchip(ts, [w[4] for w in wps]),
      )
    return mk('insert'), mk('withdraw')

  def build_spec(self) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = 'ea66_v22_insole_assembly'
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0.0, 0.0, -9.81]

    # Visual studio framing (crisp side-3/4 view looking from +X toward shoe)
    spec.visual.headlight.diffuse = [0.75, 0.75, 0.78]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.38]
    spec.visual.headlight.specular = [0.2, 0.2, 0.2]
    spec.visual.global_.azimuth = 20.0
    spec.visual.global_.elevation = -14.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.stat.center = [0.0, 0.13, 0.10]
    spec.stat.extent = 0.42

    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.92, 0.95, 0.98],
        rgb2=[0.78, 0.84, 0.90],
        width=256,
        height=1536,
    )
    spec.add_texture(
        name='bench_grid',
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.88, 0.90, 0.93],
        rgb2=[0.82, 0.85, 0.89],
        markrgb=[0.65, 0.70, 0.76],
        width=256,
        height=256,
    )
    bench_mat = spec.add_material(
        name='bench_mat', texrepeat=[12, 12], texuniform=True, reflectance=0.12
    )
    bench_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'bench_grid'

    spec.default.geom.friction = [0.45, 0.005, 0.002]
    spec.default.geom.condim = 4

    world = spec.worldbody
    world.add_light(
        pos=[0.6, 0.15, 1.2],
        dir=[-0.4, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
        pos=[-0.5, -0.3, 0.9],
        dir=[0.4, 0.3, -0.8],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_geom(
        name='workbench_floor',
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        material='bench_mat',
    )

    # ------------------------------------------------------------------------
    # 1. Shoe Cavity + External Expansion Fixture (Anta EU40 / CHN250)
    # ------------------------------------------------------------------------
    fixture = world.add_body(name='shoe_fixture', pos=[0.0, 0.0, 0.0])

    # Fixture base plate
    fixture.add_geom(
        name='fixture_plate',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.128, 0.003],
        size=[0.085, 0.175, 0.003],
        rgba=[0.20, 0.24, 0.30, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Sole slab (inner footbed surface at Z = FLOOR_Z0 = 0.012 m)
    fixture.add_geom(
        name='shoe_sole',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.1285, FLOOR_Z0 / 2.0],
        size=[0.044, 0.132, FLOOR_Z0 / 2.0],
        rgba=[0.18, 0.22, 0.28, 1.0],
        contype=1,
        conaffinity=1,
    )

    # Rear heel wall (0,0) -> (0,30) -> (10,78)
    _add_segment_box(fixture, 'heel_lower', 0.0, 0.0, 0.0, 0.030, 0.068, 0.006,
                     [0.25, 0.30, 0.38, 0.92])
    _add_segment_box(fixture, 'heel_upper', 0.0, 0.030, 0.010, 0.078, 0.064,
                     0.006, [0.25, 0.30, 0.38, 0.92])

    # High-top 125 mm collar red translucent envelope
    if self.high_top:
      _add_segment_box(fixture, 'hightop_heel_wall', 0.010, 0.078, 0.010, 0.125,
                       0.064, 0.005, [0.86, 0.15, 0.15, 0.45],
                       contype=2, conaffinity=2)
      # Semi-transparent high-top left side collar
      fixture.add_geom(
          name='hightop_side_left',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[-0.033, 0.062, FLOOR_Z0 + 0.1015],
          size=[0.0025, 0.052, 0.0235],
          rgba=[0.86, 0.15, 0.15, 0.30],
          contype=0,
          conaffinity=0,
      )
      if not self.cutaway_right:
        fixture.add_geom(
            name='hightop_side_right',
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.033, 0.062, FLOOR_Z0 + 0.1015],
            size=[0.0025, 0.052, 0.0235],
            rgba=[0.86, 0.15, 0.15, 0.25],
            contype=0,
            conaffinity=0,
        )

    # Vamp roof polyline: (115,56)->(145,48)->(180,40)->(215,32)->(240,24)->(257,14)
    roof = [
        (0.115, 0.056), (0.145, 0.048), (0.180, 0.040),
        (0.215, 0.032), (0.240, 0.024), (0.257, 0.014),
    ]
    for i in range(len(roof) - 1):
      w_x = 0.076 - 0.004 * i
      _add_segment_box(
          fixture, f'vamp_roof_{i}',
          roof[i][0], roof[i][1] + 0.003,
          roof[i + 1][0], roof[i + 1][1] + 0.003,
          w_x, 0.005, [0.30, 0.38, 0.48, 0.42],
          contype=2, conaffinity=2,
      )

    # Toe front wall (257, 0) -> (257, 14)
    _add_segment_box(fixture, 'toe_wall', 0.257, 0.0, 0.257, 0.016, 0.064,
                     0.006, [0.22, 0.28, 0.35, 0.90])

    # Left side wall (opaque) & right side wall (cutaway transparent)
    fixture.add_geom(
        name='side_wall_left',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.038, 0.128, FLOOR_Z0 + 0.028],
        size=[0.003, 0.128, 0.028],
        rgba=[0.24, 0.30, 0.38, 0.78],
        contype=1,
        conaffinity=1,
    )
    fixture.add_geom(
        name='side_wall_right',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.038, 0.128, FLOOR_Z0 + 0.028],
        size=[0.003, 0.128, 0.028],
        rgba=[0.24, 0.30, 0.38, 0.08 if self.cutaway_right else 0.72],
        contype=1,
        conaffinity=1,
    )

    # Throat lip critical indicator bar (red)
    fixture.add_geom(
        name='throat_lip_marker',
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        pos=[0.0, 0.115, FLOOR_Z0 + 0.056],
        quat=[0.7071, 0.0, 0.7071, 0.0],
        size=[0.0025, 0.034, 0.0],
        rgba=[0.90, 0.15, 0.15, 0.95],
        contype=0,
        conaffinity=0,
    )

    # External expansion fixture: rear shoehorn guide + front tongue depressor
    fixture.add_geom(
        name='ext_shoehorn_post',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.024, 0.055],
        size=[0.014, 0.006, 0.052],
        rgba=[0.55, 0.60, 0.68, 1.0],
        contype=0,
        conaffinity=0,
    )
    fixture.add_geom(
        name='ext_tongue_post',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.285, 0.038],
        size=[0.014, 0.006, 0.035],
        rgba=[0.55, 0.60, 0.68, 1.0],
        contype=0,
        conaffinity=0,
    )

    # ------------------------------------------------------------------------
    # 2. EA66 V2.2 End-Effector (130 mm Spine + 70 mm Active Tail + 160 mm Neck)
    # ------------------------------------------------------------------------
    l_front = self.l_front_mm / 1000.0
    l_rear = self.l_rear_mm / 1000.0
    neck_len = self.neck_len_mm / 1000.0
    neck_tilt = math.radians(self.neck_tilt_deg)

    # Kinematic carrier positioned at TCP (tip of front spine bottom)
    eoat = world.add_body(name='eoat_tcp', pos=[0.0, 0.0, FLOOR_Z0])
    eoat.add_joint(
        name='tcp_y', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0],
        range=[-0.10, 0.35],
    )
    eoat.add_joint(
        name='tcp_z', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
        range=[-0.02, 0.25],
    )
    # Positive rotation around -X pitches the spine backward-up by +pitch_deg
    eoat.add_joint(
        name='tcp_pitch', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0],
        range=[-0.2, 1.4],
    )

    # TCP red sphere marker
    eoat.add_geom(
        name='tcp_marker',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.0],
        size=[0.0032, 0, 0],
        rgba=[0.92, 0.15, 0.15, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Front rigid spine (130 mm x 18 mm x 4 mm) placed at Z = 0.010..0.014 above TCP
    # (leaves 5 mm for insole + 5 mm for deflated D-bladder underneath)
    eoat.add_geom(
        name='front_spine',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -l_front / 2.0, 0.012],
        size=[0.009, l_front / 2.0, 0.002],
        rgba=[0.05, 0.65, 0.91, 1.0],
        contype=4,
        conaffinity=1,
    )

    # Movable D-shaped unilateral silicone bladder underneath spine (Z = 0.005..0.010)
    bladder = eoat.add_body(name='d_bladder', pos=[0.0, -l_front / 2.0, 0.0075])
    bladder.add_joint(
        name='bladder_inflate',
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0, 0, -1],
        range=[0.0, 0.006],
    )
    bladder.add_geom(
        name='d_bladder_geom',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[0.017, (l_front - 0.012) / 2.0, 0.0025],
        rgba=[0.49, 0.83, 0.99, 0.92],
        contype=4,
        conaffinity=1,
    )

    # 70 mm Active Hinged Rear Tail at elbow (-l_front, 0.004)
    tail = eoat.add_body(name='active_tail', pos=[0.0, -l_front, 0.004])
    tail.add_joint(
        name='tail_beta',
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[-1, 0, 0],
        range=[-0.1, 1.5],
    )
    tail.add_geom(
        name='hinge_pin',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.0],
        quat=[0.7071, 0.0, 0.7071, 0.0],
        size=[0.003, 0.011, 0.0],
        rgba=[0.96, 0.62, 0.04, 1.0],
        contype=0,
        conaffinity=0,
    )
    tail.add_geom(
        name='active_tail_geom',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -l_rear / 2.0, 0.002],
        size=[0.009, l_rear / 2.0, 0.002],
        rgba=[0.99, 0.83, 0.30, 1.0],
        contype=4,
        conaffinity=1,
    )

    # 160 mm Extended Backward-Tilted Neck (16 deg back from +Z)
    # In eoat frame, rotating around +X by +neck_tilt tilts +Z toward -Y
    neck_body = eoat.add_body(
        name='tilted_neck',
        pos=[0.0, -l_front, 0.014],
        quat=_quat_from_x_angle(neck_tilt),
    )
    neck_body.add_geom(
        name='neck_shaft',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, neck_len / 2.0],
        size=[0.009, 0.009, neck_len / 2.0],
        rgba=[0.78, 0.83, 0.88, 1.0],
        contype=4,
        conaffinity=2,
    )
    # Valve block + pressure sensor atop 160 mm neck
    neck_body.add_geom(
        name='valve_block',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, neck_len + 0.012],
        size=[0.022, 0.021, 0.012],
        rgba=[0.20, 0.42, 0.86, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Orbbec Gemini 215 + micro LED strobe mounted offset behind/above valve
    neck_body.add_geom(
        name='camera_bracket',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.019, neck_len + 0.030],
        size=[0.005, 0.014, 0.005],
        rgba=[0.25, 0.30, 0.36, 1.0],
        contype=0,
        conaffinity=0,
    )
    neck_body.add_geom(
        name='gemini_215',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.028, neck_len + 0.038],
        size=[0.032, 0.013, 0.008],
        rgba=[0.10, 0.14, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )
    neck_body.add_geom(
        name='led_strobe',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, -0.016, neck_len + 0.032],
        size=[0.0045, 0, 0],
        rgba=[0.98, 0.80, 0.08, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Real Orbbec Gemini 215 Eye-in-Hand RGB-D camera (fovy=58 deg, pitched down toward collar)
    neck_body.add_camera(
        name='gemini_215_cam',
        pos=[0.0, -0.020, neck_len + 0.026],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.90, 0.43],
        fovy=58.0,
    )

    # Position actuators for smooth kinematic tracking
    def _add_pos_act(name, target, kp, kv):
      spec.add_actuator(
          name=name,
          target=target,
          trntype=mujoco.mjtTrn.mjTRN_JOINT,
          gaintype=mujoco.mjtGain.mjGAIN_FIXED,
          biastype=mujoco.mjtBias.mjBIAS_AFFINE,
          gainprm=[kp] + [0.0] * 9,
          biasprm=[0.0, -kp, -kv] + [0.0] * 7,
      )

    _add_pos_act('act_y', 'tcp_y', 4000.0, 120.0)
    _add_pos_act('act_z', 'tcp_z', 4000.0, 120.0)
    _add_pos_act('act_pitch', 'tcp_pitch', 600.0, 30.0)
    _add_pos_act('act_tail', 'tail_beta', 200.0, 15.0)
    _add_pos_act('act_bladder', 'bladder_inflate', 800.0, 40.0)

    # ------------------------------------------------------------------------
    # 3. Real Physical 2-Segment Articulated Flexible 3D Insole
    #    Front/midfoot (150 mm) + flexible hinged heel (98 mm) that folds up
    #    with the 70 mm active tail (beta=72 deg) during collar entry so the
    #    insole heel NEVER collides with the rear shoe wall!
    # ------------------------------------------------------------------------
    insole = world.add_body(
        name='insole', pos=[0.0, 0.178, FLOOR_Z0 + 0.080]
    )
    insole.add_freejoint(name='insole_free')
    # Front + midfoot section: extends from +20 mm ahead of TCP to -130 mm (hinge)
    # Center in insole frame is at Y = 0 (span [-0.075, +0.075] -> length 150 mm)
    insole.add_geom(
        name='insole_front',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0],
        size=[0.032, 0.075, 0.0025],
        rgba=[0.39, 0.40, 0.95, 0.94],
        density=220,
        contype=1,
        conaffinity=1,
    )
    # Flexible hinged heel section attached at rear edge (-0.075 m) of front section
    insole_heel = insole.add_body(name='insole_heel', pos=[0.0, -0.075, 0.0])
    insole_heel.add_joint(
        name='insole_flex',
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[-1, 0, 0],
        range=[-0.15, 1.45],
        stiffness=0.8,
        damping=0.05,
    )
    insole_heel.add_geom(
        name='insole_heel_geom',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.049, 0.0],
        size=[0.029, 0.049, 0.0025],
        rgba=[0.46, 0.48, 0.98, 0.94],
        density=220,
        contype=1,
        conaffinity=1,
    )

    return spec

  def _apply_kinematic_state(self, model, data, t: float):
    ins_sp, wdr_sp = self._make_splines()
    fy_i, fz_i, fp_i, fb_i = ins_sp
    fy_w, fz_w, fp_w, fb_w = wdr_sp

    carries_insole = True
    bladder_ext = 0.0
    if t <= 2.40:
      y, z, pitch, beta = fy_i(t), fz_i(t), fp_i(t), fb_i(t)
      stage = 'Stage 2: Collision-Free Insertion (PCHIP)'
      pneu = 'Vacuum ON / D-Bladder Deflated 5mm'
    elif t <= 2.80:
      y, z, pitch, beta = fy_i(t), fz_i(t), fp_i(t), fb_i(t)
      stage = 'Stage 3A: Active 70mm Tail Drop'
      pneu = 'Vacuum ON / Pressing Heel'
    elif t <= 3.40:
      u = (t - 2.80) / 0.60
      inflate = math.sin(min(1.0, u * 1.4) * math.pi * 0.5)
      y, z, pitch, beta = 235.0, 5.0, 0.0, 0.0
      bladder_ext = 0.004 * inflate
      carries_insole = False
      stage = 'Stage 3B: D-Bladder Inflate & Flatten'
      pneu = f'Vacuum OFF / Inflate +{0.08 * inflate:.2f} MPa'
    elif t <= 3.60:
      u = (t - 3.40) / 0.20
      y, z, pitch, beta = 235.0, 5.0, 0.0, 0.0
      bladder_ext = 0.004 * (1.0 - u)
      carries_insole = False
      stage = 'Stage 4A: Quick Exhaust Deflate Check'
      pneu = 'Exhausting -> Verify 5mm Deflated'
    elif t <= 6.60:
      tw = t - 3.60
      y, z, pitch, beta = fy_w(tw), fz_w(tw), fp_w(tw), fb_w(tw)
      carries_insole = False
      stage = (
          'Stage 4A: Micro-Lift 4mm + Active Tail Lift'
          if tw <= 0.40
          else 'Stage 4B: Zero-Lift Reverse Slide Out'
      )
      pneu = 'Micro-Blow Release / Deflated 5mm'
    else:
      y, z, pitch, beta = fy_w(3.0), fz_w(3.0), fp_w(3.0), 72.0
      carries_insole = False
      stage = 'Stage 5: LED Strobe Inspection (OK)'
      pneu = 'LED Strobe ON / Quality OK'

    # Apply 40 Hz EA66-WM closed-loop correction during contact insertion phase
    in_contact = (0.35 <= t <= 2.75)
    dy_mm, dz_mm, dp_deg = self.wm_delta
    if self.wm_enabled and in_contact:
      y = y + dy_mm
      z = z + dz_mm
      pitch = max(0.0, pitch + dp_deg)

    # Drive EOAT joints cleanly (exact PCHIP + EA66-WM micro-adjustment)
    y_m = y / 1000.0
    z_m = z / 1000.0
    pitch_r = math.radians(pitch)
    beta_r = math.radians(beta)

    data.ctrl[0] = y_m
    data.ctrl[1] = z_m
    data.ctrl[2] = pitch_r
    data.ctrl[3] = beta_r
    data.ctrl[4] = bladder_ext

    # Keep kinematic carrier tightly locked to PCHIP reference
    data.qpos[0] = y_m
    data.qpos[1] = z_m
    data.qpos[2] = pitch_r
    data.qpos[3] = bladder_ext
    data.qpos[4] = beta_r
    data.qvel[0:5] = 0.0

    # Insole vacuum grasp during Stages 2 & 3A; released onto real sole physics at 3B+
    insole_qadr = model.jnt_qposadr[model.joint('insole_free').id]
    insole_vadr = model.jnt_dofadr[model.joint('insole_free').id]
    flex_qadr = model.jnt_qposadr[model.joint('insole_flex').id]
    flex_vadr = model.jnt_dofadr[model.joint('insole_flex').id]
    if carries_insole:
      # Front section (150 mm) spans from +20 mm ahead of TCP to -130 mm (hinge),
      # so its center sits 55 mm behind TCP along spine, 2.5 mm above TCP.
      ub_y, ub_z = -math.cos(pitch_r), math.sin(pitch_r)
      nu_y, nu_z = math.sin(pitch_r), math.cos(pitch_r)
      iy = y_m + 0.055 * ub_y + 0.0025 * nu_y
      iz = FLOOR_Z0 + z_m + 0.055 * ub_z + 0.0025 * nu_z
      data.qpos[insole_qadr : insole_qadr + 3] = [0.0, iy, iz]
      data.qpos[insole_qadr + 3 : insole_qadr + 7] = [
          math.cos(pitch_r / 2.0), -math.sin(pitch_r / 2.0), 0.0, 0.0
      ]
      # Heel section folds up smoothly with the 70 mm active tail to clear rear wall
      data.qpos[flex_qadr] = beta_r
      data.qvel[insole_vadr : insole_vadr + 6] = 0.0
      data.qvel[flex_vadr] = 0.0
    elif t <= 3.45:
      # Seat flat onto footbed (front center Y=180 mm, heel Y=105..7 mm, toe Y=255 mm)
      data.qpos[insole_qadr : insole_qadr + 3] = [0.0, 0.180, FLOOR_Z0 + 0.0026]
      data.qpos[insole_qadr + 3 : insole_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
      data.qpos[flex_qadr] = 0.0
      data.qvel[insole_vadr : insole_vadr + 6] = 0.0
      data.qvel[flex_vadr] = 0.0

    # Compute live valve clearance above rim
    rim_mm = 125.0 if self.high_top else 78.0
    elb_z = z + (self.l_front_mm * math.sin(pitch_r) + 14.0 * math.cos(pitch_r))
    gamma = math.radians(self.neck_tilt_deg - pitch)
    valve_z = elb_z + self.neck_len_mm * math.cos(gamma)

    return stage, pneu, y, z, pitch, beta, (not carries_insole), valve_z - rim_mm

