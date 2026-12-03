"""Closed-loop landing with camera-relative feedback and a shared oracle baseline."""
import numpy as np

from contact_landing import PAD_HEIGHT
from contact_physics import FEET
from vision_target import CameraCalibration, RelativePadTracker, rotation_from_state


G = 9.81


def landing_action(altitude, velocity, rotation, offset_xy, plane_height=PAD_HEIGHT, *, descent_scale=1.):
    """Use the same control law for visual and true-relative observations."""
    clearance = altitude - plane_height - .10
    foot_clearance = altitude - plane_height + (FEET @ rotation[2]).min()
    lateral_speed = np.linalg.norm(velocity[:2])
    if offset_xy is None:
        planar = -3.6 * velocity[:2]
        descent = 0.
    else:
        predicted_error = np.max(np.abs(offset_xy - .35 * velocity[:2]))
        protected_height = max(0., predicted_error - .10) + .28 * max(0., lateral_speed - .18)
        descent = -min(.95, .15 + 1.65 * max(0., clearance))
        descent *= np.clip((clearance - protected_height + .03) / .08, 0., 1.)
        if descent_scale != 1.:
            # Preserve the cruise descent and taper the near-pad speed target.
            near_pad = np.clip((.32 - clearance) / .26, 0., 1.)
            descent *= 1. - (1. - descent_scale) * near_pad
        planar = 5.2 * offset_xy - 3.6 * velocity[:2]
        if predicted_error < .10 and lateral_speed < .10:
            # Stop asking for horizontal force as aligned feet approach the pad.
            planar = planar * np.clip((clearance - .10) / .15, 0., 1.)
    settling = foot_clearance <= .002 and abs(velocity[2]) < .10 and lateral_speed < .12
    if settling:
        force = np.array([0., 0., 8.2])
    else:
        force = np.r_[np.clip(planar, -2.8, 2.8), max(2., G + 5. * (descent - velocity[2]))]
    force_norm = np.linalg.norm(force)
    rates = 11. * (rotation.T @ np.cross(rotation[:, 2], force / force_norm))
    rates[2] -= 2. * np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.clip(np.r_[(force_norm - G) / (2 * G), rates / 6.], -1., 1.).astype(np.float32)


class VisualLanding:
    def __init__(self, env, descent_scale=1.):
        sensor = env.envs.sceneManager.agents[0][0]._sensors["color"]
        self.tracker = RelativePadTracker(CameraCalibration.from_sensor(sensor), PAD_HEIGHT,
                                          env.envs.dynamics.ctrl_dt)
        self.descent_scale = descent_scale
        self.diagnostics = []

    def __call__(self, env, obs):
        state = obs["state"][0]
        rotation = rotation_from_state(state)
        detection, offset = self.tracker.update(obs["color"][0], state, rotation)
        self.diagnostics.append((detection, None if offset is None else offset.copy()))
        return landing_action(state[2], state[7:10], rotation, offset, descent_scale=self.descent_scale)[None]


def oracle_landing(env, obs, descent_scale=1.):
    state = obs["state"][0]
    return landing_action(state[2], state[7:10], rotation_from_state(state),
                          np.asarray(env.pad_xy) - state[:2], descent_scale=descent_scale)[None]
