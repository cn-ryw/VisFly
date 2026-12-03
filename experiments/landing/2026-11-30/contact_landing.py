"""The landing experiment's four-foot extension to the archived flight model."""
import copy

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from contact_physics import (
    CONTACT_EPSILON, FAILURES, FEET, HARD_IMPACT, OBSTACLE,
    OUTSIDE_PAD, OUT_OF_BOUNDS, SETTLE_COSINE, SETTLE_RATE, SETTLE_SECONDS,
    SETTLE_SPEED, solve_contact,
)
from paper_landing import STEPS, TARGET


PAD_HEIGHT = 0.0024
FLOOR_HEIGHT = 0.0
VARIANTS = ("terminal", "shaped")


def pad_bounds(center):
    x, y = center
    return np.array([x - .25, x + .25, y - .25, y + .25])


PAD_BOUNDS = pad_bounds(TARGET[:2])


def measure_surfaces(env):
    """Check the support heights and landing-square interior in the loaded mesh."""
    from utils.common import habitat_to_std, std_to_habitat

    sim = env.envs.sceneManager.scenes[0]
    center_x, center_y = env.pad_xy
    interior = [(dx, dy, PAD_HEIGHT) for dx in (-.24, 0., .24) for dy in (-.24, 0., .24)]
    exterior = [(dx, dy, FLOOR_HEIGHT) for dx, dy in ((-.5, 0.), (.5, 0.), (0., -.5), (0., .5))]
    for dx, dy, height in interior + exterior:
        x, y = center_x + dx, center_y + dy
        point, _ = std_to_habitat(torch.tensor([[x, y, 0.03]]), None)
        hit = sim.get_closest_collision_point(pt=np.asarray(point[0]), max_search_radius=0.06)
        closest, _ = habitat_to_std(np.asarray(hit.hit_pos).reshape(1, 3), None)
        if hit.is_out_bound or not np.allclose(closest[0], [x, y, height], atol=CONTACT_EPSILON):
            raise ValueError(f"Unexpected support surface at ({x}, {y}): {closest[0]}")


class ContactFlight:
    def __init__(self, airframe, pad_xy=TARGET[:2]):
        from envs.dynamics import g, z
        from utils.maths import Integrator

        self.airframe = airframe
        self.integrate = Integrator.integrate
        self.gravity = g
        self.up = z
        self.inverse_mass = 1.0 / float(airframe.m)
        self.body_inverse_inertia = airframe._inertia_inv.numpy().astype(np.float64)
        self.heights = np.array([FLOOR_HEIGHT, PAD_HEIGHT])
        self.pad_bounds = pad_bounds(pad_xy)
        self.settle_steps = round(SETTLE_SECONDS / airframe.dt)
        self.support = np.zeros((airframe.num, len(FEET)), dtype=bool)
        self.support_force = np.zeros(airframe.num)
        self.settle = np.zeros(airframe.num, dtype=np.int32)
        self.failure = np.zeros(airframe.num, dtype=np.int32)
        self.first_speed = np.full(airframe.num, np.nan)
        self.first_time = np.full(airframe.num, np.nan)
        self.substeps = np.zeros(airframe.num, dtype=np.int32)

    def __getattr__(self, name):
        return getattr(self.airframe, name)

    def reset(self, *, indices=None, **kwargs):
        state = self.airframe.reset(indices=indices, **kwargs)
        idx = slice(None) if indices is None else np.asarray(indices, dtype=np.int64)
        self.support[idx] = False
        self.support_force[idx] = 0.
        self.settle[idx] = self.failure[idx] = self.substeps[idx] = 0
        self.first_speed[idx] = self.first_time[idx] = np.nan
        return state

    def step(self, action):
        # Same motor, forces, integrator and update order as the archived flight code.
        d = self.airframe
        thrust = d._get_thrust_from_cmd(d._de_normalize(action.to(d.device)))
        for _ in range(d._interval_steps):
            d._run_motors(thrust)
            force_torque = d._B_allocation @ d._thrusts
            acceleration = d._orientation.rotate(
                self.up * force_torque[0] - d._drag_coeffs * d._orientation.inv_rotate(d._velocity) ** 2
            ) / d.m + self.gravity
            d._position, d._orientation, d._velocity, d._angular_velocity = self.integrate(
                pos=d._position, ori=d._orientation, vel=d._velocity, ori_vel=d._angular_velocity,
                acc=acceleration, tau=force_torque[1:], J=d._inertia, J_inv=d._inertia_inv,
                dt=d.dt, type=d._integrator,
            )
            self.substeps += 1
            self.update_support()
        d._orientation = d._orientation.normalize()
        d._t += d.ctrl_dt
        return d.state

    def update_support(self):
        d = self.airframe
        near = d._position[2].numpy() <= PAD_HEIGHT + 0.14
        self.support[~near] = False
        self.support_force[~near] = 0.
        self.settle[~near] = 0
        for i in np.flatnonzero(near):
            p, v, b_rate = (x[:, i].numpy().astype(np.float64)
                            for x in (d._position, d._velocity, d._angular_velocity))
            q = d._orientation
            rotation = Rotation.from_quat([q.x[i], q.y[i], q.z[i], q.w[i]]).as_matrix()
            omega = rotation @ b_rate
            was_supported = self.support[i].sum()
            support, inside, impact, failure, normal_impulse = solve_contact(
                p, rotation, v, omega, self.inverse_mass,
                rotation @ self.body_inverse_inertia @ rotation.T,
                self.pad_bounds, self.heights, self.support[i],
            )
            if not self.failure[i]:
                if was_supported >= 3 and support.any() and not inside.all():
                    failure = failure or OUTSIDE_PAD
                self.failure[i] = failure
            if np.isnan(self.first_speed[i]) and (support.any() or impact or failure in (OUTSIDE_PAD, HARD_IMPACT)):
                self.first_speed[i] = impact
                self.first_time[i] = self.substeps[i] * d.dt
            if support.any() or failure:
                d._position[:, i] = torch.as_tensor(p)
                d._velocity[:, i] = torch.as_tensor(v)
                d._angular_velocity[:, i] = torch.as_tensor(rotation.T @ omega)
            self.support[i] = support
            self.support_force[i] = normal_impulse / d.dt
            stable = (
                not self.failure[i] and inside.all() and support.sum() >= 3 and self.support_force[i] > 0.001
                and np.linalg.norm(v) <= SETTLE_SPEED and np.linalg.norm(omega) <= SETTLE_RATE
                and rotation[2, 2] >= SETTLE_COSINE
            )
            self.settle[i] = self.settle[i] + 1 if stable else 0

    def record_scene_collisions(self, env):
        points = env._collision_point.numpy()
        surface = (abs(points[:, 2] - FLOOR_HEIGHT) <= CONTACT_EPSILON) | (
            abs(points[:, 2] - PAD_HEIGHT) <= CONTACT_EPSILON
        )
        self.failure[(self.failure == 0) & env._is_out_bounds.numpy()] = OUT_OF_BOUNDS
        self.failure[(self.failure == 0) & env.is_collision.numpy() & ~surface] = OBSTACLE

    def outcome(self, index, success):
        failure = self.failure[index]
        return {
            "outcome": FAILURES[failure] if failure else ("settled" if success else "timeout"),
            "first_contact_speed_m_s": None if np.isnan(self.first_speed[index]) else float(self.first_speed[index]),
            "first_contact_time_s": None if np.isnan(self.first_time[index]) else float(self.first_time[index]),
            "settled_time_s": float(self.settle[index] * self.dt),
        }


def target_descent_velocity(position, supported, pad_xy=TARGET[:2]):
    error = torch.amax(torch.abs(position[:, :2] - position.new_tensor(pad_xy)), dim=1)
    clearance = (position[:, 2] - (PAD_HEIGHT + 0.10)).clamp_min(0)
    return torch.where((error <= 0.15) & ~supported, -clearance.clamp(0.12, 0.55), 0.)


def landing_class(legacy, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown reward variant: {variant}")

    class ContactLanding(legacy):
        def __init__(self, *, pad_xy=TARGET[:2], **kwargs):
            super().__init__(**kwargs)
            self.pad_xy = tuple(pad_xy)
            self.target = torch.tensor((*self.pad_xy, 0.))
            self.envs.dynamics = ContactFlight(self.envs.dynamics, self.pad_xy)

        def get_success(self):
            flight = self.envs.dynamics
            flight.record_scene_collisions(self.envs)
            return torch.from_numpy((flight.settle >= flight.settle_steps) & (flight.failure == 0))

        @property
        def is_collision(self):
            return torch.from_numpy(self.envs.dynamics.failure != 0)

        def get_reward(self):
            terminal = self.is_collision | ((self._step_count >= self.max_episode_steps) & ~self._success)
            terminal_reward = self._success.float() * 10. - terminal.float() * 5.
            if variant == "terminal":
                original_bonus = 2. * self._success * (10 + self.max_episode_steps - self._step_count) / (
                    1. + 2. * self.velocity.norm(dim=1)
                )
                return super().get_reward() - original_bonus + terminal_reward

            xy = self.position[:, :2]
            goal = xy.new_tensor(self.pad_xy)
            alignment = 4. * ((self.previous_xy - goal).norm(dim=1) - (xy - goal).norm(dim=1))
            flight = self.envs.dynamics
            desired_vz = target_descent_velocity(self.position, torch.from_numpy(flight.support.any(axis=1)), self.pad_xy)
            descent = -0.15 * (self.velocity[:, 2] - desired_vz).square()
            tilt = -0.05 * (1. - flight._orientation.R[2, 2])
            return alignment + descent + tilt - 0.01 + terminal_reward

        def step(self, action, is_test=False):
            self.previous_xy = self.position[:, :2].clone()
            obs, reward, done, infos = super().step(action, is_test=True)
            for i in np.flatnonzero(done):
                info = infos[i]
                success = bool(info["is_success"])
                info["landing"] = self.envs.dynamics.outcome(i, success)
                info["TimeLimit.truncated"] = info["landing"]["outcome"] == "timeout"
                info["terminal_observation"] = {
                    name: value.clone() if isinstance(value, torch.Tensor) else value.copy()
                    for name, value in info["terminal_observation"].items()
                }
            if not is_test and done.any():
                self.examine()
                obs = self.get_observation()
            return obs, reward, done, infos

    return ContactLanding


def make_contact_env(rl, variant, agents=1, render_settings=None, *, scene_path=None, pad_xy=TARGET[:2]):
    settings = {"path": scene_path or rl.scene_path}
    if render_settings is not None:
        settings["render_settings"] = render_settings
    return landing_class(rl.LandingEnv, variant)(
        num_agent_per_scene=agents, visual=True, random_kwargs=copy.deepcopy(rl.random_kwargs),
        max_episode_steps=STEPS, scene_kwargs=settings, pad_xy=pad_xy,
    )


def reference_action(env):
    """A simulator-state controller for feasibility checks and training labels."""
    flight = env.envs.dynamics
    position = env.position[0].numpy()
    velocity = env.velocity[0].numpy()
    rotation = flight._orientation.R[:, :, 0].numpy()
    offset = np.array(getattr(env, "pad_xy", TARGET[:2])) - position[:2]
    if flight.support[0].any():
        # Leave some aircraft weight on the feet during the settling interval.
        force = np.array([0., 0., 8.2])
    else:
        aligned = abs(offset).max() < .13 and np.linalg.norm(velocity[:2]) < .19
        clearance = position[2] - PAD_HEIGHT - .10
        desired_vz = -np.clip(1.3 * clearance, .13, .56) if aligned else np.clip(
            1.5 * (1.37 - position[2]), -.15, .22
        )
        planar = np.clip(4.0 * offset - 3.0 * velocity[:2], -2.2, 2.2)
        force = np.r_[planar, 9.81 + 4.0 * (desired_vz - velocity[2])]
    body_rates = 11 * (rotation.T @ np.cross(rotation[:, 2], force / np.linalg.norm(force)))
    body_rates[2] -= 2.0 * np.arctan2(rotation[1, 0], rotation[0, 0])
    collective = (np.linalg.norm(force) - 9.81) / (2.0 * 9.81)
    return np.clip(np.r_[collective, body_rates / 6.0], -1., 1.).astype(np.float32)[None]
