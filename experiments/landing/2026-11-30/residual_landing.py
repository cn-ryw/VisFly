"""Bounded learned collective-thrust correction for the relative visual controller."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from contact_landing import PAD_HEIGHT
from contact_physics import FEET
from relative_policy import LandingInputs
from vision_target import rotation_from_state
from visual_servo import landing_action


MAX_BRAKING_SCALE = .35
REFERENCE_IMPACT_SPEED = .19
REFERENCE_DECELERATION = .415


@dataclass(frozen=True)
class BrakingBatch:
    features: np.ndarray
    controls: np.ndarray
    thrust_margin: np.ndarray
    rotations: np.ndarray

    def apply(self, correction):
        commands = self.controls.copy()
        commands[:, 0] += self.thrust_margin * np.clip(correction, 0., 1.)
        return commands


class BrakingGuidance:
    def __init__(self, env):
        self.inputs = LandingInputs(env, "relative")

    def reset_done(self, agents):
        self.inputs.reset_done(agents)

    def __call__(self, obs):
        state = obs["state"]
        rotations = rotation_from_state(state)
        features = self.inputs(obs, rotations)["features"]
        controls = np.empty((len(state), 4), dtype=np.float32)
        thrust_margin = np.zeros(len(state), dtype=np.float32)
        for agent, (row, rotation, estimate) in enumerate(zip(state, rotations, features[:, 11:])):
            offset = estimate[:2] if estimate[2] else None
            altitude, velocity = row[2], row[7:10]
            base = landing_action(altitude, velocity, rotation, offset)
            controls[agent] = base
            if offset is not None and altitude < PAD_HEIGHT + .42:
                limit = landing_action(altitude, velocity, rotation, offset, descent_scale=MAX_BRAKING_SCALE)
                thrust_margin[agent] = max(0., limit[0] - base[0])
        return BrakingBatch(features, controls, thrust_margin, rotations)


def reference_fraction(features, rotations):
    """Raise thrust when projected foot speed leaves too little braking distance."""
    altitude = features[:, 0]
    # Training labels use foot kinematics computed from the observed vehicle state.
    arms = FEET @ rotations.transpose(0, 2, 1)
    world_rates = (rotations @ features[:, 8:11, None]).squeeze(2)
    foot_velocity = features[:, None, 5:8] + np.cross(world_rates[:, None], arms)
    downward = -foot_velocity[:, :, 2].min(axis=1)
    lateral = np.linalg.norm(foot_velocity[:, :, :2], axis=2).max(axis=1)
    clearance = (altitude - PAD_HEIGHT + arms[:, :, 2].min(axis=1)).clip(0.)
    vertical_allowance = np.maximum(.09 ** 2, REFERENCE_IMPACT_SPEED ** 2 - lateral ** 2)
    allowed_approach = np.sqrt(vertical_allowance + 2. * REFERENCE_DECELERATION * clearance)
    excess = np.maximum(0., downward - allowed_approach)
    return np.clip(.24 + 2.75 * excess, 0., 1.).astype(np.float32)


class BrakingActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(16, 48), nn.SiLU(),
            nn.Linear(48, 48), nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(-1).sigmoid()

    @torch.inference_mode()
    def predict(self, features):
        device = next(self.parameters()).device
        return self(torch.as_tensor(features, device=device)).cpu().numpy()
