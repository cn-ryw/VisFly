"""Matched-capacity actors for the raw and relative observation experiments."""
import numpy as np
import torch
from torch import nn

from contact_landing import PAD_HEIGHT
from vision_target import CameraCalibration, RelativePadTracker, rotation_from_state


class LandingInputs:
    def __init__(self, env, variant):
        self.variant = variant
        self.trackers = []
        if variant == "relative":
            sensor = env.envs.sceneManager.agents[0][0]._sensors["color"]
            camera = CameraCalibration.from_sensor(sensor)
            self.trackers = [
                RelativePadTracker(camera, PAD_HEIGHT, env.envs.dynamics.ctrl_dt)
                for _ in range(env.num_envs)
            ]

    def reset_done(self, agents):
        if self.trackers:
            for agent in agents:
                self.trackers[agent].reset()

    def __call__(self, obs, rotations=None):
        state = obs["state"]
        if self.variant == "raw":
            return {"features": np.column_stack((state, obs["target"])).astype(np.float32), "color": obs["color"]}

        if rotations is None:
            rotations = rotation_from_state(state)
        tracked = np.zeros((len(state), 5), dtype=np.float32)
        for i, tracker in enumerate(self.trackers):
            detection, offset = tracker.update(obs["color"][i], state[i], rotations[i])
            if offset is not None:
                tracked[i] = (*offset, 1., detection.offset_xy is not None, tracker.age / tracker.max_age)
            else:
                tracked[i, -1] = 1.
        return {"features": np.column_stack((state[:, 2:], tracked)).astype(np.float32)}


class LandingActor(nn.Module):
    def __init__(self, variant, *, mask_absolute_xy=False):
        super().__init__()
        self.variant = variant
        self.mask_absolute_xy = mask_absolute_xy
        if mask_absolute_xy and variant != "raw":
            raise ValueError("Only raw observations contain absolute horizontal coordinates")
        if variant == "raw":
            self.color = nn.Sequential(
                nn.Conv2d(3, 8, 5, stride=4), nn.ReLU(),
                nn.Conv2d(8, 8, 3, stride=2), nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            )
            self.encoder = nn.Sequential(nn.Linear(143, 64), nn.ReLU())
        elif variant == "relative":
            self.encoder = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        else:
            raise ValueError(f"Unknown observation variant: {variant}")
        self.action = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 4))

    def forward(self, features, color=None):
        if self.mask_absolute_xy:
            features = torch.cat((torch.zeros_like(features[:, :2]), features[:, 2:]), dim=1)
        if color is not None:
            features = torch.cat((features, self.color(color.float() / 255.)), dim=1)
        return self.action(self.encoder(features)).tanh()

    @torch.inference_mode()
    def predict(self, observation):
        device = next(self.parameters()).device
        return self(**{name: torch.as_tensor(value, device=device) for name, value in observation.items()}).cpu().numpy()
