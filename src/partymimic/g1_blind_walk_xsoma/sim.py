"""Native MuJoCo flat scene and explicit motor control for XSoma BlindWalk v2."""

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

from partymimic.g1.g1_constants import G1_JOINT_NAMES

from .config import ACTION_CLIP, ACTION_SCALE, CHECKPOINT, DEFAULT_Q, EFFORT, KD, KP, PHYSICS_DT, ROBOT_XML, SUBSTEPS
from .policy import XSomaPolicy


def flat_model():
    world = mujoco.MjSpec()
    world.copy_during_attach = True
    world.option.timestep = PHYSICS_DT
    world.option.iterations = 100
    world.option.ls_iterations = 50
    world.option.ccd_tolerance = 1e-6
    headlight = world.visual.headlight
    headlight.ambient = [.40, .40, .42]
    headlight.diffuse = [.32, .32, .32]
    headlight.specular = [.06] * 3
    key = world.worldbody.add_light(name="key", pos=[0, 0, 5], dir=[-.45, .60, -1],
                                    diffuse=[.72, .69, .65], specular=[.12] * 3, castshadow=False)
    fill = world.worldbody.add_light(name="fill", pos=[0, 0, 5], dir=[.65, -.4, -.8],
                                     diffuse=[.23, .26, .30], specular=[0.] * 3, castshadow=False)
    key.type = fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    sky = [.78, .84, .90]
    world.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                      width=64, height=64, rgb1=sky, rgb2=sky)
    world.visual.rgba.fog = [*sky, 1.]
    world.visual.map.fogstart, world.visual.map.fogend = 4., 14.
    world.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                      width=256, height=256, rgb1=[.48, .54, .60], rgb2=[.58, .64, .70])
    ground = world.add_material(name="ground", texuniform=True, texrepeat=[1, 1], specular=.05)
    ground.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    world.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05],
                             material="ground", contype=2, conaffinity=1, friction=[.7, .005, .001],
                             solimp=[.99, .99, .01, .5, 2], solref=[.001, 1])

    # Use XSoma's inertias and torque motors. The visual STL files are identical in mjlab.
    robot = mujoco.MjSpec.from_file(str(ROBOT_XML))
    robot.meshdir = str(G1_XML.parent / "assets")
    for sensor in list(robot.sensors):
        robot.delete(sensor)
    soles = {pair.geomname1 for pair in robot.pairs}
    for pair in list(robot.pairs):
        robot.delete(pair)
    for geom in robot.geoms:
        if geom.contype == geom.conaffinity == 1:
            geom.conaffinity = 2
        if geom.name in soles:
            # Sole contacts take priority over the floor. Opposite feet also collide in blind_walk_v2.
            geom.priority, geom.condim = 1, 3
            geom.friction = [.8, .005, .0001]
            geom.solref, geom.solimp = [.01, 1], [.9, .95, .001, .5, 2]
            own, other = (4, 8) if geom.name.startswith("left") else (8, 4)
            geom.contype |= own
            geom.conaffinity |= other
    world.attach(robot, frame=world.worldbody.add_frame(), prefix="robot/")
    model = world.compile()
    joints = [model.joint(i).name.removeprefix("robot/") for i in range(1, model.njnt)]
    if joints != G1_JOINT_NAMES or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30)):
        raise ValueError("XSoma requires G1 SDK joint and motor order")
    return model


class XSomaSim:
    def __init__(self, checkpoint=CHECKPOINT):
        self.policy = XSomaPolicy(checkpoint).eval()
        self.model = flat_model()
        self.data = mujoco.MjData(self.model)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = [0., 0., .8, 1., 0., 0., 0.]
        self.data.qpos[7:] = DEFAULT_Q
        self.last_action = torch.zeros(1, 29)
        self.frame = 0
        mujoco.mj_forward(self.model, self.data)

    @torch.inference_mode()
    def step(self, command):
        data = self.data
        qpos = torch.from_numpy(data.qpos).float()[None]
        qvel = torch.from_numpy(data.qvel).float()[None]
        obs = self.policy.observation(qpos, qvel, self.last_action, command, self.frame)
        self.last_action = self.policy(obs)
        action = self.last_action[0].numpy()
        if not np.isfinite(action).all():
            raise ValueError("XSoma produced a non-finite action")
        # Only the PD target is clipped. The next observation uses the raw network output.
        target = DEFAULT_Q + ACTION_SCALE * np.clip(action, -ACTION_CLIP, ACTION_CLIP)
        for _ in range(SUBSTEPS):
            tau = KP * (target - data.qpos[7:].astype(np.float32)) - KD * data.qvel[6:].astype(np.float32)
            data.ctrl[:] = np.clip(tau, -EFFORT, EFFORT)
            mujoco.mj_step(self.model, data)
        mujoco.mj_forward(self.model, data)
        self.frame += 1
