import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("assets/arm.xml")
data = mujoco.MjData(model)

for step in range(500):
    data.ctrl[0] = 1.0  # Apply motor torque to swing the arm
    mujoco.mj_step(model, data)

# Tell MuJoCo to compute internal body/joint interaction forces
mujoco.mj_rnePostConstraint(model, data)

# cfrc_int[1] holds [Torque_X, Torque_Y, Torque_Z, Force_X, Force_Y, Force_Z]
world_force = data.cfrc_int[1][3:]

# Rotate world force into the link's own local coordinate system
R = data.xmat[1].reshape(3, 3)
local_force = R.T @ world_force
print("Local Force on Link (N):", np.round(local_force, 2))