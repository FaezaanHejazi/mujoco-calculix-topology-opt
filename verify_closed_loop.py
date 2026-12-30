import os
import mujoco
import numpy as np
import pyvista as pv

# 1. Load the raw thresholded STL and create a smooth, organic isosurface
raw_mesh = pv.read("build/optimized_robot_link.stl")
smooth_mesh = raw_mesh.smooth_taubin(n_iter=50, pass_band=0.05)
smooth_stl_path = os.path.abspath("build/smooth_robot_link.stl")
smooth_mesh.save(smooth_stl_path)

# 2. Compute exact mass (45% volume fraction of original 2.0 kg link)
opt_mass = 2.0 * 0.45
print(f"Original Mass: 2.000 kg -> Optimized Mass: {opt_mass:.3f} kg (55.0% reduction)")

# 3. Benchmark Original vs. Optimized Arm in MuJoCo
def simulate_arm(use_optimized: bool):
    if not use_optimized:
        model = mujoco.MjModel.from_xml_path("assets/arm.xml")
    else:
        spec = mujoco.MjSpec.from_file("assets/arm.xml")
        spec.add_mesh(name="opt_link", file=smooth_stl_path)
        body = spec.body("link1")
        body.geoms[0].type = mujoco.mjtGeom.mjGEOM_MESH
        body.geoms[0].meshname = "opt_link"
        body.geoms[0].pos = [0, 0, 0]
        body.geoms[0].mass = opt_mass
        model = spec.compile()

    data = mujoco.MjData(model)
    torques = []
    for step in range(500):
        target_angle = 0.8 * np.sin(step * 0.02)
        data.ctrl[0] = 2.0 * (target_angle - data.qpos[0]) - 0.2 * data.qvel[0]
        mujoco.mj_step(model, data)
        torques.append(abs(data.actuator_force[0]))

    return np.mean(torques), np.max(torques)

orig_mean, orig_peak = simulate_arm(use_optimized=False)
opt_mean, opt_peak = simulate_arm(use_optimized=True)

print(f"Mean Joint Torque: {orig_mean:.2f} Nm -> {opt_mean:.2f} Nm ({(1 - opt_mean/orig_mean)*100:.1f}% saved)")
print(f"Peak Joint Torque: {orig_peak:.2f} Nm -> {opt_peak:.2f} Nm ({(1 - opt_peak/orig_peak)*100:.1f}% saved)")