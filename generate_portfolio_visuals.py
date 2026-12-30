import os
import mujoco
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from run_optimization import (
    CCX_PATH, TARGET_VOLUME_FRACTION, ITERATIONS, FILTER_RADIUS,
    ARM_LENGTH, SHOULDER_R_INNER, WRIST_R_INNER, ARM_THICKNESS,
    get_mujoco_load, generate_mesh, solve_fea
)

os.makedirs("docs", exist_ok=True)
os.makedirs("build", exist_ok=True)

# 1. Run Optimization & Record Compliance History
peak_force = get_mujoco_load()
coords, tets, fixed_nodes, load_nodes, centroids, vols, solid_mask = generate_mesh()

tree = cKDTree(centroids)
neighbors_list = tree.query_ball_tree(tree, r=FILTER_RADIUS)
filter_weights = [
    (nbrs, np.maximum(0.0, FILTER_RADIUS - np.linalg.norm(centroids[nbrs] - centroids[i], axis=1)))
    for i, nbrs in enumerate(neighbors_list)
]
filter_weights = [(nbrs, w / np.sum(w)) for nbrs, w in filter_weights]

densities = np.full(len(tets), TARGET_VOLUME_FRACTION)
densities[solid_mask] = 1.0
compliance_history = []

for it in range(ITERATIONS):
    ener_density = solve_fea(coords, tets, fixed_nodes, load_nodes, densities, peak_force)
    total_compliance = np.sum(ener_density * vols)
    compliance_history.append(total_compliance)

    unpenalized_energy = (ener_density * vols) / (densities ** 3 + 1e-9)
    dc = -3.0 * (densities ** 2) * unpenalized_energy
    dc_smooth = np.array([
        np.sum(w * densities[nbrs] * dc[nbrs]) / max(densities[i], 1e-3)
        for i, (nbrs, w) in enumerate(filter_weights)
    ])

    l1, l2, move = 0.0, 1e9, 0.2
    while (l2 - l1) / (l1 + l2 + 1e-12) > 1e-3:
        lmid = 0.5 * (l1 + l2)
        d_new = np.clip(
            densities * np.sqrt(np.maximum(0.0, -dc_smooth) / (vols * lmid + 1e-12)),
            np.maximum(0.001, densities - move),
            np.minimum(1.0, densities + move)
        )
        d_new[solid_mask] = 1.0
        if np.sum(d_new * vols) > TARGET_VOLUME_FRACTION * np.sum(vols):
            l1 = lmid
        else:
            l2 = lmid
    densities = d_new

# 2. Save Smooth STL & Studio-Lit Robot Arm Render
cells = np.hstack([np.full((len(tets), 1), 4), tets - 1]).ravel()
grid = pv.UnstructuredGrid(cells, np.full(len(tets), 10), coords)
grid.cell_data["density"] = densities

smooth_mesh = (
    grid.threshold(0.48, scalars="density")
    .extract_surface()
    .smooth_taubin(n_iter=60, pass_band=0.05)
)
smooth_stl_path = os.path.abspath("build/smooth_robot_link.stl")
smooth_mesh.save(smooth_stl_path)

# Build machined steel bearing pins inside shoulder & wrist bores for visual context
sh_pin = pv.Cylinder(center=(0.0, 0.0, 0.0), direction=(0, 1, 0), radius=SHOULDER_R_INNER * 0.92, height=ARM_THICKNESS + 0.012)
wr_pin = pv.Cylinder(center=(ARM_LENGTH, 0.0, 0.0), direction=(0, 1, 0), radius=WRIST_R_INNER * 0.92, height=ARM_THICKNESS + 0.012)

plotter = pv.Plotter(off_screen=True, window_size=[1400, 800])
plotter.set_background("white")
plotter.add_mesh(smooth_mesh, color="#4A90E2", show_edges=False, smooth_shading=True, metallic=0.55, roughness=0.35)
plotter.add_mesh(sh_pin, color="#2C3E50", smooth_shading=True, metallic=0.85, roughness=0.25)
plotter.add_mesh(wr_pin, color="#2C3E50", smooth_shading=True, metallic=0.85, roughness=0.25)
plotter.add_axes()
plotter.view_isometric()
plotter.camera.zoom(1.15)
plotter.screenshot("docs/optimized_link_render.png")
plotter.close()

# 3. Run Closed-Loop Torque Comparison
def get_torque_trace(use_optimized: bool):
    if not use_optimized:
        model = mujoco.MjModel.from_xml_path("assets/arm.xml")
    else:
        spec = mujoco.MjSpec.from_file("assets/arm.xml")
        spec.add_mesh(name="opt_link", file=smooth_stl_path)
        body = spec.body("link1")
        body.geoms[0].type = mujoco.mjtGeom.mjGEOM_MESH
        body.geoms[0].meshname = "opt_link"
        body.geoms[0].pos = [0, 0, 0]
        body.geoms[0].mass = 2.0 * TARGET_VOLUME_FRACTION
        model = spec.compile()

    data = mujoco.MjData(model)
    times, torques = [], []
    for step in range(500):
        t = step * model.opt.timestep
        target_angle = 0.8 * np.sin(step * 0.02)
        data.ctrl[0] = 2.0 * (target_angle - data.qpos[0]) - 0.2 * data.qvel[0]
        mujoco.mj_step(model, data)
        times.append(t)
        torques.append(abs(data.actuator_force[0]))
    return np.array(times), np.array(torques)

t, tau_orig = get_torque_trace(use_optimized=False)
_, tau_opt = get_torque_trace(use_optimized=True)

# 4. Generate Dual-Panel Matplotlib Figure
plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

iters = np.arange(1, ITERATIONS + 1)
ax1.plot(iters, compliance_history, marker="o", linewidth=2, color="#2E86C1")
ax1.set_title("SIMP Topology Optimization Convergence", fontsize=12, fontweight="bold")
ax1.set_xlabel("Optimization Iteration")
ax1.set_ylabel("Total Structural Compliance (J)")
ax1.grid(True, linestyle="--", alpha=0.6)

ax2.plot(t, tau_orig, label="Baseline Solid Link (2.00 kg)", linewidth=2, color="#E74C3C")
ax2.plot(t, tau_opt, label="Topology-Optimized Link (0.90 kg)", linewidth=2, linestyle="--", color="#27AE60")
ax2.set_title("Closed-Loop Joint Actuator Torque (MuJoCo)", fontsize=12, fontweight="bold")
ax2.set_xlabel("Simulation Time (s)")
ax2.set_ylabel("Actuator Torque Magnitude (Nm)")
ax2.legend(frameon=True)
ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("docs/optimization_results.png")
print("Saved portfolio visuals to docs/optimized_link_render.png and docs/optimization_results.png")
