import os
import subprocess
import gmsh
import mujoco
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

# --- SETTINGS ---
CCX_PATH = os.path.abspath("solver/ccx.exe")
XML_PATH = "assets/arm.xml"
TARGET_VOLUME_FRACTION = 0.45  # Keep 45% of original material (55% weight reduction)
ITERATIONS = 25                # Number of SIMP optimization steps
FILTER_RADIUS = 0.025          # Spatial smoothing radius (meters) to prevent checkerboarding

# Robot arm link dimensions
ARM_LENGTH = 0.40
SHOULDER_R_OUTER = 0.042
SHOULDER_R_INNER = 0.016
WRIST_R_OUTER = 0.028
WRIST_R_INNER = 0.011
ARM_THICKNESS = 0.036

os.makedirs("build", exist_ok=True)

# =====================================================================
# 1. EXTRACT PEAK DYNAMIC LOAD FROM MUJOCO
# =====================================================================
def get_mujoco_load():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    peak_force = np.zeros(3)
    max_mag = 0.0

    for step in range(500):
        # Moderate control torque so the arm swings realistically
        data.ctrl[0] = 0.4 * np.sin(step * 0.02)
        mujoco.mj_step(model, data)
        mujoco.mj_rnePostConstraint(model, data)

        world_force = data.cfrc_int[1][3:].copy()
        mag = np.linalg.norm(world_force)
        if mag > max_mag:
            max_mag = mag
            R = data.xmat[1].reshape(3, 3)
            peak_force = R.T @ world_force

    print(f"[1/4] Peak Local Load Extracted from MuJoCo (N): {np.round(peak_force, 2)}")
    return peak_force

# =====================================================================
# 2. GENERATE ROBOT-ARM 3D TETRAHEDRAL MESH WITH GMSH
# =====================================================================
def generate_mesh():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    y0 = -ARM_THICKNESS / 2.0
    dy = ARM_THICKNESS

    # Shoulder hub (x=0), Wrist hub (x=ARM_LENGTH), and connecting beam body
    c_sh = gmsh.model.occ.addCylinder(0.0, y0, 0.0, 0.0, dy, 0.0, SHOULDER_R_OUTER)
    c_wr = gmsh.model.occ.addCylinder(ARM_LENGTH, y0, 0.0, 0.0, dy, 0.0, WRIST_R_OUTER)

    # Tapered web connecting the shoulder and wrist hubs
    pts = [
        gmsh.model.occ.addPoint(0.0, y0, -SHOULDER_R_OUTER),
        gmsh.model.occ.addPoint(ARM_LENGTH, y0, -WRIST_R_OUTER),
        gmsh.model.occ.addPoint(ARM_LENGTH, y0,  WRIST_R_OUTER),
        gmsh.model.occ.addPoint(0.0, y0,  SHOULDER_R_OUTER),
    ]
    lines = [
        gmsh.model.occ.addLine(pts[0], pts[1]),
        gmsh.model.occ.addLine(pts[1], pts[2]),
        gmsh.model.occ.addLine(pts[2], pts[3]),
        gmsh.model.occ.addLine(pts[3], pts[0]),
    ]
    loop = gmsh.model.occ.addCurveLoop(lines)
    face = gmsh.model.occ.addPlaneSurface([loop])
    ext = gmsh.model.occ.extrude([(2, face)], 0.0, dy, 0.0)
    web_vol = [tag for dim, tag in ext if dim == 3][0]

    # Fuse shoulder, wrist, and tapered web into one solid arm link
    fused, _ = gmsh.model.occ.fuse([(3, c_sh)], [(3, c_wr), (3, web_vol)])

    # Cut bearing bores at shoulder and wrist
    hole_sh = gmsh.model.occ.addCylinder(0.0, y0 - 0.01, 0.0, 0.0, dy + 0.02, 0.0, SHOULDER_R_INNER)
    hole_wr = gmsh.model.occ.addCylinder(ARM_LENGTH, y0 - 0.01, 0.0, 0.0, dy + 0.02, 0.0, WRIST_R_INNER)
    gmsh.model.occ.cut(fused, [(3, hole_sh), (3, hole_wr)])

    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.014)
    gmsh.model.mesh.generate(3)

    _, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords.reshape(-1, 3)
    _, _, elem_nodes = gmsh.model.mesh.getElements(dim=3)
    tets = elem_nodes[0].reshape(-1, 4).astype(int)
    gmsh.finalize()

    # Fixed nodes on the inside of the shoulder bearing bore
    r_sh = np.sqrt(coords[:, 0] ** 2 + coords[:, 2] ** 2)
    fixed_nodes = [i + 1 for i, r in enumerate(r_sh) if r <= SHOULDER_R_INNER + 0.0025]

    # Load nodes on the inside of the wrist bearing bore
    r_wr = np.sqrt((coords[:, 0] - ARM_LENGTH) ** 2 + coords[:, 2] ** 2)
    load_nodes = [i + 1 for i, r in enumerate(r_wr) if r <= WRIST_R_INNER + 0.0025]

    # Compute volume and centroid for every tetrahedral element
    p0, p1, p2, p3 = coords[tets[:, 0] - 1], coords[tets[:, 1] - 1], coords[tets[:, 2] - 1], coords[tets[:, 3] - 1]
    centroids = 0.25 * (p0 + p1 + p2 + p3)
    vols = np.abs(np.einsum('ij,ij->i', p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0

    # Identify non-designable joint collar elements (locked solid at density = 1.0)
    cr_sh = np.sqrt(centroids[:, 0] ** 2 + centroids[:, 2] ** 2)
    cr_wr = np.sqrt((centroids[:, 0] - ARM_LENGTH) ** 2 + centroids[:, 2] ** 2)
    solid_mask = (cr_sh <= SHOULDER_R_INNER + 0.011) | (cr_wr <= WRIST_R_INNER + 0.009)

    print(f"[2/4] Robot Arm Mesh Generated: {len(coords)} nodes, {len(tets)} elements")
    return coords, tets, fixed_nodes, load_nodes, centroids, vols, solid_mask

# =====================================================================
# 3. RUN CALCULIX FEA & PARSE ELEMENT ENERGIES
# =====================================================================
def solve_fea(coords, tets, fixed_nodes, load_nodes, densities, force_vec, E0=70e9):
    job_prefix = "build/opt_step"
    E_min = 1e-6 * E0
    fx, fy, fz = force_vec / len(load_nodes)

    with open(f"{job_prefix}.inp", "w") as f:
        f.write("*NODE\n")
        for i, (x, y, z) in enumerate(coords, 1):
            f.write(f"{i}, {x:.5f}, {y:.5f}, {z:.5f}\n")

        for i, n in enumerate(tets, 1):
            f.write(f"*ELEMENT, TYPE=C3D4, ELSET=E_{i}\n{i}, {n[0]}, {n[1]}, {n[2]}, {n[3]}\n")
            E_eff = E_min + (densities[i - 1] ** 3) * (E0 - E_min)
            f.write(f"*MATERIAL, NAME=M_{i}\n*ELASTIC\n{E_eff:.4e}, 0.33\n")
            f.write(f"*SOLID SECTION, ELSET=E_{i}, MATERIAL=M_{i}\n")

        f.write(f"*ELSET, ELSET=ALL, GENERATE\n1, {len(tets)}, 1\n")

        f.write("*NSET, NSET=FIX\n")
        for k in range(0, len(fixed_nodes), 10):
            f.write(", ".join(map(str, fixed_nodes[k:k + 10])) + "\n")

        f.write("*STEP\n*STATIC\n*BOUNDARY\nFIX, 1, 3, 0.0\n*CLOAD\n")
        for nid in load_nodes:
            f.write(f"{nid}, 1, {fx:.4f}\n{nid}, 2, {fy:.4f}\n{nid}, 3, {fz:.4f}\n")
        f.write("*EL PRINT, ELSET=ALL\nENER\n*END STEP\n")

    res = subprocess.run([CCX_PATH, job_prefix], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CalculiX Error (code {res.returncode}):\n{res.stdout}\n{res.stderr}")

    ener = np.zeros(len(tets))
    parsing = False
    with open(f"{job_prefix}.dat", "r") as f:
        for line in f:
            if "internal energy density" in line.lower():
                parsing = True
                continue
            if parsing:
                parts = line.split()
                if len(parts) >= 3 and parts[0].isdigit():
                    ener[int(parts[0]) - 1] = float(parts[2])
                elif not parts and np.any(ener > 0):
                    break
    return ener

# =====================================================================
# 4. MAIN OPTIMIZATION LOOP & 3D STL EXPORT
# =====================================================================
def main():
    if not os.path.exists(CCX_PATH):
        raise FileNotFoundError(f"CalculiX solver not found at: {CCX_PATH}")

    peak_force = get_mujoco_load()
    coords, tets, fixed_nodes, load_nodes, centroids, vols, solid_mask = generate_mesh()

    tree = cKDTree(centroids)
    neighbors_list = tree.query_ball_tree(tree, r=FILTER_RADIUS)
    filter_weights = []
    for i, nbrs in enumerate(neighbors_list):
        dists = np.linalg.norm(centroids[nbrs] - centroids[i], axis=1)
        w = np.maximum(0.0, FILTER_RADIUS - dists)
        filter_weights.append((nbrs, w / np.sum(w)))

    densities = np.full(len(tets), TARGET_VOLUME_FRACTION)
    densities[solid_mask] = 1.0  # Lock joint collars solid

    print("[3/4] Starting SIMP Topology Optimization Loop...")
    for it in range(ITERATIONS):
        ener_density = solve_fea(coords, tets, fixed_nodes, load_nodes, densities, peak_force)
        total_compliance = np.sum(ener_density * vols)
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
            d_new[solid_mask] = 1.0  # Keep joint collars untouched
            if np.sum(d_new * vols) > TARGET_VOLUME_FRACTION * np.sum(vols):
                l1 = lmid
            else:
                l2 = lmid
        densities = d_new
        print(f"   Iter {it+1:02d}/{ITERATIONS} | Structural Compliance: {total_compliance:.6f} J")

    # Export smooth robot-arm STL
    cells = np.hstack([np.full((len(tets), 1), 4), tets - 1]).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(len(tets), 10), coords)
    grid.cell_data["density"] = densities

    solid_part = (
        grid.threshold(0.48, scalars="density")
        .extract_surface()
        .smooth_taubin(n_iter=60, pass_band=0.05)
    )
    out_stl = "build/optimized_robot_link.stl"
    solid_part.save(out_stl)
    print(f"[4/4] Done! Optimized robot arm saved to: {out_stl}")

    # Clean metallic preview (no black tetrahedral wireframe)
    pl = pv.Plotter(window_size=[1100, 650])
    pl.set_background("white")
    pl.add_mesh(solid_part, color="#5D8AA8", smooth_shading=True, metallic=0.6, roughness=0.35)
    pl.add_axes()
    pl.view_isometric()
    pl.show()

if __name__ == "__main__":
    main()
