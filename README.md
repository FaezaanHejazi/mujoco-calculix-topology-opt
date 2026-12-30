# MuJoCo–CalculiX Robot Arm Topology Optimization

Automated closed-loop pipeline that extracts peak dynamic joint loads from **MuJoCo**, runs **SIMP topology optimization** via **CalculiX (`ccx`)** on a **Gmsh** tetrahedral robot arm mesh, smooths the resulting geometry in **PyVista**, and verifies actuator torque reduction back in **MuJoCo**.

## Optimized Robot Arm Link
![Optimized Robot Arm Link](docs/optimized_link_render.png)

## Convergence & Actuator Torque Comparison
![Optimization Results](docs/optimization_results.png)

## Pipeline Overview
1. **Dynamic Load Extraction (`MuJoCo`):** Simulates a single-link robot arm (`assets/arm.xml`) under sinusoidal control to extract the peak local reaction force.
2. **Parametric CAD & Meshing (`Gmsh`):** Generates a tapered robot arm link with cylindrical shoulder and wrist bearing hubs (`0.40 m` length, `0.036 m` thickness).
3. **SIMP Topology Optimization (`CalculiX`):** Iteratively updates element densities (`TARGET_VOLUME_FRACTION = 0.45`, `ITERATIONS = 25`) while locking both joint collars solid (`density = 1.0`).
4. **Post-Processing & Verification (`PyVista` + `MuJoCo`):** Applies Taubin surface smoothing, renders the metallic link with bearing pins, exports `build/smooth_robot_link.stl`, and compares baseline (`2.00 kg`) vs. optimized (`0.90 kg`) closed-loop actuator torque.

## Repository Structure
* `run_optimization.py` — Full load extraction, Gmsh meshing, CalculiX SIMP loop, and STL export.
* `generate_portfolio_visuals.py` — Generates `docs/optimized_link_render.png` and `docs/optimization_results.png`.
* `verify_closed_loop.py` — Closed-loop torque verification comparing baseline and optimized links.
* `test_mujoco.py` / `test_fea.py` — Standalone sanity checks for MuJoCo and CalculiX.
* `assets/arm.xml` — MuJoCo robot arm model definition.

## Prerequisites
* Python packages: `mujoco`, `gmsh`, `numpy`, `scipy`, `pyvista`, `matplotlib`
* Local CalculiX solver placed at `solver/ccx.exe` (excluded from Git via `.gitignore`)

## Usage
```bash
# 1. Sanity checks
python test_mujoco.py
python test_fea.py

# 2. Run topology optimization and export STL
python run_optimization.py

# 3. Generate portfolio renders and comparison plots
python generate_portfolio_visuals.py

# 4. Run closed-loop verification
python verify_closed_loop.py
