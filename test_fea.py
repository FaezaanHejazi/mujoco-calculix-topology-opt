import os
import sys
import subprocess
import gmsh
import numpy as np

# Point Windows to Conda's Library\bin folder so ccx.exe finds its DLLs
conda_bin = os.path.join(sys.prefix, "Library", "bin")
env = os.environ.copy()
env["PATH"] = conda_bin + os.pathsep + env.get("PATH", "")

# 1. Generate a coarse 3D box mesh (0.4m x 0.04m x 0.06m)
gmsh.initialize()
gmsh.model.occ.addBox(0, -0.02, -0.03, 0.4, 0.04, 0.06)
gmsh.model.occ.synchronize()
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.02)
gmsh.model.mesh.generate(3)

node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
coords = node_coords.reshape(-1, 3)
_, _, elem_nodes = gmsh.model.mesh.getElements(dim=3)
tets = elem_nodes[0].reshape(-1, 4).astype(int)
gmsh.finalize()

# 2. Find nodes at x=0 (wall mount) and x=0.4 (tip load)
fixed_nodes = [i + 1 for i, c in enumerate(coords) if c[0] < 1e-4]
load_nodes = [i + 1 for i, c in enumerate(coords) if c[0] > 0.399]

# 3. Write CalculiX .inp text file
with open("build/test.inp", "w") as f:
    f.write("*NODE\n")
    for i, (x, y, z) in enumerate(coords, 1):
        f.write(f"{i}, {x:.5f}, {y:.5f}, {z:.5f}\n")

    f.write("*ELEMENT, TYPE=C3D4, ELSET=ALL\n")
    for i, n in enumerate(tets, 1):
        f.write(f"{i}, {n[0]}, {n[1]}, {n[2]}, {n[3]}\n")

    f.write("*MATERIAL, NAME=ALUM\n*ELASTIC\n70e9, 0.33\n")
    f.write("*SOLID SECTION, ELSET=ALL, MATERIAL=ALUM\n")
    f.write("*NSET, NSET=FIX\n" + ", ".join(map(str, fixed_nodes)) + "\n")

    f.write("*STEP\n*STATIC\n*BOUNDARY\nFIX, 1, 3, 0.0\n*CLOAD\n")
    for nid in load_nodes:
        f.write(f"{nid}, 3, {-70.0 / len(load_nodes):.4f}\n")
    f.write("*EL PRINT, ELSET=ALL\nENER\n*END STEP\n")

ccx_path = os.path.abspath("solver/ccx.exe")
subprocess.run([ccx_path, "build/test"], check=True)
print("FEA Complete! Check build/test.dat for results.")
print("FEA Complete! Check build/test.dat for results.")