"""blender -b --factory-startup --python export_mblab.py : MB-Lab templates -> templates.npz (faces and materials)."""
import bpy, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
p = os.path.expandvars(r"%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons\MB-Lab-master\data\humanoid_library.blend")
out = {}
for s in ("male", "female"):
    with bpy.data.libraries.load(p) as (a, b): b.objects = ["MBLab_human_" + s]
    o = b.objects[0]; m = o.data; m.calc_loop_triangles()
    out[s + "_V"] = np.array([v.co for v in m.vertices]); out[s + "_T"] = np.array([t.vertices for t in m.loop_triangles])
    out[s + "_mat"] = np.array([t.material_index for t in m.loop_triangles])
    out[s + "_ls"] = np.array([q.loop_start for q in m.polygons]); out[s + "_ln"] = np.array([q.loop_total for q in m.polygons]); out[s + "_lv"] = np.array([l.vertex_index for l in m.loops])
    print("TEMPLATE", s, len(m.vertices), len(m.loop_triangles), "matrix identity", np.allclose(np.array(o.matrix_world), np.eye(4)))
np.savez(H + "/templates.npz", **out)
