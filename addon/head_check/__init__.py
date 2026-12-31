"""Head Proportion Check: 3D View > Sidebar (N) > Head Check."""
import importlib, os, time
import bpy, mathutils
import numpy as np
from . import align, common, deform, measure, shape

for _m in (common, deform, align, measure, shape): importlib.reload(_m)     # so updating works without restarting Blender

HERE = os.path.dirname(__file__)
ATTR = "HeadCheck"
TURN = {'-Y': 0, 'X': -90, 'Y': 180, '-X': 90}     # rotation that makes the face look along -Y
PREVIEW = "Head Check points"
GROUPS = 8                                          # 8 x 1,024 points, predictions averaged
BORDER = 0.75                                       # borderline zone above the limit, in standard deviations
SHAPE_OK, SHAPE_BAD, SHAPE_LOST = 2.0, 3.5, 8.0     # mm that 95% of the head stays within; real people score 1.0-1.5
GREY, PINK, BLUE = np.array([.62, .62, .62]), np.array([.95, .22, .42]), np.array([.07, .16, .62])
RESULT, CACHE = {}, {}


def is_mesh(self, o): return o.type == 'MESH' and o.name != PREVIEW


def read_object(o, dg, base=False):
    e = o if base else o.evaluated_get(dg); m = e.data if base else e.to_mesh()
    v = np.empty(len(m.vertices) * 3, "f"); m.vertices.foreach_get("co", v)
    m.calc_loop_triangles()
    t = np.empty(len(m.loop_triangles) * 3, "i"); m.loop_triangles.foreach_get("vertices", t)
    M = np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    if not base: e.to_mesh_clear()
    return v, t.reshape(-1, 3)


def looks_like_eye(o, head):
    """Small compared with the head object and inside its bounding box."""
    box = lambda q: np.array([q.matrix_world @ mathutils.Vector(c) for c in q.bound_box])
    e, h = box(o), box(head); c = e.mean(0)
    return np.ptp(e, axis=0).max() < 0.25 * np.ptp(h, axis=0).max() and (c > h.min(0)).all() and (c < h.max(0)).all()


def turn(front):
    a = np.radians(TURN[front]); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ray_test(objects, dg, A, t):
    """hit(point, direction) in the training frame, cast against the real objects."""
    I, L = np.linalg.inv(A), []
    for o in objects:
        M = np.linalg.inv(np.array(o.matrix_world)); B = M[:3, :3] @ I
        L.append((o.evaluated_get(dg), B, M[:3, 3] - B @ t))

    def hit(p, d): return any(e.ray_cast(B @ p + c, B @ d)[0] for e, B, c in L)
    return hit


def state(x, limit):
    """0 = normal, 1 = borderline, 2 = outside the normal human range. x and limit in standard deviations."""
    return 2 if abs(x) > limit + BORDER else 1 if abs(x) > limit else 0


SPOT_OK, SPOT_BAD = 2.5, 4.0                         # mm, worst place on the face; 99% of real people stay below 2.1


def spot_state(q): return 2 if q > SPOT_BAD else 1 if q > SPOT_OK else 0


def shape_state(q): return 2 if q > SHAPE_BAD else 1 if q > SHAPE_OK else 0


def spread(X, C, v, sigma, cell=.003):
    """Values v at points C, blended smoothly onto the points X. Works per 3 mm cell, so a million vertices stay fast."""
    key = np.round(X / cell).astype(np.int64); near = ((X > C.min(0) - .03) & (X < C.max(0) + .03)).all(1); out = np.zeros(len(X))
    if not near.any(): return out
    u, inv = np.unique(key[near], axis=0, return_inverse=True); q = np.empty(len(u))
    for i in range(0, len(u), 2000):
        d2 = ((u[i:i + 2000, None] * cell - C) ** 2).sum(-1); w = np.exp(-.5 * d2 / sigma ** 2); q[i:i + 2000] = (w @ v) / (w.sum(1) + .05)
    out[near] = q[inv.ravel()]; return out


def tint(a):
    """-1 .. 1 -> blue .. grey .. pink"""
    h = np.clip(np.abs(a), 0, 1)[:, None]; return np.c_[GREY * (1 - h) + np.where(a[:, None] > 0, PINK, BLUE) * h, np.ones(len(a))]


def colours(X, s):
    """X: points in the training frame. Shape: sticks out / sunk in. Proportions: too big / too small."""
    R = RESULT
    if s.show == 'SHAPE':
        d = R["res"]; v = np.sign(d) * np.clip((np.abs(d) - 1.) / 5., 0, 1); v[~R["mask"]] = 0; return tint(1.2 * spread(X, R["model"], v, .004))
    a = np.zeros(len(X))
    for z, i in zip(R["z"], measure.INFO):
        q = state(z, s.limit)
        if q:
            for n in i[7]:
                b = np.exp(-.5 * ((X - R["marks"][n]) ** 2).sum(1) / (.016 if i[4] == 1 else .008) ** 2) * np.sign(z) * (1 if q == 2 else .55); a = np.where(np.abs(b) > np.abs(a), b, a)
    return tint(a * 1.2)


def set_colours(m, c):
    a = m.color_attributes.get(ATTR) or m.color_attributes.new(ATTR, 'FLOAT_COLOR', 'POINT')
    m.color_attributes.active_color = a; a.data.foreach_set("color", c.astype("f").ravel()); m.update()


def show_colours(context):
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D': a.spaces.active.shading.color_type = 'VERTEX'


def run(context):
    s = context.scene.head_check; t0 = time.time()
    if not CACHE: CACHE.update(W=dict(np.load(os.path.join(HERE, "model.npz"))), S=dict(np.load(os.path.join(HERE, "ssm.npz"))))
    W, S = CACHE["W"], CACHE["S"]; ref = S["mean"].astype(float)
    dg = context.evaluated_depsgraph_get(); Vs, Ts, eyes, n = [], [], [], 0
    obs = list(dict.fromkeys(o for o in (s.head, s.eye_a, s.eye_b) if o))
    for o in obs:
        v, t = read_object(o, dg)
        if len(t): Vs.append(v); Ts.append(t + n); n += len(v)
        if o != s.head and len(v): eyes.append((v.min(0) + v.max(0)) / 2)          # real position; the origin is not used
    if not Vs: raise ValueError("The head has no faces")
    V, T = np.concatenate(Vs), np.concatenate(Ts); eyes = np.array(eyes) if len(eyes) == 2 else None; NP = common.N_POINTS
    A, t, _ = align.align(V, T, ref, turn(s.front), eyes)
    for k in range(2):                              # align, look only at the visible surface, align once more on that
        P, N = common.sample_visible(V @ A.T + t, T, NP * (GROUPS if k else 3), np.random.default_rng(k), ray_test(obs, dg, A, t))
        if k == 0: B, u, _ = align.icp_tilt(align.tree(P), P, ref, np.eye(3), np.zeros(3), 20); A, t = B @ A, B @ t + u
    fit = align.icp_tilt(align.tree(P), P, ref, np.eye(3), np.zeros(3), 0)[2]
    X = common.normalise(P.reshape(GROUPS, NP, 3))
    if int(W["normals"]): X = np.concatenate([X, N.reshape(GROUPS, NP, 3)], -1)
    q = common.numpy_predict(W, X); z = q.mean(0)[:15]; size = q.mean(0)[15] * W["sd"][15] + W["mu"][15]          # size: mm in the training frame
    if eyes is not None: z[9] = (np.linalg.norm((eyes[1] - eyes[0]) @ A.T) * 1000 / size - W["mu"][9]) / W["sd"][9]     # both eyeballs known: measured, not predicted
    model, _, res, marks, b = shape.fit(P, S)
    R = A / np.cbrt(np.linalg.det(A)) @ turn(s.front).T
    tilt = np.degrees([np.arctan2(-R[2, 1], R[2, 2]), np.arctan2(-R[1, 0], R[0, 0])])
    before = (RESULT["z"], RESULT["score"], RESULT["spot"][0]) if RESULT.get("name") == s.head.name else None
    RESULT.clear(); RESULT.update(before=before, z=z, off=z * W["sd"][:15] * measure.LIFE, usual=W["mu"][:15] * measure.LIFE, score=shape.score(res, S), spot=shape.worst_spot(res, model, S), res=res, mask=shape.face_mask(S), model=model, marks=marks, coef=b, fit=fit,
                                  name=s.head.name, verts=n, A=A, t=t, P=P, tilt=tilt, measured=eyes is not None)
    if s.paint: paint(context)
    if s.target and s.auto_preview: preview(context)
    RESULT["sec"] = time.time() - t0; return z


def paint(context):
    s = context.scene.head_check; X = read_object(s.head, None, base=True)[0] @ RESULT["A"].T + RESULT["t"]
    set_colours(s.head.data, colours(X, s)); show_colours(context)
    for o in (s.eye_a, s.eye_b):
        if o: set_colours(o.data, np.tile([*GREY, 1], (len(o.data.vertices), 1)))


def repaint(self, context):
    if "z" in RESULT and self.head and self.head.name == RESULT["name"] and self.paint and self.head.mode != 'EDIT': paint(context)


def verdict(limit):
    """(0 ok / 1 borderline / 2 denied, headline)"""
    top = max(shape_state(RESULT["score"]), spot_state(RESULT["spot"][0]), max(state(x, limit) for x in RESULT["z"]))
    if RESULT["score"] > SHAPE_LOST: return 2, "DENIED: not a natural head yet"
    return top, ("ACCEPTABLE", "BORDERLINE", "DENIED")[top]


def parts(limit, z, score, spot):
    """Both tests on their own: (shape state, proportions state, number of measurements outside the normal range)"""
    q = [state(x, limit) for x in z]; return max(shape_state(score), spot_state(spot)), max(q), sum(x > 0 for x in q)


def hint(limit, show):
    """Which colours show the problem, if the chosen ones do not."""
    a, b, _ = parts(limit, RESULT["z"], RESULT["score"], RESULT["spot"][0])
    if show == 'SHAPE' and b > a: return "See the Proportions colours"
    if show == 'PROPS' and a > b: return "See the Shape colours"


def progress(limit):
    """The previous check of the same head, to compare with."""
    if not RESULT.get("before"): return None
    z, score, spot = RESULT["before"]
    return f"Last time: {parts(limit, z, score, spot)[2]} off, shape {score:.1f} mm"


PLACES = {"forehead": "forehead", "glabella": "brow", "nasion": "nose bridge", "tip": "nose tip", "ala_l": "nostril", "ala_r": "nostril", "subnasale": "under the nose", "upper_lip": "upper lip", "stomion": "lips",
          "lower_lip": "lower lip", "corner_l": "mouth corner", "corner_r": "mouth corner", "fold": "below the lip", "chin": "chin", "menton": "chin", "eye_l": "eye", "eye_r": "eye", "cheekbone_l": "cheek", "cheekbone_r": "cheek", "jaw_l": "jaw", "jaw_r": "jaw"}


def spot_place(): return PLACES[min(PLACES, key=lambda k: np.linalg.norm(RESULT["marks"][k] - RESULT["spot"][2]) if k in RESULT["marks"] else 9)]


def next_steps(limit, count=3):
    """Biggest problems first, large shapes before details."""
    L = [(i[4], -abs(z), i[5] if z < 0 else i[6], off) for z, off, i in zip(RESULT["z"], RESULT["off"], measure.INFO) if state(z, limit)]
    return sorted(L)[:count]


def preview(context):
    """At the chosen object: the points the network received, or the closest natural head."""
    s = context.scene.head_check; P, k = RESULT["P"] if s.preview == 'POINTS' else RESULT["model"], np.cbrt(np.linalg.det(RESULT["A"]))
    r = 0.0019 if s.preview == 'POINTS' else 0.0028; O = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * r
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    c = np.array([0, -0.045, 0.26]); V = ((P - c)[:, None] + O).reshape(-1, 3) / k
    T = (F[None] + 6 * np.arange(len(P))[:, None, None]).reshape(-1, 3)
    m = bpy.data.meshes.new(PREVIEW); m.from_pydata(V.tolist(), [], T.tolist())
    set_colours(m, np.repeat(colours(P, s), 6, axis=0))
    o = bpy.data.objects.get(PREVIEW)
    if o and o.type == 'MESH':
        old = o.data; o.data = m
        if not old.users: bpy.data.meshes.remove(old)
    else: o = bpy.data.objects.new(PREVIEW, m)
    if o.name not in context.scene.objects: context.scene.collection.objects.link(o)
    o.parent = s.target; o.matrix_parent_inverse.identity(); o.matrix_basis.identity(); o.hide_select = True
    show_colours(context)


class HeadCheckProps(bpy.types.PropertyGroup):
    head: bpy.props.PointerProperty(name="Head", type=bpy.types.Object, poll=is_mesh)
    eye_a: bpy.props.PointerProperty(name="Eye", type=bpy.types.Object, poll=is_mesh, description="Optional separate eyeball")
    eye_b: bpy.props.PointerProperty(name="Eye", type=bpy.types.Object, poll=is_mesh, description="Optional separate eyeball")
    front: bpy.props.EnumProperty(name="Face looks along", items=[(a, a, "") for a in ('-Y', 'Y', 'X', '-X')], description="-Y is Blender's Front view (Numpad 1)")
    limit: bpy.props.FloatProperty(name="Normal range", default=2.5, min=1, max=5, precision=1, update=repaint, description="How far from the average adult still counts as normal, in standard deviations. Lower is stricter")
    show: bpy.props.EnumProperty(name="Colours", items=[('SHAPE', "Shape", "Pink sticks out, blue is sunk in, compared with the closest natural head. Only changes the colours: every check tests both"), ('PROPS', "Proportions", "Pink is too big, blue is too small, from the 15 measurements. Only changes the colours: every check tests both")], update=repaint)
    preview: bpy.props.EnumProperty(name="Preview", items=[('POINTS', "Tested points", "The exact points that went into the network"), ('HEAD', "Closest natural head", "The most similar head within normal human limits: a target to sculpt towards")])
    target: bpy.props.PointerProperty(name="Show at", type=bpy.types.Object, poll=lambda self, o: o.name != PREVIEW and o != self.head, description="An empty (or any object) where the tested points appear")
    auto_preview: bpy.props.BoolProperty(name="Update after every check", default=True)
    paint: bpy.props.BoolProperty(name="Colour my head", default=True, description="Colour problem areas on your own mesh (adds a colour attribute named HeadCheck)")


class HEADCHECK_OT_check(bpy.types.Operator):
    bl_idname = "headcheck.check"; bl_label = "Check head"; bl_options = {'REGISTER', 'UNDO'}
    bl_description = "Measure the chosen head and compare it with the normal range of real people"

    @classmethod
    def poll(cls, context): return context.scene.head_check.head is not None

    def execute(self, context):
        o = context.object; mode = o.mode if o else 'OBJECT'
        if mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')     # flushes sculpt/edit changes
        try: run(context)
        except Exception as e:
            self.report({'ERROR'}, f"Head check failed: {e}"); return {'CANCELLED'}
        finally:
            if mode != 'OBJECT': bpy.ops.object.mode_set(mode=mode)
        return {'FINISHED'}


class HEADCHECK_OT_pick(bpy.types.Operator):
    bl_idname = "headcheck.pick"; bl_label = "Use active object"; bl_options = {'REGISTER', 'UNDO'}
    bl_description = "Use the active object as the head, and its eye children or the other selected meshes as eyes"

    @classmethod
    def poll(cls, context): return context.object is not None and context.object.type == 'MESH'

    def execute(self, context):
        s = context.scene.head_check; s.head = context.object
        e = [c for c in s.head.children if c.type == 'MESH' and 'eye' in c.name.lower() and 'brow' not in c.name.lower() and 'lash' not in c.name.lower()][:2]
        e += [c for c in context.selected_objects if c.type == 'MESH' and c != s.head and c not in e and c.name != PREVIEW and looks_like_eye(c, s.head)]
        s.eye_a, s.eye_b = (e + [None, None])[:2]; RESULT.clear()
        return {'FINISHED'}


class HEADCHECK_OT_clear(bpy.types.Operator):
    bl_idname = "headcheck.clear"; bl_label = "Remove colours"; bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        h = context.scene.head_check.head; return h is not None and ATTR in h.data.color_attributes and h.mode == 'OBJECT'

    def execute(self, context):
        s = context.scene.head_check
        for o in (s.head, s.eye_a, s.eye_b):
            if o and ATTR in o.data.color_attributes: o.data.color_attributes.remove(o.data.color_attributes[ATTR])
        return {'FINISHED'}


class HEADCHECK_OT_preview(bpy.types.Operator):
    bl_idname = "headcheck.preview"; bl_label = "Show preview"; bl_options = {'REGISTER', 'UNDO'}
    bl_description = "Show the tested points or the closest natural head at the chosen object"

    @classmethod
    def poll(cls, context): return "P" in RESULT and context.scene.head_check.target is not None and context.mode == 'OBJECT'

    def execute(self, context):
        preview(context); return {'FINISHED'}


class HEADCHECK_OT_practice(bpy.types.Operator):
    bl_idname = "headcheck.practice"; bl_label = "Add practice head"; bl_options = {'REGISTER', 'UNDO'}
    bl_description = "Add a finished head with six sliders for trying the tool"

    @classmethod
    def poll(cls, context): return context.mode == 'OBJECT'

    def execute(self, context):
        b = np.load(os.path.join(HERE, "practice.npz")); V0, T0, part = b["V"].astype(float), b["T"], b["part"]; obs, n = [], 0
        for i, name in enumerate(("Practice head", "Practice eye A", "Practice eye B")):
            V = V0[part == i]; T = T0[(T0 >= n).all(1) & (T0 < n + len(V)).all(1)] - n; n += len(V)
            m = bpy.data.meshes.new(name); m.from_pydata(V.tolist(), [], T.tolist()); m.shade_smooth()
            o = bpy.data.objects.new(name, m); context.collection.objects.link(o); obs.append(o)
            o.shape_key_add(name="Basis"); D = deform.fields(V) if i == 0 else deform.eye_fields(V)
            for f, d in zip(deform.NAMES, D):
                q = o.shape_key_add(name=f); q.slider_min = -2; q.slider_max = 2; q.value = 0; q.data.foreach_set("co", (V + d).astype("f").ravel())
                if i:                                       # eyes follow the head's sliders
                    dr = q.driver_add("value").driver; dr.type = 'AVERAGE'; v = dr.variables.new()
                    v.targets[0].id_type = 'KEY'; v.targets[0].id = obs[0].data.shape_keys; v.targets[0].data_path = f'key_blocks["{f}"].value'
        for o in obs[1:]: o.parent = obs[0]
        for o in context.selected_objects: o.select_set(False)
        obs[0].select_set(True); context.view_layer.objects.active = obs[0]
        s = context.scene.head_check; s.head, s.eye_a, s.eye_b = obs; s.front = '-Y'; RESULT.clear()
        return {'FINISHED'}


class HEADCHECK_PT_panel(bpy.types.Panel):
    bl_label = "Head Proportion Check"; bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'; bl_category = "Head Check"

    def draw(self, context):
        L, s = self.layout, context.scene.head_check
        L.operator("headcheck.pick", icon='EYEDROPPER')
        c = L.column(align=True); c.prop(s, "head"); c.prop(s, "eye_a"); c.prop(s, "eye_b")
        if s.head and not (s.eye_a and s.eye_b): c.label(text="Eyes optional: only if separate", icon='INFO')
        L.prop(s, "front"); L.prop(s, "limit", slider=True); r = L.row(align=True); r.prop(s, "show", expand=True)
        r = L.row(); r.prop(s, "paint"); r.operator("headcheck.clear", text="", icon='TRASH')
        r = L.row(); r.scale_y = 1.6; r.operator("headcheck.check", icon='VIEWZOOM')
        c = L.column(align=True); c.prop(s, "target"); c.prop(s, "preview", text=""); r = c.row(align=True)
        r.operator("headcheck.preview", icon='POINTCLOUD_DATA'); r.prop(s, "auto_preview", text="", icon='FILE_REFRESH')
        ks = s.head.data.shape_keys if s.head else None
        if ks and all(f in ks.key_blocks for f in deform.NAMES):
            c = L.column(align=True)
            for f in deform.NAMES: c.prop(ks.key_blocks[f], "value", text=f.replace("_", " ").capitalize(), slider=True)
        else: L.operator("headcheck.practice", icon='ADD')
        if "z" not in RESULT: return
        R = RESULT; top, word = verdict(s.limit); b = L.box(); r = b.row(); r.alert = top == 2; r.scale_y = 1.3
        r.label(text=word, icon=('CHECKMARK', 'ERROR', 'CANCEL')[top])
        a, p, n = parts(s.limit, R["z"], R["score"], R["spot"][0]); icons = ('CHECKMARK', 'ERROR', 'CANCEL'); c = b.column(align=True)
        r = c.row(); r.alert = a == 2; r.label(text="Shape: " + ("natural", "slightly off", "not natural")[a], icon=icons[a])
        r = c.row(); r.alert = p == 2; r.label(text="Proportions: " + (f"{n} of 15 off" if n else "all normal"), icon=icons[p])
        if hint(s.limit, s.show): b.label(text=hint(s.limit, s.show), icon='INFO')
        if progress(s.limit): b.label(text=progress(s.limit))
        q = shape_state(R["score"]); r = b.split(factor=.4); r.alert = q == 2; r.label(text="Overall shape"); r.label(text=f"{R['score']:.1f} mm  " + ("natural", "unusual", "unnatural")[q])
        q2 = spot_state(R["spot"][0]); r = b.split(factor=.34); r.alert = q2 == 2; r.label(text="Worst spot"); r.label(text=f"{spot_place()}, {R['spot'][0]:.1f} mm " + ("(ok)" if not q2 else "out" if R["spot"][1] > 0 else "in"))
        q = max(q, q2)
        if R["score"] > SHAPE_LOST: b.label(text="Fix the Shape colours first", icon='INFO'); b.label(text="(the numbers are rough for now)")
        steps = next_steps(s.limit)
        if steps:
            c = b.column(align=True); c.label(text="Do this next:")
            for k, (_, _, text, off) in enumerate(steps): c.label(text=f"{k + 1}. {text} (~{abs(off):.0f} mm)")
        elif q: b.label(text="Next: even out the pink and blue areas")
        for stage in (1, 2, 3):
            c = b.column(align=True); c.label(text=measure.STAGE[stage], icon='DOT')
            for z, off, i in zip(R["z"], R["off"], measure.INFO):
                if i[4] != stage: continue
                q = state(z, s.limit); r = c.split(factor=.46); r.alert = q == 2; r.label(text=i[1]); word = i[2] if z < 0 else i[3]
                r.label(text=f"{off:+.0f} mm  " + ("ok", word.replace("too", "a bit"), word)[q])
        b.label(text="mm at life size, from the average adult")
        b.label(text="Pink sticks out, blue is sunk in" if s.show == 'SHAPE' else "Pink = too big, blue = too small")
        b.label(text=f"Head tilt {R['tilt'][0]:+.0f}\u00b0, turn {R['tilt'][1]:+.0f}\u00b0 (corrected)")
        b.label(text=f"{R['name']}: {R['verts']:,} vertices, {R['sec']:.1f} s")


CLASSES = (HeadCheckProps, HEADCHECK_OT_check, HEADCHECK_OT_pick, HEADCHECK_OT_clear, HEADCHECK_OT_practice, HEADCHECK_OT_preview, HEADCHECK_PT_panel)


def register():
    for c in CLASSES: bpy.utils.register_class(c)
    bpy.types.Scene.head_check = bpy.props.PointerProperty(type=HeadCheckProps)


def unregister():
    del bpy.types.Scene.head_check
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)
