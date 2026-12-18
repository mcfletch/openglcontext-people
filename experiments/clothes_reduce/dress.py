"""The fitted MakeHuman figure in the reduced garment, bound to its skeleton.

    python dress.py garment.glb pose.npy OUT.glb

``pose.npy`` is the fit of ``image_fit_scan`` (similarity of the scan into the body's frame, body sliders, limb pose).  The old
experiment's stages do the work: the garment is un-posed through the inverse blended bone transform at its nearest body vertices,
its sleeves are carried onto the body's arms, it is pushed out of the body to a clearance and wound outward, and each vertex is bound
to the body through ``tailoring.attachment``.
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(os.path.dirname(HERE), 'image_fit_scan')

HANDS = ('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little')


def nearest_body(P, bones, weights, names, points, K=6):
    """(distances, indices) of the ``K`` body vertices nearest each of ``points``, leaving out those whose main bone is in a hand.

    Cloth that lies against a posed hand, a pocket or a belt held in it, would take the hand's transform and be thrown far from the cloth around
    it; a garment is bound to the arm, never to the fingers.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    main = bones[np.arange(len(bones)), np.argmax(weights, axis=1)]
    free = np.nonzero([not any(k in names[b] for k in HANDS) for b in main])[0]
    dist, near = cKDTree(P[free]).query(points, k=K)
    return dist, free[near]


def repaired(M, t, points, triangles, limit=1.5, rounds=12, smooth=12):
    """The per-vertex transforms (``M``, rotations, and ``t``, offsets) with those that tear the cloth replaced.

    Un-posing a vertex is ``M.T @ (point - t)``.  A vertex of which more than half the edges come out more than ``limit`` times longer (or shorter than its reciprocal)
    than they are in the posed cloth took its transform from a body part the cloth beside it does not follow; it takes the average of its
    neighbours' that have no such edge, repeating for ``rounds`` or until none tears; the transforms within three edges of a tear that remains
    are then blended into each other ``smooth`` times.  ``points`` and ``triangles`` are the posed cloth, with
    vertices a texture seam splits at one place sharing an index.
    """
    import numpy as np
    M, t = M.copy(), t.copy()
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
    a, b = edges[:, 0], edges[:, 1]; degree = np.bincount(a, minlength=len(points)) + np.bincount(b, minlength=len(points)); posed = np.maximum(np.linalg.norm(points[a] - points[b], axis=1), 1e-6)
    for _ in range(rounds):
        out = np.einsum('cji,cj->ci', M, points - t); ratio = np.linalg.norm(out[a] - out[b], axis=1) / posed
        torn = ((ratio > limit) | (ratio < 1.0 / limit)).astype(float)
        count = np.bincount(a, weights=torn, minlength=len(points)) + np.bincount(b, weights=torn, minlength=len(points))
        bad = count > 0.5 * degree                                  # most of its edges tear: it is the vertex that is wrong, not its neighbour
        if not bad.any():
            break
        flat = np.concatenate([M.reshape(len(M), 9), t], axis=1); total = np.zeros_like(flat); count = np.zeros(len(points))
        for x, y in ((a, b), (b, a)):
            ok = bad[x] & ~bad[y]; np.add.at(total, x[ok], flat[y[ok]]); np.add.at(count, x[ok], 1.0)
        fix = count > 0; flat[fix] = total[fix] / count[fix, None]
        U, _, Vt = np.linalg.svd(flat[fix, :9].reshape(-1, 3, 3)); M[fix] = U @ Vt; t[fix] = flat[fix, 9:]
    # a cluster that took another part's transform tears only along its border: the transforms near any remaining tear are blended into each other
    out = np.einsum('cji,cj->ci', M, points - t); ratio = np.linalg.norm(out[a] - out[b], axis=1) / posed
    torn = (ratio > limit) | (ratio < 1.0 / limit); near = np.zeros(len(points), bool); near[a[torn]] = True; near[b[torn]] = True
    for _ in range(3):
        reach = near.copy(); reach[a[near[b]]] = True; reach[b[near[a]]] = True; near = reach
    if near.any():
        flat = np.concatenate([M.reshape(len(M), 9), t], axis=1)
        for _ in range(smooth):
            total = np.zeros_like(flat); count = np.zeros(len(points))
            for x, y in ((a, b), (b, a)):
                np.add.at(total, x, flat[y]); np.add.at(count, x, 1.0)
            flat[near] = 0.5 * flat[near] + 0.5 * total[near] / np.maximum(count[near], 1.0)[:, None]
        U, _, Vt = np.linalg.svd(flat[near, :9].reshape(-1, 3, 3)); M[near] = U @ Vt; t[near] = flat[near, 9:]
    return M, t


def smoothed_unpose(build, rounds, arm_bind=True, size=0):
    """``place.unpose`` with each vertex's blended transform averaged with its neighbours in the garment's own connectivity ``rounds`` times.

    The transform comes from the nearest body vertices, and where a sleeve lies between the arm and the torso neighbouring cloth vertices take
    it from different bones; averaged over the cloth they move together.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    def unpose(m, x, K=6):
        P, p = m.posed(x); body = m.body
        Rb = np.einsum('vkij,vk->vij', p.rotation[body.bones], body.weights); tb = np.einsum('vki,vk->vi', p.offset[body.bones], body.weights)
        Cp = build.C * x[0] + x[1:4]
        dist, idx = nearest_body(P, body.bones, body.weights, list(m.f.rig.names), Cp, K)
        w = 1.0 / np.maximum(dist, 1e-4) ** 2; w /= w.sum(1, keepdims=True)
        M = np.einsum('ck,ckij->cij', w, Rb[idx]); t = np.einsum('ck,cki->ci', w, tb[idx])
        if arm_bind:
            # a sleeve hangs away from its arm, so its nearest body vertices are on the torso, which the pose leaves where it is: the sleeve takes the
            # transform of the body vertices bound to its own arm
            import sleeves
            names = list(m.f.rig.names)
            for side, sg in (('left', 1), ('right', -1)):
                bones = [i for i, n in enumerate(names) if n.startswith(side) and any(k in n for k in ('UpperArm', 'LowerArm', 'Hand', 'Shoulder'))]
                share = np.zeros(len(P))
                for k in range(body.bones.shape[1]): share += body.weights[:, k] * np.isin(body.bones[:, k], bones)
                arm = np.nonzero(share > 0.5)[0]; mine = sleeves.tube_vertices(build.UV, size, sg) if size else np.unique(build.T[sleeves.find_sleeve(build.C, build.T, sg)])
                dist, near = cKDTree(P[arm]).query(Cp[mine], k=K); w = 1.0 / np.maximum(dist, 1e-4) ** 2; w /= w.sum(1, keepdims=True)
                M[mine] = np.einsum('ck,ckij->cij', w, Rb[arm[near]]); t[mine] = np.einsum('ck,cki->ci', w, tb[arm[near]])
        import surface                                                         # vertices a texture seam splits at one place move as one
        key = np.round(build.C / 1e-5).astype(np.int64); _, welded = np.unique(key, axis=0, return_inverse=True); welded = welded.ravel()
        n = welded.max() + 1; count = np.bincount(welded, minlength=n)[:, None]
        flat = np.concatenate([M.reshape(len(M), 9), t], axis=1); mean = np.zeros((n, 12)); np.add.at(mean, welded, flat); mean /= count
        if rounds:
            A = surface.adjacency(welded[build.T], n); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
            for _ in range(rounds): mean = 0.5 * mean + 0.5 * (A @ mean) / deg
        U, _, Vt = np.linalg.svd(mean[:, :9].reshape(-1, 3, 3))                  # a blend of rotations is not one: the nearest rotation keeps the blend from shrinking and its inverse from flinging a vertex
        first = np.zeros(n, np.int64); first[welded] = np.arange(len(welded))
        Mw, tw = repaired(U @ Vt, mean[:, 9:], Cp[first], welded[build.T])
        M, t = Mw[welded], tw[welded]
        return np.einsum('cji,cj->ci', M, Cp - t)
    return unpose


def prepare(garment):
    """The old experiment's ``build`` module, loaded on ``garment`` with its winding judged a piece at a time; the working directory is ``image_fit_scan``."""
    os.environ['CLOTH'] = os.path.abspath(garment)
    sys.path.insert(0, FIT); os.chdir(FIT)
    import build, fuse
    plain = build.make(dict(build.SPEC, hair='none', eyes=build.EYES))
    body_triangles = next(p for p in plain.parts if p.name == 'body').triangles
    build.lib.orient_triangles = lambda P, T, body: fuse.orient_pieces(P, T, fuse.Surface(body, body_triangles))
    sidecar = os.path.splitext(os.environ['CLOTH'])[0] + '_sleeves.json'
    if os.path.exists(sidecar):
        import json, sleeves, fuse
        info = json.load(open(sidecar)); build.SLEEVE_PLACER = sleeves.placer(info['sides'], info['size']); build.SLEEVE_SIZE = info['size']; build.SLEEVE_CLEAN = lambda P, T, uv, bp: sleeves.remove_leftovers(P, T, uv, info['size'], fuse.Surface(bp, body_triangles))
    build.unpose = smoothed_unpose(build, int(os.environ.get('UNPOSE_SMOOTH', 0)), os.environ.get('SLEEVE_ARM_BIND', '1') == '1', size=build.SLEEVE_SIZE)
    return build


def dressed(garment, pose):
    """(figure, garment vertices in the body's rest pose, the body's macros and details); the figure's 'scanned' part is the garment."""
    pose = os.path.abspath(pose); build = prepare(garment)
    figure, cloth, (macros, details) = build.build(pose, boots=None, verbose=True)
    return figure, cloth, (macros, details), build


def plain_skin(build, figure, macros, colour=(0.82, 0.62, 0.5)):
    """The body's skin picture in one colour, for a character with no photograph to take it from."""
    return build.tint(build.skin_for(figure, {'age': macros.age, 'weight': macros.weight, 'muscle': macros.muscle, 'height': macros.height, 'proportions': macros.proportions, 'gender': build.char.get('gender'), 'african': 0.0, 'asian': 0.0, 'caucasian': 1.0}), colour)


def audited(figure, size, expected=None, scan_edge=None):
    """The ``audit`` findings for the figure's garment on its body, before any of the body is hidden; ``size`` is the garment's atlas side in pixels and ``expected`` the length in metres of the scan's sleeve on each side (1 left, -1 right)."""
    import numpy as np, audit, fuse
    by = {p.name: p for p in figure.parts}; body, cloth = by['body'], by['scanned']; names = list(figure.rig.names); arms = {}
    for side, sg in (('left', 1), ('right', -1)):
        bones = [i for i, n in enumerate(names) if n.startswith(side) and any(k in n for k in ('UpperArm', 'LowerArm', 'Hand'))]; share = np.zeros(len(body.rest_positions))
        for k in range(body.bones.shape[1]): share += body.weights[:, k] * np.isin(body.bones[:, k], bones)
        arms[sg] = body.rest_positions[share > 0.5].astype(float)
    uv = np.column_stack([cloth.mesh.texcoords[:, 0], 1.0 - cloth.mesh.texcoords[:, 1]])
    return audit.audit(fuse.Surface(body.rest_positions.astype(float), body.triangles), cloth.rest_positions.astype(float), cloth.triangles, uv, size, arms, expected, scan_edge)


def tinted_hair(figure, name, colour):
    """The picture of the figure's hair part ``name`` recoloured to the mean colour ``attributes.HAIR_COLOURS`` gives ``colour``; black, or no hair, leaves it.

    The picture's lightness relative to its own mean, softened, carries the strands; scaling the channels instead would turn a dark picture's noise to white.
    """
    import attributes
    import numpy as np
    from dataclasses import replace
    from PIL import Image
    mean = attributes.HAIR_COLOURS.get(colour)
    if not mean: return
    for part in figure.parts:
        if part.name != name: continue
        pixels = np.asarray(part.garment.texture.convert('RGB'), float) / 255.0; light = pixels.mean(2)
        relative = np.clip(light / max(light.mean(), 1e-3), 0.0, 2.5) ** 0.6; relative /= max(relative.mean(), 1e-3)
        room = 1.0 / max(mean) - 1.0; peak = max(float(relative.max()) - 1.0, 1e-3)                  # a pale colour has little room above its mean for the strands
        relative = 1.0 + (relative - 1.0) * min(1.0, room / peak)
        out = np.clip(np.asarray(mean)[None, None, :] * relative[:, :, None], 0.0, 1.0)
        part.garment = replace(part.garment, texture=Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), 'RGB'))


def hide_covered(figure):
    """The figure with the body's triangles that the garment covers dropped; returns the share dropped."""
    import fuse
    body = next(p for p in figure.parts if p.name == 'body'); cloth = next(p for p in figure.parts if p.name == 'scanned')
    hidden = fuse.covered_by(fuse.Surface(body.rest_positions.astype(float), body.triangles), fuse.Surface(cloth.rest_positions.astype(float), cloth.triangles))
    body.triangles = body.triangles[~hidden]
    return float(hidden.mean())

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('garment'); ap.add_argument('pose'); ap.add_argument('out'); ap.add_argument('--state', help='also write the body, garment and hair arrays to this .npz'); ap.add_argument('--keep-covered', action='store_true', help='leave the body triangles under the garment in')
    a = ap.parse_args(); out = os.path.abspath(a.out)
    figure, cloth, (macros, details), build = dressed(a.garment, a.pose)
    tinted_hair(figure, build.char.get('hair'), build.char.CFG.get('hair_colour'))
    from openglcontext_people.export import export_glb
    skin = build.skin_of(figure, macros) if os.path.exists(os.path.join(FIT, build.char.get('front_half'))) and os.path.exists(os.path.join(FIT, build.char.get('seg_front'))) else plain_skin(build, figure, macros)
    import audit as _audit, json as _json
    sidecar = os.path.splitext(os.environ['CLOTH'])[0] + '_sleeves.json'
    import numpy as np
    info = _json.load(open(sidecar)) if os.path.exists(sidecar) else {'size': 0, 'sides': {}}; scale = float(np.load(a.pose)[0])
    points = build.C * scale; scan_edge = float(np.linalg.norm(points[build.T] - points[np.roll(build.T, 1, axis=1)], axis=2).max())
    if _audit.report(audited(figure, info['size'], {int(side): found['length'] * scale for side, found in info['sides'].items()}, scan_edge)): print('audit: pass')
    else: print('audit: FAIL')
    if not a.keep_covered: print('body triangles hidden: %.1f%%' % (100 * hide_covered(figure)))
    if a.state:
        import numpy as np
        by = {p.name: p for p in figure.parts}
        np.savez(a.state, **{n + k: getattr(by[n], f) for n in ('body', 'scanned') for k, f in (('_P', 'rest_positions'), ('_T', 'triangles'), ('_N', 'rest_normals'), ('_B', 'bones'), ('_W', 'weights'))}, body_uv=by['body'].mesh.texcoords)
    open(out, 'wb').write(export_glb(figure, skin, clips=[]))
    print('wrote', out, [(p.name, len(p.triangles)) for p in figure.parts])
