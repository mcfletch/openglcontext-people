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

def prepare(garment):
    """The old experiment's ``build`` module, loaded on ``garment`` with its winding judged a piece at a time; the working directory is ``image_fit_scan``."""
    os.environ['CLOTH'] = os.path.abspath(garment)
    sys.path.insert(0, FIT); os.chdir(FIT)
    import build, fuse
    plain = build.make(dict(build.SPEC, hair='none', eyes=build.EYES))
    body_triangles = next(p for p in plain.parts if p.name == 'body').triangles
    build.lib.orient_triangles = lambda P, T, body: fuse.orient_pieces(P, T, fuse.Surface(body, body_triangles))
    return build


def dressed(garment, pose):
    """(figure, garment vertices in the body's rest pose, the body's macros and details); the figure's 'scanned' part is the garment."""
    pose = os.path.abspath(pose); build = prepare(garment)
    figure, cloth, (macros, details) = build.build(pose, boots=None, verbose=True)
    return figure, cloth, (macros, details), build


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
    from opengl_people.export import export_glb
    if not a.keep_covered: print('body triangles hidden: %.1f%%' % (100 * hide_covered(figure)))
    if a.state:
        import numpy as np
        by = {p.name: p for p in figure.parts}
        np.savez(a.state, **{n + k: getattr(by[n], f) for n in ('body', 'scanned') for k, f in (('_P', 'rest_positions'), ('_T', 'triangles'), ('_N', 'rest_normals'), ('_B', 'bones'), ('_W', 'weights'))}, body_uv=by['body'].mesh.texcoords)
    open(out, 'wb').write(export_glb(figure, build.skin_of(figure, macros), clips=[]))
    print('wrote', out, [(p.name, len(p.triangles)) for p in figure.parts])
