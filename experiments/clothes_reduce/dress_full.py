"""The whole ``image_fit_scan`` pipeline (``bake_photo.py``: body fit, photo textures, face, hair) on a reduced garment, with the covered body triangles dropped.

    python dress_full.py garment.glb pose.npy OUT        (writes OUT.glb)

Environment as for ``bake_photo.py`` (LEVEL, BRAID_STEP, BRAID_SIDES ...).
"""
import os, runpy, sys
import dress

if __name__ == '__main__':
    garment, pose, out = sys.argv[1:4]
    out = os.path.abspath(out); pose = os.path.abspath(pose)
    build = dress.prepare(garment)
    import openglcontext_people.export as export
    original = export.export_glb
    def without_covered(figure, *args, **kwargs):
        print('body triangles hidden: %.1f%%' % (100 * dress.hide_covered(figure)))
        return original(figure, *args, **kwargs)
    export.export_glb = without_covered
    sys.argv = ['bake_photo.py', pose, out]
    runpy.run_path(os.path.join(dress.FIT, 'bake_photo.py'), run_name='__main__')
