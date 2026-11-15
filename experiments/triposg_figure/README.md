# Figure meshes from TripoSG geometry

`flux-server` answers `POST /v1/3d/geometry` with one welded surface of a person photograph: several hundred
thousand faces, no UVs, no skeleton, and two parts that are not figure. This folder turns it into a mesh at a
game's triangle budget.

    python triposg_figure.py IN.glb OUT.glb [--faces 12000]        (about 6 s for 900 000 faces)

- `cleanup.remove_ground` - the thin sheet TripoSG puts under the feet. Found as the layer where the outline seen
  from above is at least twice that of the next 3 % of the height, cut with a plane and the soles capped
  (`opengl_extrusions.tessellate`).
- `cleanup.visible_faces` - drops what no camera outside the figure sees: the second wall of a skirt, the legs under
  it. The surface is voxelised; a face stays when the voxel just outside it has a clear line to infinity along one of
  48 directions between 10 degrees below the horizon and straight up. `cleanup.protected` exempts the head, the feet
  and the ends of limbs, whose gaps are narrower than a voxel.
- `cleanup.limb_ends` - arms and legs found as the parts of the surface where bands of equal geodesic distance from
  the middle are small rings rather than large ones; the last 20 cm of each is its end (hand, foot).
- `cleanup.importance` - a weight per vertex for `opengl_decimate`'s `vertex_weight`: 5 at the ends of limbs, 3 for
  the head, 0.2 for a skirt (one piece wider than a quarter of the height at that level) or 0.6 for legs.
- `test_cleanup.py` - the above on shapes with known answers (a column on a sheet, a shell inside a shell, a plus-shaped
  sheet).

Heights are shares of the figure's height, so the figure has to stand with y up. Hands are found by shape, not by
pose, but a skirt is recognised only from its cross-section at a quarter of the height.
