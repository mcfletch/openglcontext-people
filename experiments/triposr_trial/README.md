# TripoSR trial

TripoSR (MIT code and weights, `stabilityai/TripoSR`) on the person photographs, to see what a single-image reconstruction adds: depth, which the front
and back photographs do not give. A trial, not a pipeline stage.

Setup used (CPU only, nothing on the GPU, outside the workspace venv):

    uv venv --python 3.12 venv && . venv/bin/activate
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    uv pip install omegaconf==2.3.0 einops==0.7.0 transformers==4.35.0 trimesh rembg huggingface-hub "imageio[ffmpeg]" xatlas moderngl Pillow onnxruntime numpy scikit-image
    git clone https://github.com/VAST-AI-Research/TripoSR.git src
    cp torchmcubes_shim.py src/torchmcubes.py      # torchmcubes needs a CMake build; this is a scikit-image stand-in
    cp run_one.py src/ && cd src && python run_one.py NAME 256       # needs ../in/NAME.png, RGBA: the person's front view and mask

`run_one.py` takes the person's mask from `clothes_reduce/photo.foreground` (not rembg), composites on grey, and writes a vertex-coloured mesh;
about 30 s at resolution 256 on 32 cores. `view_vertex_colours.py OUT.png NAMES` draws side, front and other side next to the photograph.
