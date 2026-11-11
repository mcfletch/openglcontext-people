#!/bin/bash
# usage: view2.sh file.glb out.png  -> front | side | back sheet
f=$1; o=$2
for y in 0 90 180; do /workspaces/OpenGL-dev/.venv/bin/oglc-view $f --capture ${o}_$y.png --size 420x900 --yaw $y --no-animation --background 0.75,0.75,0.78 --frames 6 --margin 1.3 >/dev/null 2>&1; done
/workspaces/OpenGL-dev/.venv/bin/python - <<P
from PIL import Image
ims=[Image.open('${o}_%d.png'%y) for y in (0,90,180)]
s=Image.new('RGB',(sum(i.width for i in ims),ims[0].height)); x=0
for i in ims: s.paste(i,(x,0)); x+=i.width
s.save('${o}.png')
P
