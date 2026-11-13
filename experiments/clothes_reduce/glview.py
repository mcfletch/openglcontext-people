"""Offscreen orthographic renders of a triangle mesh: depth, geometric normal and triangle id, on a surfaceless EGL context.

Set before the first import: PYOPENGL_PLATFORM=egl, EGL_PLATFORM=surfaceless, LIBGL_ALWAYS_SOFTWARE=1.
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); os.environ.setdefault('EGL_PLATFORM', 'surfaceless'); os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
import ctypes
import numpy as np
from OpenGL import EGL, GL
from OpenGL.GL import shaders

VERT = '''#version 330 core
layout(location=0) in vec3 position;
uniform mat4 view; uniform vec3 centre; uniform float extent;
out vec3 world;
void main() { world = position; vec3 p = (view * vec4(position - centre, 1.0)).xyz; gl_Position = vec4(p.xy / extent, -p.z / (4.0 * extent), 1.0); }
'''
FRAG = '''#version 330 core
in vec3 world;
layout(location=0) out vec4 shade;
layout(location=1) out int ident;
uniform mat4 view;
void main() {
    vec3 n = normalize(cross(dFdx(world), dFdy(world)));
    vec3 toward = transpose(mat3(view))[2];
    if (dot(n, toward) < 0.0) n = -n;
    shade = vec4(n, 1.0); ident = gl_PrimitiveID;
}
'''

class Viewer:
    def __init__(self, size=1024):
        self.size = size
        self.display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
        major, minor = EGL.EGLint(), EGL.EGLint(); EGL.eglInitialize(self.display, ctypes.byref(major), ctypes.byref(minor))
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        attribs = (EGL.EGLint * 7)(EGL.EGL_SURFACE_TYPE, 0, EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT, EGL.EGL_NONE, 0, 0)
        config, n = EGL.EGLConfig(), EGL.EGLint(); EGL.eglChooseConfig(self.display, attribs, ctypes.byref(config), 1, ctypes.byref(n))
        ctx_attribs = (EGL.EGLint * 7)(EGL.EGL_CONTEXT_MAJOR_VERSION, 3, EGL.EGL_CONTEXT_MINOR_VERSION, 3, EGL.EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL.EGL_NONE)
        self.context = EGL.eglCreateContext(self.display, config, EGL.EGL_NO_CONTEXT, ctx_attribs)
        if not EGL.eglMakeCurrent(self.display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, self.context): raise RuntimeError('no surfaceless EGL context')
        self.program = shaders.compileProgram(shaders.compileShader(VERT, GL.GL_VERTEX_SHADER), shaders.compileShader(FRAG, GL.GL_FRAGMENT_SHADER))
        self.vao = GL.glGenVertexArrays(1); self.vbo = GL.glGenBuffers(1); self.ebo = GL.glGenBuffers(1)
        self.fbo = GL.glGenFramebuffers(1); GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        self.colour = GL.glGenTextures(1); self.ids = GL.glGenTextures(1); self.depth = GL.glGenRenderbuffers(1)
        for tex, internal, fmt, typ in ((self.colour, GL.GL_RGBA32F, GL.GL_RGBA, GL.GL_FLOAT), (self.ids, GL.GL_R32I, GL.GL_RED_INTEGER, GL.GL_INT)):
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex); GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, internal, size, size, 0, fmt, typ, None)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.colour, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, self.ids, 0)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth); GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, size, size)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth)
        GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

    def upload(self, P, T):
        self.count = len(T) * 3
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo); GL.glBufferData(GL.GL_ARRAY_BUFFER, np.ascontiguousarray(P, np.float32), GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0); GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo); GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, np.ascontiguousarray(T, np.uint32), GL.GL_STATIC_DRAW)

    def render(self, direction, centre, extent, up=(0, 1, 0)):
        """(depth, normal, id) images looking along ``-direction`` towards the mesh, seen from the side ``direction`` points to."""
        z = np.asarray(direction, float); z /= np.linalg.norm(z)
        if abs(z @ np.asarray(up)) > 0.98: up = (1, 0, 0)
        x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
        view = np.array([x, y, z], np.float32)
        view4 = np.eye(4, dtype=np.float32); view4[:3, :3] = view
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo); GL.glViewport(0, 0, self.size, self.size)
        GL.glClearBufferfv(GL.GL_COLOR, 0, np.zeros(4, np.float32)); GL.glClearBufferiv(GL.GL_COLOR, 1, np.array([-1, 0, 0, 0], np.int32))
        GL.glClearBufferfv(GL.GL_DEPTH, 0, np.ones(1, np.float32))
        GL.glEnable(GL.GL_DEPTH_TEST); GL.glDisable(GL.GL_CULL_FACE)
        GL.glUseProgram(self.program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self.program, 'view'), 1, GL.GL_TRUE, view4)
        GL.glUniform3f(GL.glGetUniformLocation(self.program, 'centre'), *map(float, centre)); GL.glUniform1f(GL.glGetUniformLocation(self.program, 'extent'), float(extent))
        GL.glBindVertexArray(self.vao); GL.glDrawElements(GL.GL_TRIANGLES, self.count, GL.GL_UNSIGNED_INT, None)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0); shade = GL.glReadPixels(0, 0, self.size, self.size, GL.GL_RGBA, GL.GL_FLOAT)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1); ident = GL.glReadPixels(0, 0, self.size, self.size, GL.GL_RED_INTEGER, GL.GL_INT)
        shade = np.asarray(shade).reshape(self.size, self.size, 4)[::-1]; ident = np.asarray(ident).reshape(self.size, self.size)[::-1]
        depth = np.asarray(GL.glReadPixels(0, 0, self.size, self.size, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)).reshape(self.size, self.size)[::-1]
        covered = ident >= 0
        dist = np.where(covered, 4.0 * extent * (1.0 - 2.0 * depth), np.nan)   # height towards the viewer from the centre
        return dist, shade[..., :3], ident
