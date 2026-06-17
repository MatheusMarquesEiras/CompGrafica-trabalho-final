"""Helpers de baixo nivel de OpenGL: compilar shaders e carregar texturas (Pillow)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from OpenGL.GL import *  # noqa: F401,F403
from PIL import Image

# Shaders minimos para desenhar um quad texturizado em 2D.
VERTEX_SRC = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
uniform mat4 u_mvp;
out vec2 uv;
void main() {
    uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 0.0, 1.0);
}
"""

FRAGMENT_SRC = """
#version 330 core
in vec2 uv;
uniform sampler2D u_tex;
out vec4 frag;
void main() {
    frag = texture(u_tex, uv);
}
"""


def compile_shader(src: str, shader_type) -> int:
    shader = glCreateShader(shader_type)
    glShaderSource(shader, src)
    glCompileShader(shader)
    if not glGetShaderiv(shader, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(shader).decode())
    return shader


def create_program(vertex_src: str = VERTEX_SRC, fragment_src: str = FRAGMENT_SRC) -> int:
    program = glCreateProgram()
    vs = compile_shader(vertex_src, GL_VERTEX_SHADER)
    fs = compile_shader(fragment_src, GL_FRAGMENT_SHADER)
    glAttachShader(program, vs)
    glAttachShader(program, fs)
    glLinkProgram(program)
    if not glGetProgramiv(program, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(program).decode())
    glDeleteShader(vs)
    glDeleteShader(fs)
    return program


def load_texture(path: str | Path) -> int:
    """Carrega um PNG com Pillow e devolve o id de textura OpenGL."""
    img = Image.open(path).convert("RGBA")
    img = img.transpose(Image.FLIP_TOP_BOTTOM)  # OpenGL tem a origem embaixo
    data = np.array(img, dtype=np.uint8)

    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, data)
    return tex
