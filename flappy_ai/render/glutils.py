"""Helpers de baixo nivel de OpenGL: compilar shaders e carregar texturas (Pillow)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from OpenGL.GL import *  # noqa: F401,F403
from PIL import Image, ImageDraw, ImageFont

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
    # Sem flip: a projecao ortografica ja inverte Y (ortho bottom=height, top=0),
    # entao o flip duplo viraria as texturas de cabeca para baixo.
    data = np.array(img, dtype=np.uint8)

    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, data)
    return tex


def _find_font(size: int):
    for p in ["C:/Windows/Fonts/arialbd.ttf",
              "C:/Windows/Fonts/arial.ttf",
              "C:/Windows/Fonts/verdana.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def make_text_texture(text: str, size: int = 36,
                      fg: tuple = (255, 255, 255, 255),
                      sh: tuple = (0, 0, 0, 200)) -> tuple[int, int, int]:
    """Renderiza texto com Pillow e devolve (tex_id, largura, altura)."""
    font = _find_font(size)
    bb = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), text, font=font)
    tw, th = max(bb[2] - bb[0] + 6, 1), max(bb[3] - bb[1] + 6, 1)
    img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((2, 2), text, font=font, fill=sh)
    d.text((0, 0), text, font=font, fill=fg)
    data = np.array(img, dtype=np.uint8)
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, tw, th, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, data)
    return tex, tw, th
