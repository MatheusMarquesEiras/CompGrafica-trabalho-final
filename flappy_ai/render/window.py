"""Janela GLFW + contexto OpenGL (perfil core 3.3). So ciclo de vida, sem desenho."""
from __future__ import annotations

import glfw
from OpenGL.GL import glViewport


class Window:
    def __init__(self, width: int, height: int, title: str = "Flappy AI"):
        if not glfw.init():
            raise RuntimeError("Falha ao inicializar o GLFW")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)  # exigido no macOS

        self.handle = glfw.create_window(width, height, title, None, None)
        if not self.handle:
            glfw.terminate()
            raise RuntimeError("Falha ao criar a janela GLFW")
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1)  # v-sync
        glViewport(0, 0, width, height)

    def should_close(self) -> bool:
        return glfw.window_should_close(self.handle)

    def swap_and_poll(self) -> None:
        glfw.swap_buffers(self.handle)
        glfw.poll_events()

    def key_pressed(self, key: int) -> bool:
        return glfw.get_key(self.handle, key) == glfw.PRESS

    def close(self) -> None:
        glfw.terminate()
