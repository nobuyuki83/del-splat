import glfw
import numpy as np
import moderngl
#
import view_navigation3

VERT_SHADER_SRC = """
#version 330

in vec2 in_pos;  // [-1,1]^2 clip space ではなく NDC にそのまま出す
in vec2 in_uv;

out vec2 frag_uv;

void main() {
    frag_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAG_SHADER_SRC = """
#version 330

in vec2 frag_uv;
out vec4 out_color;

uniform sampler2D u_tex;

void main() {
    vec3 c = texture(u_tex, frag_uv).rgb;
    out_color = vec4(c, 1.0);
}
"""


def main(rasterizer):

    # ===== GLFW でウィンドウ作成 =====
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    window = glfw.create_window(800, 600, "ModernGL + PyTorch texture", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)

    # ===== ModernGL コンテキスト作成 =====
    ctx = moderngl.create_context()
    ctx.viewport = (0, 0, *glfw.get_framebuffer_size(window))

    # シェーダープログラム
    prog = ctx.program(
        vertex_shader=VERT_SHADER_SRC,
        fragment_shader=FRAG_SHADER_SRC,
    )

    # フルスクリーンクアッド (位置 + UV)
    # 位置はすでに clip space 用に [-1,1] 範囲にしておく
    vertices = np.array([
        #   x,   y,   u,  v
        -1.0,  1.0, 0.0, 0.0,
         1.0,  1.0, 1.0, 0.0,
         1.0, -1.0, 1.0, 1.0,
        -1.0, -1.0, 0.0, 1.0,
    ], dtype="f4")

    indices = np.array([
        0, 1, 2,
        2, 3, 0,
    ], dtype="i4")

    vbo = ctx.buffer(vertices.tobytes())
    ibo = ctx.buffer(indices.tobytes())

    vao = ctx.vertex_array(
        prog,
        [
            # "2f 2f" = vec2 pos, vec2 uv
            (vbo, "2f 2f", "in_pos", "in_uv"),
        ],
        ibo,
    )

    tex = ctx.texture((100, 1000), components=3)

    # 背景クリア色
    ctx.clear(0.0, 0.0, 0.0, 1.0)

    nav = view_navigation3.ViewNavigation3(view_height=0.3)

    while not glfw.window_should_close(window):
        glfw.poll_events()

        # ウィンドウサイズ変更への対応
        win_w, win_h = glfw.get_framebuffer_size(window)
        if (win_w, win_h) != tex.size:
            ctx.viewport = (0, 0, win_w, win_h)
            tex.release()
            tex = ctx.texture((win_w, win_h), components=3)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            tex.use(location=0)
            nav.win_width = win_w
            nav.win_height = win_h

        # view navigation
        nav.update_cursor_position(*glfw.get_cursor_pos(window))
        left_pressed = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        shift = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS \
                or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        ctrl = glfw.get_key(window, glfw.KEY_LEFT_CONTROL) == glfw.PRESS \
              or glfw.get_key(window, glfw.KEY_RIGHT_CONTROL) == glfw.PRESS
        if left_pressed & ctrl:
            nav.camera_rotation()
        if left_pressed & shift:
            nav.camera_translation()

        # draw cuda
        mat_mvp = (nav.projection_matrix() @ nav.modelview_matrix()).astype(np.float32)
        img = rasterizer.rasterize((win_w, win_h), mat_mvp)
        tex.write(img.cpu().numpy().tobytes())

        # draw
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        vao.render()
        glfw.swap_buffers(window)

    # 終了処理
    vao.release()
    vbo.release()
    ibo.release()
    tex.release()
    prog.release()
    ctx.release()

    glfw.terminate()