import ctypes
import os
import sys
import threading
import time
from collections import deque

import torch
import wx
from OpenGL import GL
from wx import glcanvas

from .params import ADJUSTABLE_PARAMS, format_param_value

POLLING_INTERVAL = 1.0 / 240.0


def gl_renderer_string():
    """OpenGL vendor/renderer of the current context, for diagnostics (never raises)."""
    try:
        vendor = GL.glGetString(GL.GL_VENDOR)
        renderer = GL.glGetString(GL.GL_RENDERER)
    except Exception:  # noqa
        return "unknown GL"

    def s(v):
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        return v or "?"

    return f"{s(vendor)} {s(renderer)}"


def cuda_device_name(device_id):
    """Name of the CUDA device, for diagnostics (never raises)."""
    try:
        return torch.cuda.get_device_name(device_id)
    except Exception:  # noqa
        return "unknown device"


class _CUDART:
    def __init__(self, device_id=0):
        torch_dir = os.path.dirname(torch.__file__)
        site_packages = os.path.dirname(torch_dir)
        candidates = [
            os.path.join(torch_dir, "lib"),
            os.path.join(site_packages, "nvidia", "cuda_runtime", "lib"),
            os.path.join(site_packages, "nvidia", "cu13", "lib"),
            os.path.join(site_packages, "nvidia", "cuda_runtime", "bin"),  # Windows
        ]
        cudart_path = None
        for lib_dir in candidates:
            if not os.path.exists(lib_dir):
                continue
            for f in os.listdir(lib_dir):
                if sys.platform == "win32":
                    if f.startswith("cudart64") and f.endswith(".dll"):
                        cudart_path = os.path.join(lib_dir, f)
                        break
                else:
                    if f.startswith("libcudart") and ".so" in f:
                        cudart_path = os.path.join(lib_dir, f)
                        break
            if cudart_path:
                break
        if not cudart_path:
            raise RuntimeError("Could not find cudart in torch/lib or nvidia/cuda_runtime/lib")

        try:
            if sys.platform == "win32":
                self.lib = ctypes.WinDLL(cudart_path)
            else:
                self.lib = ctypes.CDLL(cudart_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load {cudart_path}: {e}")

        # API Definitions
        self.lib.cudaSetDevice.argtypes = [ctypes.c_int]
        self.lib.cudaGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.lib.cudaGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.lib.cudaGraphicsMapResources.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cudaGraphicsUnmapResources.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cudaGraphicsResourceGetMappedPointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaGetLastError.argtypes = []
        self.lib.cudaGetLastError.restype = ctypes.c_int
        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p

        res = self.lib.cudaSetDevice(device_id)
        if res != 0:
            raise self.error(res, f"cudaSetDevice({device_id}) failed")

    def clear_last_error(self):
        """cudaGetLastError(): returns *and clears* the CUDA error pending on this thread.

        A CUDA runtime call that fails leaves its error code pending on the calling thread, and
        the code stays there until somebody calls cudaGetLastError(). torch does exactly that in
        its kernel launch check, so a failure we have already caught and recovered from gets
        reported again -- blamed on whatever the next torch CUDA op happens to be. This is not
        theoretical: when the desktop GL context lives on another GPU (a Wayland compositor on
        the iGPU, a PRIME laptop, EGL where CUDA expects GLX), cudaGraphicsGLRegisterBuffer fails
        with 219/cudaErrorInvalidGraphicsContext, init_gl() correctly falls back to the CPU path,
        and the next torch call then died with
        `torch.AcceleratorError: CUDA error: invalid OpenGL or DirectX context` at a plain
        permute()/contiguous(). Clear the error on every CUDA path we give up on.
        """
        try:
            self.lib.cudaGetLastError()
        except Exception:  # noqa
            pass

    def error(self, res, what):
        """RuntimeError with the CUDA error text, with the pending error cleared along the way."""
        try:
            detail = self.lib.cudaGetErrorString(res).decode()
        except Exception:  # noqa
            detail = f"error {res}"
        message = f"{what}: {detail} ({res})"
        self.clear_last_error()
        return RuntimeError(message)

    def register_buffer(self, pbo_id):
        resource = ctypes.c_void_p()
        # 1 = cudaGraphicsRegisterFlagsNone
        res = self.lib.cudaGraphicsGLRegisterBuffer(ctypes.byref(resource), pbo_id, 1)
        if res != 0:
            raise self.error(res, "cudaGraphicsGLRegisterBuffer failed")
        return resource

    def unregister_resource(self, resource):
        res = self.lib.cudaGraphicsUnregisterResource(resource)
        if res != 0:
            self.clear_last_error()

    def memcpy_d2d(self, dst_ptr, src_ptr, size):
        # 3 = cudaMemcpyDeviceToDevice
        res = self.lib.cudaMemcpy(dst_ptr, src_ptr, size, 3)
        if res != 0:
            raise self.error(res, "cudaMemcpy failed")

    def map_resource(self, resource):
        res = self.lib.cudaGraphicsMapResources(1, ctypes.byref(resource), None)
        if res != 0:
            raise self.error(res, "cudaGraphicsMapResources failed")

        ptr = ctypes.c_void_p()
        size = ctypes.c_size_t()
        res = self.lib.cudaGraphicsResourceGetMappedPointer(ctypes.byref(ptr), ctypes.byref(size), resource)
        if res != 0:
            self.lib.cudaGraphicsUnmapResources(1, ctypes.byref(resource), None)
            raise self.error(res, "cudaGraphicsResourceGetMappedPointer failed")
        return ptr.value

    def unmap_resource(self, resource):
        res = self.lib.cudaGraphicsUnmapResources(1, ctypes.byref(resource), None)
        if res != 0:
            # Nobody is going to inspect this one, so do not leave it pending for them
            self.clear_last_error()


class GLCanvas(glcanvas.GLCanvas):
    def __init__(
        self,
        parent,
        width,
        height,
        use_cuda=False,
        device_id=0,
        uncap_fps=False,
        polling_interval=POLLING_INTERVAL,
        mouse_forwarder=None,
        stereo_layout="sbs",
        fit_window=False,
    ):
        attribs = [
            glcanvas.WX_GL_RGBA,
            glcanvas.WX_GL_DOUBLEBUFFER,
        ]
        super().__init__(parent, attribList=attribs, size=(width, height))
        self.context = glcanvas.GLContext(self)
        self.initialized = False
        self.closed = False
        self.fps_counter = deque(maxlen=120)

        self.tex_id = None
        self.pbo = None
        self.tex_w = width
        self.tex_h = height
        self.frame = None

        self.use_cuda = use_cuda
        self.device_id = device_id
        self.polling_interval = polling_interval
        self.fit_window = fit_window
        self.cuda_resource = None
        self._cudart = None
        # click_through.MouseForwarder or None; forwards clicks to the captured screen
        self.mouse_forwarder = mouse_forwarder
        # OSD state (see show_osd / draw_osd)
        self.stereo_layout = stereo_layout
        self.osd_tex_id = None
        self.osd_size = (0, 0)
        self.osd_pending = None  # text waiting to be uploaded as a texture
        self.osd_until = 0.0  # perf_counter time when the OSD hides (inf when sticky)
        self.osd_sticky = False  # True while a persistent OSD (e.g. FPS line) is shown
        self.osd_dirty = False  # redraw needed even without a new frame

        if uncap_fps:
            self.Bind(wx.EVT_IDLE, self.on_idle)
        self.Bind(wx.EVT_PAINT, self.on_paint)
        self.Bind(wx.EVT_SIZE, self.on_resize)
        self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)
        # Clicks are forwarded on button release so press+release reach the target as one click.
        self.Bind(wx.EVT_LEFT_UP, lambda e: self.on_mouse_click(e, "left"))
        self.Bind(wx.EVT_RIGHT_UP, lambda e: self.on_mouse_click(e, "right"))
        self.Bind(wx.EVT_MOUSEWHEEL, self.on_mouse_wheel)

    def on_mouse_click(self, evt, button):
        if self.mouse_forwarder is not None:
            x, y = evt.GetPosition()
            self.mouse_forwarder.click(x, y, tuple(self.GetClientSize()), button)
        evt.Skip()

    def on_mouse_wheel(self, evt):
        if self.mouse_forwarder is not None:
            x, y = evt.GetPosition()
            self.mouse_forwarder.wheel(x, y, tuple(self.GetClientSize()), evt.GetWheelRotation())
        evt.Skip()

    def init_gl(self, evt=None):
        self.SetCurrent(self.context)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glClearColor(0, 0, 0, 1)
        GL.glViewport(0, 0, *self.GetClientSize())

        self.tex_id = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_id)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, self.tex_w, self.tex_h, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None
        )
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

        self.pbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, self.pbo)
        GL.glBufferData(GL.GL_PIXEL_UNPACK_BUFFER, self.tex_w * self.tex_h * 4, None, GL.GL_STREAM_DRAW)
        GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)

        if self.use_cuda:
            try:
                self._cudart = _CUDART(self.device_id)
                self.cuda_resource = self._cudart.register_buffer(self.pbo)
            except Exception as e:
                # Interop is not available on this display: CUDA can only share buffers with a GL
                # context on its own device, so anything that renders the desktop somewhere else
                # (a Wayland compositor on the iGPU, a PRIME laptop, EGL instead of GLX) ends up
                # here. The CPU transfer path in set_tex() is the supported fallback.
                print(
                    f"Failed to initialize CUDA-GL Interop: {e}"
                    f" [{gl_renderer_string()} / CUDA {cuda_device_name(self.device_id)}]."
                    " Falling back to the CPU transfer path.",
                    file=sys.stderr,
                )
                self.disable_cuda()

        self.initialized = True

    def delete_gl(self):
        if not self.initialized:
            return
        self.initialized = False
        self.SetCurrent(self.context)

        if self.cuda_resource:
            self._cudart.unregister_resource(self.cuda_resource)
            self.cuda_resource = None

        if self.tex_id:
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glDeleteTextures([self.tex_id])
            self.tex_id = None
        if self.osd_tex_id:
            GL.glDeleteTextures([self.osd_tex_id])
            self.osd_tex_id = None
        if self.pbo:
            GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)
            GL.glDeleteBuffers(1, [self.pbo])
            self.pbo = None

    def destroy(self):
        self.closed = True
        self.delete_gl()

    def update_frame(self, frame):
        if self.closed:
            return
        if not self.initialized:
            # skip
            self.Refresh()
            return

        assert (
            frame.ndim == 3
            and frame.shape[0] == 3
            and frame.shape[1] == self.tex_h
            and frame.shape[2] == self.tex_w
            and frame.dtype == torch.float32
        )
        self.frame = frame
        self.Refresh()

    def disable_cuda(self):
        """Stop using CUDA-GL Interop, and leave no CUDA error pending for the next caller.

        Losing interop is not fatal: it only costs the zero-copy upload. It must not throw out of
        EVT_PAINT either, because the exception would then repeat on every repaint.
        """
        self.use_cuda = False
        if self.cuda_resource is not None and self._cudart is not None:
            try:
                self._cudart.unregister_resource(self.cuda_resource)
            except Exception:  # noqa
                pass
        self.cuda_resource = None
        if self._cudart is not None:
            self._cudart.clear_last_error()

    @staticmethod
    def to_rgb_uint8(frame):
        # CHW float [0, 1] -> HWC uint8, the layout the PBO and the texture upload want
        frame = frame.permute(1, 2, 0).contiguous()
        return (frame.clamp(0, 1) * 255).to(torch.uint8)

    def upload_interop(self, frame):
        """Copy the frame into the PBO with cudaMemcpy through the interop resource.

        Returns False (and disables interop) only when *interop* is the problem; a torch error
        here is a real error and keeps propagating, as it did before.
        """
        # Ensure the frame is on the same device as the OpenGL PBO
        if frame.get_device() != self.device_id:
            frame = frame.to(f"cuda:{self.device_id}")
        # Convert to uint8 on GPU
        frame = self.to_rgb_uint8(frame)
        try:
            # Map PBO to CUDA and copy
            ptr = self._cudart.map_resource(self.cuda_resource)
            try:
                self._cudart.memcpy_d2d(ptr, frame.data_ptr(), frame.nbytes)
            finally:
                self._cudart.unmap_resource(self.cuda_resource)
        except Exception as e:  # noqa
            print(
                f"Failed to copy a frame with CUDA-GL Interop: {e} Falling back to the CPU transfer path.",
                file=sys.stderr,
            )
            self.disable_cuda()
            return False
        return True

    def upload_cpu(self, frame):
        # Fallback to CPU transfer
        frame = self.to_rgb_uint8(frame).detach().cpu().numpy()
        ptr = GL.glMapBuffer(GL.GL_PIXEL_UNPACK_BUFFER, GL.GL_WRITE_ONLY)
        if not ptr:
            raise RuntimeError(f"glMapBuffer failed (glGetError={GL.glGetError()})")
        ctypes.memmove(ptr, frame.ctypes.data, frame.nbytes)
        GL.glUnmapBuffer(GL.GL_PIXEL_UNPACK_BUFFER)

    def set_tex(self):
        if self.frame is None:
            return False

        frame = self.frame
        c, h, w = frame.shape
        self.tex_w = w
        self.tex_h = h

        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, self.pbo)

        if self.use_cuda and self.cuda_resource is not None and frame.is_cuda:
            # Zero-copy transfer using CUDA-GL Interop
            if not self.upload_interop(frame):
                self.upload_cpu(frame)
        else:
            self.upload_cpu(frame)

        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_id)
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, 0)

        self.frame = None
        self.fps_counter.append(time.perf_counter())

        return True

    def draw(self):
        W, H = self.GetClientSize()
        GL.glViewport(0, 0, W, H)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GL.glOrtho(0, W, H, 0, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()

        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_id)

        x0, y0, draw_w, draw_h = image_rect(W, H, self.tex_w, self.tex_h, self.fit_window)
        self._draw_textured_quad(x0, y0, x0 + draw_w, y0 + draw_h)

        self.draw_osd((x0, y0, draw_w, draw_h))

        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisable(GL.GL_TEXTURE_2D)

    @staticmethod
    def _draw_textured_quad(x0, y0, x1, y1):
        GL.glBegin(GL.GL_QUADS)
        GL.glTexCoord2f(0, 0)
        GL.glVertex2f(x0, y0)
        GL.glTexCoord2f(1, 0)
        GL.glVertex2f(x1, y0)
        GL.glTexCoord2f(1, 1)
        GL.glVertex2f(x1, y1)
        GL.glTexCoord2f(0, 1)
        GL.glVertex2f(x0, y1)
        GL.glEnd()

    def show_osd(self, text, sticky=False):
        """Show `text` over the frame (main thread). Temporary OSD hides after OSD_DURATION
        seconds; a sticky OSD stays until hide_osd() or the next show_osd()."""
        self.osd_pending = text
        self.osd_sticky = sticky
        self.osd_until = float("inf") if sticky else time.perf_counter() + OSD_DURATION
        self.osd_dirty = True
        self.Refresh()
        if not sticky:
            # make sure it disappears even if no new frame arrives
            wx.CallLater(int(OSD_DURATION * 1000) + 50, self._on_osd_expire)

    def hide_osd(self):
        self.osd_sticky = False
        self.osd_until = 0.0
        self.osd_dirty = True
        self.Refresh()

    def osd_temporary_active(self):
        return not self.osd_sticky and time.perf_counter() < self.osd_until

    def _on_osd_expire(self):
        if not self.closed and time.perf_counter() >= self.osd_until:
            self.osd_dirty = True
            self.Refresh()

    def _upload_osd_texture(self, text):
        rgba, w, h = render_osd_image(text)
        if self.osd_tex_id is None:
            self.osd_tex_id = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.osd_tex_id)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        else:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.osd_tex_id)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)
        self.osd_size = (w, h)

    def draw_osd(self, draw_rect):
        """Draw the OSD text once per eye cell. Called from draw() with the GL context current."""
        self.osd_dirty = False
        if self.osd_pending is not None:
            text, self.osd_pending = self.osd_pending, None
            try:
                self._upload_osd_texture(text)
            except Exception as e:  # noqa: BLE001
                print(f"OSD render failed: {e!r}", file=sys.stderr)
                self.osd_until = 0.0
        if self.osd_tex_id is None or time.perf_counter() >= self.osd_until:
            return
        w, h = self.osd_size
        if w <= 0 or h <= 0:
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.osd_tex_id)
        for qx, qy, qw, qh in osd_quads(draw_rect, self.stereo_layout, w / h):
            self._draw_textured_quad(qx, qy, qx + qw, qy + qh)
        GL.glDisable(GL.GL_BLEND)

    def on_idle(self, evt):
        if self.closed:
            return
        if not self.initialized:
            return
        if not self.render():
            if self.polling_interval > 0.0:
                time.sleep(self.polling_interval)
        evt.RequestMore()

    def on_paint(self, evt):
        if self.closed:
            return
        if not self.initialized:
            self.init_gl()
        self.render()

    def render(self):
        self.SetCurrent(self.context)
        new_frame = self.set_tex()
        # redraw the last frame when the OSD changed, even without a new frame
        if new_frame or (self.osd_dirty and self.initialized and self.frame is None and self.tex_id):
            self.draw()
            self.SwapBuffers()
            return new_frame
        return False

    def on_resize(self, evt):
        if self.closed:
            return
        if self.initialized:
            self.SetCurrent(self.context)
            w, h = self.GetClientSize()
            GL.glViewport(0, 0, max(1, w), max(1, h))
        evt.Skip()
        self.Refresh()

    def get_fps(self):
        if self.closed:
            return 0.0

        diff = []
        prev = None
        for t in self.fps_counter:
            if prev is not None:
                diff.append(t - prev)
            prev = t
        if diff:
            fps = 1.0 / (sum(diff) / len(diff))
        else:
            fps = 0.0
        return fps


WINDOW_TITLE = "iw3-desktop: Local Viewer"

# On-screen display (OSD): short status text drawn over the frame, once per eye
OSD_DURATION = 3.0  # seconds
OSD_REL_HEIGHT = 0.06  # box height relative to the eye cell height
OSD_REL_TOP = 0.04  # top margin relative to the eye cell height
OSD_MAX_REL_WIDTH = 0.9  # box width cap relative to the eye cell width
OSD_FONT_PX = 40
OSD_PADDING_PX = 14


def image_rect(win_w, win_h, tex_w, tex_h, fit_window):
    """Where the frame is drawn in the window: (x, y, w, h). Fit Window stretches it to the whole window,
    otherwise it keeps its aspect ratio, centered."""
    if fit_window:
        return (0, 0, win_w, win_h)
    scale = min(win_w / tex_w, win_h / tex_h)
    w = tex_w * scale
    h = tex_h * scale
    return ((win_w - w) / 2, (win_h - h) / 2, w, h)


def osd_quads(draw_rect, layout, text_aspect):
    """Where to draw the OSD box. draw_rect=(x0, y0, w, h) is the on-screen rect of the whole
    frame; layout is "sbs" / "tb" / "mono" (see click_through); text_aspect = width / height
    of the text image. Returns one (x, y, w, h) per eye cell at the same relative position, so
    the text appears at zero disparity in a headset."""
    x0, y0, w, h = draw_rect
    if layout == "sbs":
        cells = [(x0, y0, w / 2, h), (x0 + w / 2, y0, w / 2, h)]
    elif layout == "tb":
        cells = [(x0, y0, w, h / 2), (x0, y0 + h / 2, w, h / 2)]
    else:
        cells = [(x0, y0, w, h)]
    quads = []
    for cx, cy, cw, ch in cells:
        qh = ch * OSD_REL_HEIGHT
        qw = qh * text_aspect
        if qw > cw * OSD_MAX_REL_WIDTH:
            qw = cw * OSD_MAX_REL_WIDTH
            qh = qw / text_aspect
        qx = cx + (cw - qw) / 2
        qy = cy + ch * OSD_REL_TOP
        quads.append((qx, qy, qw, qh))
    return quads


def render_osd_image(text, font_px=OSD_FONT_PX, padding=OSD_PADDING_PX):
    """Render `text` with wx into an RGBA byte buffer: white text on a translucent dark
    rounded box. Returns (rgba_bytes, width, height). Must run on the wx main thread."""
    import numpy as np

    font = wx.Font(wx.FontInfo(wx.Size(0, font_px)).Bold())
    measure = wx.MemoryDC(wx.Bitmap(1, 1))
    measure.SetFont(font)
    tw, th = measure.GetTextExtent(text)
    measure.SelectObject(wx.NullBitmap)

    w, h = int(tw + padding * 2), int(th + padding * 2)
    bmp = wx.Bitmap(w, h, 32)
    bmp.UseAlpha(True)
    dc = wx.MemoryDC(bmp)
    dc.SetBackground(wx.Brush(wx.Colour(0, 0, 0, 0)))
    dc.Clear()
    gc = wx.GraphicsContext.Create(dc)
    gc.SetPen(wx.TRANSPARENT_PEN)
    gc.SetBrush(wx.Brush(wx.Colour(0, 0, 0, 170)))
    gc.DrawRoundedRectangle(0, 0, w, h, padding)
    gc.SetFont(font, wx.Colour(255, 255, 255, 255))
    gc.DrawText(text, padding, padding)
    dc.SelectObject(wx.NullBitmap)

    img = bmp.ConvertToImage()
    rgb = np.frombuffer(bytes(img.GetData()), dtype=np.uint8).reshape(h, w, 3)
    if img.HasAlpha():
        alpha = np.frombuffer(bytes(img.GetAlpha()), dtype=np.uint8).reshape(h, w, 1)
    else:
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    rgba = np.concatenate([rgb, alpha], axis=2)
    return rgba.tobytes(), w, h


CLICK_THROUGH_TOGGLE_KEY = "C"

FPS_TOGGLE_KEY = "F"
FPS_OSD_INTERVAL_MS = 1000

# Global hotkeys (Windows RegisterHotKey): [ / ] with optional Ctrl or Alt work while the viewer
# is running, whichever window has focus. They are taken away from other apps for that time.
HOTKEY_DIVERGENCE_DOWN = 1
HOTKEY_DIVERGENCE_UP = 2
HOTKEY_CONVERGENCE_DOWN = 3
HOTKEY_CONVERGENCE_UP = 4
HOTKEY_FOREGROUND_DOWN = 5
HOTKEY_FOREGROUND_UP = 6
VK_OEM_4 = 0xDB  # "[" on a US layout
VK_OEM_6 = 0xDD  # "]" on a US layout
# id -> (modifiers, virtual key, parameter name, direction)
GLOBAL_HOTKEYS = {
    HOTKEY_DIVERGENCE_DOWN: (0, VK_OEM_4, "divergence", -1),
    HOTKEY_DIVERGENCE_UP: (0, VK_OEM_6, "divergence", +1),
    HOTKEY_CONVERGENCE_DOWN: (wx.MOD_ALT, VK_OEM_4, "convergence", -1),
    HOTKEY_CONVERGENCE_UP: (wx.MOD_ALT, VK_OEM_6, "convergence", +1),
    HOTKEY_FOREGROUND_DOWN: (wx.MOD_CONTROL, VK_OEM_4, "foreground_scale", -1),
    HOTKEY_FOREGROUND_UP: (wx.MOD_CONTROL, VK_OEM_6, "foreground_scale", +1),
}


def hotkey_action(hotkey_id):
    """Global hotkey id -> (parameter name, direction) or None."""
    entry = GLOBAL_HOTKEYS.get(hotkey_id)
    if entry is None:
        return None
    return (entry[2], entry[3])


def key_action(ch, ctrl, alt):
    """Typed character + modifiers (viewer focused) -> (parameter name, direction) or None.
    [ / ] = divergence, Ctrl+[ / ] = foreground scale, Alt+[ / ] = convergence."""
    if ch == "]":
        direction = +1
    elif ch == "[":
        direction = -1
    else:
        return None
    if ctrl and alt:
        return None
    if ctrl:
        return ("foreground_scale", direction)
    if alt:
        return ("convergence", direction)
    return ("divergence", direction)


def format_fps_line(estimated, screenshot, streaming):
    def f(v):
        return "-" if v is None else f"{v:.0f}"

    return f"FPS {f(estimated)} | capture {f(screenshot)} | render {f(streaming)}"


class LocalViewerWindow(wx.Frame):
    def __init__(
        self,
        width,
        height,
        size=(960, 540),
        use_cuda=False,
        device_id=0,
        uncap_fps=False,
        polling_interval=POLLING_INTERVAL,
        on_adjust=None,
        fps_provider=None,
        mouse_forwarder=None,
        stereo_layout="sbs",
        fit_window=False,
    ):
        super().__init__(None, title=WINDOW_TITLE, size=size, style=wx.DEFAULT_FRAME_STYLE | wx.CLIP_CHILDREN)
        self.mouse_forwarder = mouse_forwarder
        if mouse_forwarder is not None and hasattr(mouse_forwarder.backend, "hwnd"):
            # let the forwarder give keyboard focus back to this window after each click
            mouse_forwarder.backend.hwnd = self.GetHandle()
        self.canvas = GLCanvas(
            self,
            width=width,
            height=height,
            use_cuda=use_cuda,
            device_id=device_id,
            uncap_fps=uncap_fps,
            polling_interval=polling_interval,
            mouse_forwarder=mouse_forwarder,
            stereo_layout=stereo_layout,
            fit_window=fit_window,
        )
        # callable(param_name, delta) -> new value, or None when adjustment is not supported
        self.on_adjust = on_adjust
        # callable() -> {"estimated": fps, "screenshot": fps, "streaming": fps} (values may be None)
        self.fps_provider = fps_provider
        self.fps_osd_on = False
        self.fps_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_fps_timer, self.fps_timer)
        self.status = {}  # title segments, e.g. {"3D Strength": "1.2", "Click-through": "OFF"}

        self.Bind(wx.EVT_CLOSE, self.on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self.on_char)
        self.registered_hotkeys = []
        if self.on_adjust is not None:
            self.register_global_hotkeys()

    def register_global_hotkeys(self):
        if sys.platform != "win32":
            return
        for hotkey_id, (modifiers, vk, _name, _direction) in GLOBAL_HOTKEYS.items():
            if self.RegisterHotKey(hotkey_id, modifiers, vk):
                self.registered_hotkeys.append(hotkey_id)
            else:
                print(
                    f"Local Viewer: could not register global hotkey id={hotkey_id} vk=0x{vk:02X}"
                    " (already taken by another app); it only works while the viewer is focused",
                    file=sys.stderr,
                )
        if self.registered_hotkeys:
            self.Bind(wx.EVT_HOTKEY, self.on_hotkey)

    def unregister_global_hotkeys(self):
        for hotkey_id in self.registered_hotkeys:
            self.UnregisterHotKey(hotkey_id)
        self.registered_hotkeys = []

    def on_hotkey(self, evt):
        action = hotkey_action(evt.GetId())
        if action is None or not self.adjust_param(*action):
            evt.Skip()

    def set_status(self, key, value):
        self.status[key] = value
        parts = [WINDOW_TITLE] + [f"{k} {v}" for k, v in self.status.items()]
        self.SetTitle(" | ".join(parts))
        if not self.canvas.closed:
            self.canvas.show_osd(f"{key} {value}")

    def toggle_fps_osd(self):
        if self.fps_provider is None:
            return False
        self.fps_osd_on = not self.fps_osd_on
        if self.fps_osd_on:
            self.on_fps_timer(None)
            self.fps_timer.Start(FPS_OSD_INTERVAL_MS)
        else:
            self.fps_timer.Stop()
            if not self.canvas.closed:
                self.canvas.hide_osd()
        return True

    def on_fps_timer(self, evt):
        if not self.fps_osd_on or self.canvas.closed:
            return
        if self.canvas.osd_temporary_active():
            return  # let a status message ([ / ] etc.) show for its 3 seconds first
        s = self.fps_provider()
        self.canvas.show_osd(format_fps_line(s.get("estimated"), s.get("screenshot"), s.get("streaming")), sticky=True)

    def toggle_fullscreen(self):
        is_full = self.IsFullScreen()
        self.ShowFullScreen(not is_full, style=wx.FULLSCREEN_ALL)

    def escape_fullscreen(self):
        self.ShowFullScreen(False, style=wx.FULLSCREEN_ALL)

    def adjust_param(self, name, direction):
        if self.on_adjust is None:
            return False
        spec = ADJUSTABLE_PARAMS[name]
        value = self.on_adjust(name, direction * spec.step)
        if value is not None:
            self.set_status(spec.label, format_param_value(name, value))
        return True

    def toggle_click_through(self):
        if self.mouse_forwarder is None:
            return False
        self.mouse_forwarder.enabled = not self.mouse_forwarder.enabled
        self.set_status("Click-through", "ON" if self.mouse_forwarder.enabled else "OFF")
        return True

    def on_char(self, evt):
        code = evt.GetKeyCode()
        unicode_key = evt.GetUnicodeKey()
        ch = chr(unicode_key) if unicode_key else ""
        action = key_action(ch, ctrl=evt.ControlDown(), alt=evt.AltDown())
        if code == wx.WXK_ESCAPE and self.IsFullScreen():
            self.toggle_fullscreen()
        elif code == wx.WXK_F11:
            self.toggle_fullscreen()
        elif action is not None and self.adjust_param(*action):
            pass
        elif ch.upper() == CLICK_THROUGH_TOGGLE_KEY and self.toggle_click_through():
            pass
        elif ch.upper() == FPS_TOGGLE_KEY and self.toggle_fps_osd():
            pass
        else:
            evt.Skip()

    def update_frame(self, frame):
        if not self.canvas.closed:
            self.canvas.update_frame(frame)

    def get_fps(self):
        return self.canvas.get_fps()

    def on_close(self, evt):
        self.fps_timer.Stop()
        self.unregister_global_hotkeys()
        self.canvas.destroy()
        evt.Skip()

    def is_closed(self):
        return self.canvas.closed


class LocalViewer:
    def __init__(
        self,
        lock,
        width,
        height,
        use_cuda=False,
        device_id=0,
        uncap_fps=False,
        polling_interval=POLLING_INTERVAL,
        on_adjust=None,
        fps_provider=None,
        mouse_forwarder=None,
        stereo_layout="sbs",
        fit_window=False,
        **_unsupported_kwargs,
    ):
        self.width = width
        self.height = height
        self.lock = lock
        self.op_lock = threading.RLock()
        self.window = None
        self.initialized = False
        self.last_frame_time = 0
        self.use_cuda = use_cuda
        self.device_id = device_id
        self.uncap_fps = uncap_fps
        self.polling_interval = polling_interval
        self.on_adjust = on_adjust
        self.fps_provider = fps_provider
        self.mouse_forwarder = mouse_forwarder
        self.stereo_layout = stereo_layout
        self.fit_window = fit_window

    def stop(self):
        with self.op_lock:
            if self.window is not None:
                window = self.window
                self.window = None
                if not window.is_closed():
                    wx.CallAfter(window.Close)

    def _start(self):
        with self.op_lock:
            if self.window is None:
                self.window = LocalViewerWindow(
                    width=self.width,
                    height=self.height,
                    use_cuda=self.use_cuda,
                    device_id=self.device_id,
                    uncap_fps=self.uncap_fps,
                    polling_interval=self.polling_interval,
                    on_adjust=self.on_adjust,
                    fps_provider=self.fps_provider,
                    mouse_forwarder=self.mouse_forwarder,
                    stereo_layout=self.stereo_layout,
                    fit_window=self.fit_window,
                )
                self.window.Show()
                self.initialized = True

    def start(self):
        """
        Standard start method for use when wx.App is already running on main thread.
        This is used on Linux with wx.Yield() pattern, and on Windows when called from worker thread.
        """
        if not wx.GetApp():
            raise RuntimeError("wx.App is not initialized")
        wx.CallAfter(self._start)

    def set_frame_data(self, frame_data):
        with self.op_lock:
            frame, frame_time = frame_data
            if self.window is not None and self.last_frame_time < frame_time:
                wx.CallAfter(self.window.update_frame, frame)
                self.last_frame_time = frame_time

    def get_fps(self):
        if self.window is not None:
            return self.window.get_fps()
        else:
            return 0.0

    def is_closed(self):
        with self.op_lock:
            if self.window:
                return self.window.is_closed()
            else:
                if self.initialized:
                    return True
                else:
                    return False


def run_local_viewer_cli(worker_callback):
    """
    Platform-aware entry point for running local viewer from CLI.

    Handles platform-specific requirements:
    - Linux: Calls worker directly, which creates wx.App and uses wx.Yield() pattern
    - Windows: Creates wx.App on main thread, runs worker in background thread

    Args:
        worker_callback: Function to run (the processing loop). Should call iw3_desktop_main.
                        On Windows, should NOT create wx.App (init_wxapp=False)
                        On Linux, SHOULD create wx.App (init_wxapp=True)

    This function blocks until the GUI is closed.
    """
    if sys.platform != "win32":
        # Linux: Original wx.Yield() pattern works fine
        # Worker will create wx.App and use wx.Yield() to pump events
        return worker_callback()

    # Windows: Need wx event loop on main thread
    app = wx.App()

    # Create a hidden dummy frame to keep the app alive
    # Without this, app.MainLoop() exits immediately before worker can create the real window
    dummy_frame = wx.Frame(None)
    dummy_frame.Hide()

    # Track worker state
    worker_started = threading.Event()
    worker_exception = [None]

    def worker_target():
        try:
            worker_started.set()
            worker_callback()
        except Exception as e:
            worker_exception[0] = e
            print(f"LocalViewer worker error: {e}", file=sys.stderr)
            import traceback

            traceback.print_exc()
        finally:
            # Exit the event loop when worker finishes
            wx.CallAfter(app.ExitMainLoop)

    worker_thread = threading.Thread(target=worker_target, daemon=False)

    def start_worker():
        worker_thread.start()
        if not worker_started.wait(timeout=5.0):
            print("Warning: Worker thread did not start within 5 seconds", file=sys.stderr)

    # Start worker after event loop begins
    wx.CallAfter(start_worker)

    # Run event loop on main thread (Windows requirement)
    app.MainLoop()

    # Cleanup
    dummy_frame.Destroy()

    # Wait for worker to finish
    if worker_thread and worker_thread.is_alive():
        worker_thread.join(timeout=5.0)

    # Re-raise any exception from worker
    if worker_exception[0]:
        raise worker_exception[0]


def _test():
    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--cuda", action="store_true", help="use cudaMemcpy")
    parser.add_argument("--size", choices=["hd", "4k", "8k"], default="4k", help="frame size")
    parser.add_argument("--fps", type=int, default=2000, help="frame interval")
    parser.add_argument("--fit-window", action="store_true", help="fit window")
    args = parser.parse_args()

    # 4K(SBS)
    # on RTX 3070 Ti Linux,
    #    with --cuda: 293FPS
    # without --cuda:  44FPS
    if args.size == "hd":
        W, H = (1920 * 2, 1080)
    elif args.size == "4k":
        W, H = (3840 * 2, 2160)
    elif args.size == "8k":
        W, H = (7680 * 2, 4320)

    def main():
        lock = threading.RLock()
        server = LocalViewer(
            lock, width=W, height=H, use_cuda=args.cuda, uncap_fps=True, polling_interval=0, fit_window=args.fit_window
        )
        server.start()
        time.sleep(2)
        frames = torch.rand(4, 3, H, W).cuda()
        torch.cuda.synchronize()
        time.sleep(1)
        for i in range(300):
            if server.is_closed():
                break
            frame = frames[i % frames.shape[0]]
            server.set_frame_data((frame, time.perf_counter()))
            time.sleep(1 / args.fps)

        print(f"{W}x{H}, {round(server.get_fps(), 2)}FPS")
        print("CTRL+C to exit")
        server.stop()

    def start():
        threading.Thread(target=main).start()

    app = wx.App()
    frame = wx.Frame(None)  # noqa
    wx.CallAfter(start)
    app.MainLoop()


if __name__ == "__main__":
    _test()
