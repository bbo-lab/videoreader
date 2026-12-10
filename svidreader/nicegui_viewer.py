from nicegui import ui
import numpy as np
import base64
from io import BytesIO
from PIL import Image

from svidreader.video_supplier import VideoSupplier


class NiceGUIViewer(VideoSupplier):
    def __init__(self, reader, framerate=None, host='0.0.0.0', port=8080):
        super().__init__(n_frames=reader.n_frames, inputs=(reader,))

        self.reader = reader
        self.framerate = float(framerate) if framerate is not None else None

        # ---------------- Register page ----------------
        @ui.page('/')
        def main_page():
            self.build_ui()

        # ---------------- Start server ----------------
        ui.run(host=host, port=port, reload=False, workers=1)

    # ---------------- UI ----------------

    def build_ui(self):
        self.frame = 0
        self.play = 0
        self.updating = False
        self.current_frame = None

        with ui.column():
            self.image = ui.image().style('width: 800px')

            with ui.row():
                self.slider = ui.slider(min=0, max=self.n_frames - 1, value=0)
                self.slider.on('change', self.on_slider)
                self.slider.style('width: 800px')

                ui.button('<', on_click=lambda: self.step(-1))
                ui.button('■', on_click=self.stop)
                ui.button('>', on_click=lambda: self.step(1))

                self.input_frame = ui.input(value='0').props('size=5')
                self.input_frame.on('keydown.enter', self.on_frame_input)

                if self.framerate is not None:
                    self.input_time = ui.input(value='0').props('size=5')
                    self.input_time.on('keydown.enter', self.on_time_input)
                else:
                    self.input_time = None

        # timers (like QTimer)
        ui.timer(0.02, self.play_loop)
        ui.timer(0.0, lambda: self.update_frame(0), once=True)

    # ---------------- Core ----------------

    def read(self, index, source=None, force_type=None):
        self.frame = int(np.clip(index, 0, self.n_frames - 1))

        img = VideoSupplier.convert(
            self.inputs[0].read(self.frame, force_type=force_type),
            np
        )

        self.current_frame = img
        self.update_ui(img)
        return img

    def update_frame(self, index):
        if self.updating:
            return
        self.read(index)

    # ---------------- UI Update ----------------

    def update_ui(self, img):
        self.updating = True

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)

        pil_img = Image.fromarray(img)
        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        b64 = base64.b64encode(buffer.getvalue()).decode()

        self.image.set_source(f'data:image/png;base64,{b64}')

        # sync controls
        self.slider.value = self.frame
        self.input_frame.value = str(self.frame)

        if self.framerate is not None:
            self.input_time.value = f"{self.frame / self.framerate:.2f}"

        self.updating = False

    # ---------------- Controls ----------------

    def on_slider(self, e):
        if not self.updating:
            self.update_frame(int(self.slider.value))

    def on_frame_input(self, e):
        try:
            self.update_frame(int(self.input_frame.value))
        except:
            pass

    def on_time_input(self, e):
        if self.framerate is None:
            return
        try:
            frame = int(round(float(self.input_time.value) * self.framerate))
            self.update_frame(frame)
        except:
            pass

    def step(self, direction):
        self.play = 0
        self.update_frame(self.frame + direction)

    def start(self, direction):
        self.play = direction

    def stop(self):
        self.play = 0

    # ---------------- Playback ----------------

    def play_loop(self):
        if self.play != 0 and not self.updating:
            self.update_frame(self.frame + self.play)