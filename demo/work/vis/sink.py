"""Where rendered frames go: a video file (ffmpeg), a live window (OpenCV), or both.

Live mode keeps to the wall clock: if drawing falls behind, frames are skipped (the
scene state still advances), so the motion plays at its real speed on slower PCs.
Speech clips are played as they start (winsound on Windows, aplay/afplay elsewhere)."""
import os, sys, time, subprocess, shutil


def ffmpeg_exe():
    """ffmpeg on the PATH, else the copy that the imageio-ffmpeg package brings"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg not found: run SETUP_ONCE.bat (it installs imageio-ffmpeg)")


class Sink:
    def __init__(self, W, H, FPS, out=None, live=False, title="CoNSA class demo", crf=21):
        # a window and a file at once would make the window wait for every saved frame; the
        # demo makes the file first and then plays it instead
        if out and live:
            live = False
        self.W, self.H, self.FPS, self.live, self.title = W, H, FPS, live, title
        self.n = 0; self.t0 = None; self.ff = None; self.closed = False
        if out:
            self.ff = subprocess.Popen([ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                                        "-preset", "medium", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        self.dry = bool(os.environ.get("CONSA_LIVE_DRY"))           # tests without a screen
        if live and not self.dry:
            import cv2
            self.cv2 = cv2
            if True:
                cv2.namedWindow(title, cv2.WINDOW_NORMAL); cv2.resizeWindow(title, W, H)

    def write(self, draw):
        """draw() returns an HxWx3 uint8 RGB frame. Returns False if the viewer closed the window."""
        if self.closed:
            return False
        if self.t0 is None:
            self.t0 = time.perf_counter()
        due = self.t0 + self.n / self.FPS
        late = self.live and time.perf_counter() - due > 1.5 / self.FPS
        frame = None
        if self.ff is not None or not late:
            frame = draw()
        if self.ff is not None:
            self.ff.stdin.write(frame.tobytes())
        if self.live and not self.dry:
            if not late and frame is not None:
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                self.cv2.imshow(self.title, frame[:, :, ::-1])
            # handle window events on every frame, drawn or skipped, so Windows never marks it "Not Responding"
            k = self.cv2.waitKey(1) & 0xFF
            if k == 27 or self.cv2.getWindowProperty(self.title, self.cv2.WND_PROP_VISIBLE) < 1:
                self.closed = True
        elif self.live and not late:
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        self.n += 1
        if not self.live and self.n % (self.FPS * 2) == 0:
            print(f"  made {self.n / self.FPS:.0f} s of video", flush=True)
        return not self.closed

    def play(self, wav):
        if not self.live or self.dry:
            return
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            player = shutil.which("aplay") or shutil.which("afplay")
            if player:
                subprocess.Popen([player, wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def close(self, hold=True):
        if self.ff is not None:
            self.ff.stdin.close(); self.ff.wait()
        if self.live and not self.dry:
            if hold and not self.closed:
                self.cv2.waitKey(0)        # keep the last frame until a key is pressed
            self.cv2.destroyAllWindows()
