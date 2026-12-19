import math
import moderngl
import sys
import pygame
from pathlib import Path
import numpy as np
import cv2
from controls import Controls, DEFAULTS

WORLD_SIZE = 1024
FPS = 60
TRAIL_MODE = "Neural + Plasma + Trails"
ENGINES = ("Neural + Plasma", TRAIL_MODE, "Plasma", "Neural 2.0")

# Umowne częstotliwości odniesienia EEG, spowolnione na potrzeby animacji.
# N2 reprezentuje tło theta, REM ma rytm mieszany bez jednej częstotliwości.
SHIMMER_MODES = (
    ("Czuwanie", 10.0),
    ("N1 Zasypianie", 6.0),
    ("N2 Lekki sen", 5.0),
    ("N3 Głęboki sen", 1.5),
    ("REM", 7.0),
)
SHIMMER_SLOWDOWN = 30.0

NOISE_OCTAVES = 16               # było 4

PLASMA_EDGE_SHARPNESS = 6.0
PLASMA_INTENSITY = 2.2
CENTER_DETAIL_POWER = 3.2
ROTATION_DEG_PER_SEC = 2.0
WAVE_SPEED = 0.13  # część szerokości ekranu na sekundę
NEURAL_TIME_SCALE = 0.355
WAVE_SPACING = 0.38
WAVE_WIDTH = 0.082
WAVE_STRENGTH = 0.372

class VideoMemory:
    def __init__(self, path, ctx):
        self.ctx = ctx
        self.texture = None
        self.counter = 0
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Nie mogę otworzyć wideo: {path}")

    def read_frame(self):
        self.counter = (self.counter + 1) % 4
        if self.counter == 1:
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if ok:
                if self.texture is None:
                    self.texture = self.ctx.texture(frame.shape[1::-1], 3)
                self.texture.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return self.texture

    def release(self):
        self.cap.release()
        if self.texture is not None:
            self.texture.release()


def _seed_offsets(seeds):
    """Zamienia listę seedów na stabilne offsety (ox, oy) dla fbm."""
    out = []
    for s in seeds:
        # deterministycznie rozbijamy seed na 2 floaty
        # (tu prosto; możesz podmienić na coś bardziej fancy)
        ox = (s * 37.13) % 1000.0
        oy = (s * 91.70) % 1000.0
        out.append((ox, oy))
    return out


def generate_noise_maps(bg_w: int, bg_h: int, scale: float, freq: float, octaves: int, seeds) -> list[np.ndarray]:
    """
    Generuje listę map noise (float32) o rozmiarze [bg_h, bg_w].
    freq: częstotliwość próbkowania (np. 0.008)
    """
    maps: list[np.ndarray] = []
    offsets = _seed_offsets(seeds)

    for (ox, oy) in offsets:
        x = (np.arange(bg_w)[None, :] + 0.5) * scale * freq + ox
        y = (np.arange(bg_h)[:, None] + 0.5) * scale * freq + oy
        m = np.zeros((bg_h, bg_w), dtype=np.float64)
        # Przetwarzaj pasami, aby ograniczyć pamięć tymczasową przy dużym ekranie.
        for start in range(0, bg_h, 64):
            rows = slice(start, start + 64)
            for k in range(octaves):
                step = 2 ** k
                m[rows] += (value_noise(x * step, y[rows] * step) - 0.5) / step
        maps.append(m.astype(np.float32))

    return maps


def save_noise_cache(cache_dir: str | Path, base_maps: list[np.ndarray], shimmer_maps: list[np.ndarray]) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for i, m in enumerate(base_maps):
        np.save(cache_dir / f"base_{i}.npy", m)

    for i, m in enumerate(shimmer_maps):
        np.save(cache_dir / f"shimmer_{i}.npy", m)


def load_noise_cache(cache_dir: str | Path, count: int = 3) -> tuple[list[np.ndarray], list[np.ndarray]]:
    cache_dir = Path(cache_dir)

    base_maps = []
    shimmer_maps = []
    for i in range(count):
        base_maps.append(np.load(cache_dir / f"base_{i}.npy"))
        shimmer_maps.append(np.load(cache_dir / f"shimmer_{i}.npy"))

    return base_maps, shimmer_maps


def ensure_noise_cache(
    cache_dir: str | Path,
    bg_w: int,
    bg_h: int,
    scale: float,
    base_freq: float,
    shimmer_freq: float,
    octaves: int,
    base_seeds=(1, 2, 3),
    shimmer_seeds=(101, 102, 103),
    count: int = 3,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Jeśli cache istnieje i pasuje rozmiarami → wczytaj.
    Jeśli nie → wygeneruj 3 + 3 mapy i zapisz.
    """
    cache_dir = Path(cache_dir)
    expected = [cache_dir / f"base_{i}.npy" for i in range(count)] + [cache_dir / f"shimmer_{i}.npy" for i in range(count)]
    have_all = all(p.exists() for p in expected)

    if have_all:
        print("Reading noise and shimmer from cache")
        base_maps, shimmer_maps = load_noise_cache(cache_dir, count=count)

        # szybka walidacja rozmiaru (żeby nie użyć starego cache po zmianie SCALE/W/H)
        ok = True
        for m in base_maps + shimmer_maps:
            if m.shape != (bg_h, bg_w):
                ok = False
                break

        if ok:
            return base_maps, shimmer_maps

    # jeśli nie ma cache albo nie pasuje → generuj
    print("Generating noise cache")
    base_maps = generate_noise_maps(bg_w, bg_h, scale, base_freq, octaves, seeds=base_seeds)
    print("Generating shimmer cache")
    shimmer_maps = generate_noise_maps(bg_w, bg_h, scale, shimmer_freq, octaves, seeds=shimmer_seeds)

    save_noise_cache(cache_dir, base_maps, shimmer_maps)
    return base_maps, shimmer_maps


def hash2(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    n = (ix * 374761393 + iy * 668265263) ^ (ix * 1274126177)
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0xFFFFFFFF) / 4294967296.0

def value_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ix = x.astype(np.uint64)
    iy = y.astype(np.uint64)
    fx = x - ix
    fy = y - iy

    v00 = hash2(ix, iy)
    v10 = hash2(ix + 1, iy)
    v01 = hash2(ix, iy + 1)
    v11 = hash2(ix + 1, iy + 1)

    sx = fx * fx * (3 - 2 * fx)
    sy = fy * fy * (3 - 2 * fy)

    a = v00 + (v10 - v00) * sx
    b = v01 + (v11 - v01) * sx
    return a + (b - a) * sy

def desktop_noise(w, h):
    return ensure_noise_cache(
        Path(__file__).parent / ".noise_cache" / f"{w}x{h}-o{NOISE_OCTAVES}",
        w, h, WORLD_SIZE / min(w, h), 0.0065, 0.013, NOISE_OCTAVES,
        (11, 22, 33), (111, 222, 333),
    )


MEMORY_TINT = 0.7  # 0 = oryginalne kolory, 1 = wyłącznie błękit plazmy
MEMORY_START = 0.35
MEMORY_FULL = 0.43


VERTEX_SHADER = """#version 330
        void main() {
            vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
            gl_Position = vec4(p*2.0-1.0,0.0,1.0);
        }"""


class NeuralField:
    STEP = 1 / 120

    def __init__(self, ctx, size, maps):
        self.ctx = ctx
        scale = 420 / min(size)
        grid = tuple(round(d * scale) for d in size)
        self.tissues = []
        for base, detail in zip(*maps):
            coarse = cv2.resize(base, grid, interpolation=cv2.INTER_AREA)
            fine = cv2.resize(detail, grid, interpolation=cv2.INTER_AREA)
            smooth = cv2.GaussianBlur(coarse, (0, 0), 8)
            branches = cv2.GaussianBlur(fine, (0, 0), 5)
            tissue = np.stack((smooth, branches, coarse, fine), axis=-1)
            tex = ctx.texture(grid, 4, tissue.astype(np.float16), dtype="f2")
            tex.repeat_x = tex.repeat_y = False
            self.tissues.append(tex)
        self.rng = np.random.default_rng(42)
        self.focus_index = -1
        self.focus = None
        self.extent = np.array(grid) / min(grid)
        self.buffers = []
        for _ in range(2):
            tex = ctx.texture(grid, 4, dtype="f2")
            tex.repeat_x = tex.repeat_y = False
            buffer = ctx.framebuffer([tex])
            buffer.clear()
            self.buffers.append(buffer)
        ctx.screen.use()
        self.program = ctx.program(vertex_shader=VERTEX_SHADER,
                                   fragment_shader=Path(__file__).with_name("neural.frag").read_text())
        self.quad = ctx.vertex_array(self.program, [])
        for unit, name in enumerate(("previous", "fibers", "memoryImage")):
            self.program[name].value = unit
        self.program["nextFibers"].value = 5
        self.memory_shift = np.zeros(2)
        self.direction = np.zeros(2)
        self.velocity = np.zeros(2)
        self.elapsed = self.pending = 0.0

    def choose_focus(self):
        # Favor fresh areas next to a recent discharge, with some spontaneous activity.
        charge = self.buffers[0].color_attachments[0]
        charge.build_mipmaps(max_level=4)
        charge.filter = (moderngl.LINEAR, moderngl.LINEAR)
        w, h = (n // 16 for n in charge.size)
        data = np.frombuffer(charge.read(level=4), np.float16).reshape(h, w, 4)
        fatigue = data[:, :, 1].astype(np.float32)
        nearby = cv2.GaussianBlur(fatigue, (0, 0), 3.5, borderType=cv2.BORDER_CONSTANT)
        y, x = np.indices((h, w))
        edge = np.minimum(np.minimum(x, w-1-x), np.minimum(y, h-1-y))
        weights = (0.0015 + nearby**2 * 6) * np.exp(-7*fatigue) * np.clip(edge/4, 0, 1)
        row, col = divmod(self.rng.choice(w*h, p=weights.ravel()/weights.sum()), w)
        return tuple(((np.array([col, row])+0.5)/(w, h)-0.5)*self.extent)

    def advance(self, dt, envelope, show_memory, settings):
        # Limit catch-up after a pause without increasing the integration step.
        self.pending += min(dt, 0.05) * NEURAL_TIME_SCALE * settings["speed"]
        # Recenter only while the memory is invisible.
        hidden = not show_memory or envelope < MEMORY_START
        if hidden:
            self.memory_shift.fill(0)
        self.program["turbulence"].value = settings["turbulence"]
        self.program["transport"].value = (settings["reach"], settings["loss"], settings["trace"], settings["trigger"])
        self.program["envelope"].value = envelope
        self.program["showMemory"].value = show_memory
        while self.pending >= self.STEP:
            self.pending -= self.STEP
            self.elapsed += self.STEP
            focus_index = int(self.elapsed / 1.65)
            if focus_index != self.focus_index:
                self.focus_index = focus_index
                next_focus = self.choose_focus()
                # One direction for the whole frame, from the old focus to the new one.
                delta = np.asarray(next_focus) - self.focus if self.focus is not None else np.asarray(next_focus)
                self.direction = delta / max(np.linalg.norm(delta), 1e-8)
                self.program["lastFocus"].value = self.focus or next_focus
                self.focus = next_focus
                self.program["focus"].value = self.focus
            self.velocity += (self.direction - self.velocity) * (1 - math.exp(-self.STEP / 0.21))
            if not hidden:
                self.memory_shift += self.velocity * (0.055 * self.STEP * settings["flow"]) / self.extent
            self.program["memoryShift"].value = tuple(self.memory_shift)
            phase = self.elapsed / 3.7
            index = int(phase) % len(self.tissues)
            self.tissues[index].use(1)
            self.tissues[(index+1) % len(self.tissues)].use(5)
            self.program["phase"].value = phase % 1
            self.program["time"].value = self.elapsed
            self.buffers[0].color_attachments[0].use(0)
            self.buffers[1].use()
            self.quad.render(vertices=3)
            self.buffers.reverse()
        self.ctx.screen.use()


class AfterglowLayer:
    """Independent, memory-free trails. No feedback into NeuralField."""
    STEP = 1 / 60

    def __init__(self, ctx, grid):
        self.ctx = ctx
        self.buffers = []
        for _ in range(2):
            tex = ctx.texture(grid, 1, dtype="f2")
            tex.repeat_x = tex.repeat_y = False
            buffer = ctx.framebuffer([tex])
            buffer.clear()
            self.buffers.append(buffer)
        ctx.screen.use()
        self.program = ctx.program(vertex_shader=VERTEX_SHADER,
                                   fragment_shader=Path(__file__).with_name("trails.frag").read_text())
        self.program["history"].value = 6
        self.program["firstMap"].value = 0
        self.program["nextMap"].value = 1
        self.quad = ctx.vertex_array(self.program, [])
        self.pending = self.elapsed = 0.0

    def advance(self, dt, fade):
        self.pending += min(dt, 0.05)
        self.program["fade"].value = fade
        while self.pending >= self.STEP:
            self.pending -= self.STEP
            self.elapsed += self.STEP
            self.program["time"].value = self.elapsed
            self.buffers[0].color_attachments[0].use(6)
            self.buffers[1].use()
            self.quad.render(vertices=3)
            self.buffers.reverse()
        self.ctx.screen.use()
        self.buffers[0].color_attachments[0].use(6)


def create_renderer(ctx, size):
    program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=Path(__file__).with_name("plasma.frag").read_text())
    for unit, name in enumerate(("firstMap", "nextMap", "memoryImage", "hud", "activity")):
        program[name].value = unit
    program["trails"].value = 6
    program["size"].value = size
    program["wave"].value = WAVE_SPEED, WAVE_SPACING, WAVE_WIDTH, WAVE_STRENGTH
    program["power"].value = CENTER_DETAIL_POWER
    program["intensity"].value = PLASMA_INTENSITY
    program["thresholds"].value = MEMORY_START, MEMORY_FULL
    program["memoryTint"].value = MEMORY_TINT
    return program, ctx.vertex_array(program, [])


def main():
    pygame.init()
    pygame.display.set_caption("Hypnagogi simulation")
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    flags = pygame.FULLSCREEN | pygame.OPENGL | pygame.DOUBLEBUF
    pygame.display.set_mode(pygame.display.get_desktop_sizes()[0], flags, vsync=1)
    ctx = moderngl.create_context()
    size = ctx.screen.size
    bg_w, bg_h = size
    print("Fullscreen", size, ctx.info["GL_RENDERER"])
    program, quad = create_renderer(ctx, size)
    maps = desktop_noise(*size)
    field = NeuralField(ctx, size, maps)
    trails = None
    engine_index = 0
    noise = [ctx.texture(size, 2, np.stack(pair, axis=-1), dtype="f4")
             for pair in zip(*maps)]
    del maps
    for tex in noise:
        tex.repeat_x = tex.repeat_y = False

    memories = Path(__file__).resolve().parent / "memories"
    images = {}
    for i in range(1, 5):
        image = pygame.image.load(str(memories / f"{i}.png"))
        images[i] = ctx.texture(image.get_size(), 3, pygame.image.tobytes(image, "RGB"))
    video_path = memories / "clip3.mp4"
    video = None
    selected = 1
    mode = 3  # N3 – głęboki sen
    pulse_phase = 0.0
    auto_cycle = True
    was_visible = False
    keys = {pygame.K_0 + i: i for i in range(6)}
    labels = ["0 Off", "1", "2", "3", "4", "5 Video"]
    font = menu_font = pygame.font.SysFont("arial", max(16, bg_h // 55))
    strip = font.get_height() + 24
    screen = pygame.Surface((bg_w, strip * 2), pygame.SRCALPHA)
    hud = ctx.texture(screen.get_size(), 4)
    hud.use(3)
    controls = Controls(ctx, size)
    program["panel"].value = 7
    program["panelRect"].value = tuple(controls.rect)
    mist_time = 0.0
    clock = pygame.time.Clock()
    t = 0.0
    running = True
    print("Simulating Hypnagogi")
    while running:
        dt = clock.tick(FPS) / 1000.0
        t += dt


        for event in pygame.event.get():
            if ENGINES[engine_index] in (ENGINES[0], TRAIL_MODE) and controls.handle(event):
                continue
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_n:
                    engine_index = (engine_index + 1) % len(ENGINES)
                    controls.visible = False
                    controls.drag = None
                elif event.key == pygame.K_SPACE:
                    mode = (mode + 1) % len(SHIMMER_MODES)
                elif event.key == pygame.K_a:
                    auto_cycle = not auto_cycle
                    was_visible = False
                    if auto_cycle and selected not in images:
                        if video is not None:
                            video.release()
                            video = None
                        selected = 1
                elif event.key in keys:
                    auto_cycle = False
                    choice = keys[event.key]
                    if choice == selected:
                        continue
                    if choice == 5:
                        try:
                            video = VideoMemory(str(video_path), ctx)
                        except FileNotFoundError as error:
                            print(error)
                            labels[5] = "5 N/A"
                            continue
                        labels[5] = "5 Video"
                    elif video is not None:
                        video.release()
                        video = None
                    selected = choice

        engine = ENGINES[engine_index]
        combined = engine in (ENGINES[0], TRAIL_MODE)
        settings = controls.values if combined else DEFAULTS
        mist_time += dt * settings["drift"]
        program["neuralEdge"].value = settings["neural_edge"]
        program["mistTime"].value = mist_time
        program["look"].value = (settings["mist"], settings["edge"], settings["scale"], settings["light"])
        phase = ((mist_time if combined else t) * 0.10) % 3.0
        i0 = int(phase) % 3
        i1 = (i0 + 1) % 3
        f = phase - int(phase)
        f = f * f * (3 - 2 * f)  # smoothstep
        program["fade"].value = f
        program["time"].value = t
        program["angle"].value = math.radians(t * ROTATION_DEG_PER_SEC)
        mode_name, reference_hz = SHIMMER_MODES[mode]
        period = SHIMMER_SLOWDOWN / reference_hz
        pulse_phase = (pulse_phase + dt / period) % 1.0
        # Łagodne narastanie i wygaszanie. Szum różnicuje jasność, nie tempo.
        envelope = 0.5 - 0.5 * math.cos(math.tau * pulse_phase)
        program["envelope"].value = envelope
        if auto_cycle:
            # Górna granica jasności gwarantuje, że obie skale już wygasły.
            visible = PLASMA_INTENSITY * envelope > MEMORY_START
            if was_visible and not visible:
                selected = selected % len(images) + 1
            was_visible = visible

        memory = video.read_frame() if video is not None else images.get(selected)
        program["showMemory"].value = memory is not None
        if memory is None:
            images[1].use(2)  # OpenGL wymaga poprawnej tekstury nawet przy wyłączonej warstwie.
        else:
            memory.use(2)

        if engine != "Plasma":
            field.advance(dt, envelope, memory is not None, settings)
        program["neural"].value = engine != "Plasma"
        program["plasmaEnabled"].value = engine != "Neural 2.0"
        field.buffers[0].color_attachments[0].use(4)
        program["memoryShift"].value = tuple(field.memory_shift) if engine != "Plasma" else (0, 0)
        noise[i0].use(0)
        noise[i1].use(1)
        program["showTrails"].value = engine == TRAIL_MODE
        if engine == TRAIL_MODE:
            if trails is None:
                trails = AfterglowLayer(ctx, field.buffers[0].size)
            trails.advance(dt, f)
        else:
            noise[i0].use(6)  # Keep the inactive sampler bound on macOS.

        screen.fill((0, 0, 0, 0))
        x = 10
        for index, label in enumerate(labels):
            active = index == selected
            color = (60, 225, 255) if active else (160, 180, 195)
            pygame.draw.circle(screen, color, (x, strip + strip // 2), 4, 0 if active else 1)
            text = menu_font.render(label, True, color)
            screen.blit(text, text.get_rect(midleft=(x + 8, strip + strip // 2)))
            x += text.get_width() + 22

        auto_color = (60, 225, 255) if auto_cycle else (160, 180, 195)
        auto_text = menu_font.render("A Auto ON" if auto_cycle else "A Auto", True, auto_color)
        screen.blit(auto_text, auto_text.get_rect(midright=(bg_w - 8, strip + strip // 2)))

        mode_text = menu_font.render(f"Spacja   {mode_name}   {period:.1f} s", True, (160, 180, 195))
        screen.blit(mode_text, mode_text.get_rect(topright=(bg_w - 8, 8)))

        title = menu_font.render(f"N   {engine}", True, (60, 225, 255))
        screen.blit(title, title.get_rect(midtop=(bg_w // 2, 8)))
        fps = clock.get_fps()
        fps_text = font.render(f"{fps:5.1f} FPS", True, (40, 200, 255))
        screen.blit(fps_text, (10, 10))
        if combined:
            hint = menu_font.render("Enter   Parametry", True, (160, 180, 195))
            screen.blit(hint, hint.get_rect(center=(bg_w//2, strip + strip//2)))
        controls.draw()
        program["showPanel"].value = controls.visible
        hud.write(pygame.image.tobytes(screen, "RGBA"))
        quad.render(vertices=3)
        pygame.display.flip()

    if video is not None:
        video.release()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
