import math
import moderngl
import sys
import pygame
from pathlib import Path
import numpy as np
import cv2

WORLD_SIZE = 1024
FPS = 60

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

PLASMA_EDGE_SHARPNESS = 3.0
PLASMA_INTENSITY = 1.2
CENTER_DETAIL_POWER = 3.2
ROTATION_DEG_PER_SEC = 2.0
WAVE_SPEED = 0.13  # część szerokości ekranu na sekundę
WAVE_SPACING = 0.38
WAVE_WIDTH = 0.082
WAVE_STRENGTH = 0.72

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


MEMORY_TINT = 0.6  # 0 = oryginalne kolory, 1 = wyłącznie błękit plazmy
MEMORY_START = 0.15
MEMORY_FULL = 0.43


def create_renderer(ctx, size):
    program = ctx.program(vertex_shader="""#version 330
        void main() {
            vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
            gl_Position = vec4(p*2.0-1.0,0.0,1.0);
        }""", fragment_shader=Path(__file__).with_name("plasma.frag").read_text())
    for unit, name in enumerate(("firstMap", "nextMap", "memoryImage", "hud")):
        program[name].value = unit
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
    noise = [ctx.texture(size, 2, np.stack(pair, axis=-1), dtype="f4")
             for pair in zip(*desktop_noise(*size))]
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
    clock = pygame.time.Clock()
    t = 0.0
    running = True
    print("Simulating Hypnagogi")
    while running:
        dt = clock.tick(FPS) / 1000.0
        t += dt


        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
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

        phase = (t * 0.10) % 3.0
        i0 = int(phase) % 3
        i1 = (i0 + 1) % 3
        f = phase - int(phase)
        f = f * f * (3 - 2 * f)  # smoothstep
        noise[i0].use(0)
        noise[i1].use(1)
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

        fps = clock.get_fps()
        fps_text = font.render(f"{fps:5.1f} FPS", True, (40, 200, 255))
        screen.blit(fps_text, (10, 10))
        hud.write(pygame.image.tobytes(screen, "RGBA"))
        quad.render(vertices=3)
        pygame.display.flip()

    if video is not None:
        video.release()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
