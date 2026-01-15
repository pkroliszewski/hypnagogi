import math
import random
import sys
import pygame
import os
from pathlib import Path
import numpy as np
import cv2

W, H = 1024, 1024
FPS = 60

# >>> Wydajność:
SCALE = 3                       # było 3
BG_UPDATE_EVERY = 1             # aktualizuj tło co N klatek
NOISE_OCTAVES = 16               # było 4

PLASMA_EDGE_SHARPNESS = 3.0
PLASMA_INTENSITY = 1.2
CENTER_DETAIL_POWER = 3.2

class VideoMap:
    def __init__(self, path: str, target_w: int, target_h: int, loop: bool = True, slow_factor=4):
        self.path = path
        self.target_w = target_w
        self.target_h = target_h
        self.loop = loop
        self.slow_factor = slow_factor
        self._counter = 0

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Nie mogę otworzyć wideo: {path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not self.fps or self.fps <= 1:
            self.fps = 30.0  # fallback

        self._last_map = np.zeros((target_h, target_w), dtype=np.float32)

    def read_map(self) -> np.ndarray:
        self._counter += 1
        if self._counter % self.slow_factor != 0:
            return self._last_map  # pokazuj tę samą klatkę

        ok, frame = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                return self._last_map  # fallback

        # frame: BGR uint8 (H,W,3)
        frame = cv2.resize(frame, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA)
        #frame = 255 - frame

        # luminancja (percepcyjna)
        b = frame[..., 0].astype(np.float32)
        g = frame[..., 1].astype(np.float32)
        r = frame[..., 2].astype(np.float32)
        lum = (0.0722 * b + 0.7152 * g + 0.2126 * r) / 255.0  # 0..1

        # delikatne podbicie kontrastu (żeby było rozpoznawalne)
        lum = np.clip((lum - 0.5) * 1.35 + 0.5, 0.0, 1.0).astype(np.float32)

        self._last_map = lum
        return lum

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass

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


def generate_noise_maps(bg_w: int, bg_h: int, scale: int, freq: float, octaves: int, seeds) -> list[np.ndarray]:
    """
    Generuje listę map noise (float32) o rozmiarze [bg_h, bg_w].
    freq: częstotliwość próbkowania (np. 0.008)
    """
    maps: list[np.ndarray] = []
    offsets = _seed_offsets(seeds)

    for (ox, oy) in offsets:
        m = np.zeros((bg_h, bg_w), dtype=np.float32)
        for y in range(bg_h):
            py = (y + 0.5) * scale
            for x in range(bg_w):
                px = (x + 0.5) * scale
                m[y, x] = fbm(px * freq + ox, py * freq + oy, octaves)
        maps.append(m)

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
    scale: int,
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


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)

def hash2(ix: int, iy: int) -> float:
    n = (ix * 374761393 + iy * 668265263) ^ (ix * 1274126177)
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0xFFFFFFFF) / 4294967296.0

def value_noise(x: float, y: float) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy

    v00 = hash2(ix, iy)
    v10 = hash2(ix + 1, iy)
    v01 = hash2(ix, iy + 1)
    v11 = hash2(ix + 1, iy + 1)

    sx = smoothstep(fx)
    sy = smoothstep(fy)

    a = v00 + (v10 - v00) * sx
    b = v01 + (v11 - v01) * sx
    return a + (b - a) * sy

def fbm(x: float, y: float, octaves=3) -> float:
    amp = 0.5
    freq = 1.0
    total = 0.0
    for _ in range(octaves):
        total += amp * (value_noise(x * freq, y * freq) * 2 - 1)
        freq *= 2.0
        amp *= 0.5
    return total

def load_image_shimmer_map(path: str, target_w: int, target_h: int) -> np.ndarray:
    """
    Ładuje PNG, robi grayscale 0..1, dopasowuje rozmiar do (target_w, target_h).
    Zwraca float32 array shape: (target_h, target_w) w zakresie 0..1.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nie znaleziono pliku: {path}")

    surf = pygame.image.load(path).convert()  # szybciej niż convert_alpha dla grayscale
    w, h = surf.get_size()

    if (w, h) != (target_w, target_h):
        surf = pygame.transform.smoothscale(surf, (target_w, target_h))

    # pygame.surfarray.array3d zwraca (w, h, 3) -> przestawiamy na (h, w, 3)
    rgb = pygame.surfarray.array3d(surf).swapaxes(0, 1).astype(np.float32)

    # luminancja (percepcyjnie)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    lum /= 255.0  # 0..1

    # delikatne podbicie kontrastu, żeby było rozpoznawalne (możesz stroić)
    lum = np.clip((lum - 0.5) * 1.35 + 0.5, 0.0, 1.0).astype(np.float32)

    return lum, surf



def main():
    print("Starting Hypnagogi simulation")
    pygame.init()
    font = pygame.font.SysFont("consolas", 8)

    pygame.display.set_caption("Hypnagogi simulation")
    clock = pygame.time.Clock()

    bg_w = W // SCALE
    bg_h = H // SCALE

    screen = pygame.display.set_mode((bg_w, bg_h), pygame.SCALED)

    bg = pygame.Surface((bg_w, bg_h))

    print("Loading memories")
    img_map,surf4 = load_image_shimmer_map("memories/1.png", bg_w, bg_h)
    img_map2,surf2 = load_image_shimmer_map("memories/2.png", bg_w, bg_h)
    img_map3,surf3 = load_image_shimmer_map("memories/4.png", bg_w, bg_h)

    print("Loading video memories")
    video = VideoMap("memories/clip3.mp4", bg_w, bg_h, loop=True, slow_factor=4)


    CACHE_DIR = ".noise_cache"

    # Ustal częstotliwości osobno:
    BASE_FREQ = 0.0065      # „większe plamy”
    SHIMMER_FREQ = 0.013    # „drobniejszy detal do jarzenia”

    print("Loading Universe carrier wave")
    base_maps, shimmer_maps = ensure_noise_cache(
        CACHE_DIR,
        bg_w=bg_w,
        bg_h=bg_h,
        scale=SCALE,
        base_freq=BASE_FREQ,
        shimmer_freq=SHIMMER_FREQ,
        octaves=NOISE_OCTAVES,  # użyj swojego parametru
        base_seeds=(11, 22, 33),
        shimmer_seeds=(111, 222, 333),
        count=3,
    )

    print("Initializing quantum equations")
    cx, cy = W * 0.5, H * 0.52
    base_a, base_b = W * 0.23, H * 0.18
    drift_tx = random.random() * 999
    drift_ty = random.random() * 999
    morph_t = random.random() * 999
    t = 0.0
    rgb_buf = bytearray(bg_w * bg_h * 3)

    frame = 0

    # --- stała mapa centrum (raz) ---
    xs = (np.arange(bg_w) + 0.5) * SCALE
    ys = (np.arange(bg_h) + 0.5) * SCALE
    PX, PY = np.meshgrid(xs, ys)  # shape: (bg_h, bg_w)

    RX = (PX - W * 0.5) / (W )
    RY = (PY - H * 0.5) / (H )
    RX1 = (PX - W * 0.5) / (W * 0.5)
    RY1 = (PY - H * 0.5) / (H * 0.5)
    R = np.sqrt(RX * RX + RY * RY)
    R1 = np.sqrt(RX1 * RX1 + RY1 * RY1)
    # w init:
    R = np.clip(R, 0, 2).astype(np.float32)   # zachowaj do użycia dynamicznie
    R1 =np.clip(R1,0,1).astype(np.float32)
    center_map = np.clip(1.0 - R1, 0.0, 1.0).astype(np.float32) ** CENTER_DETAIL_POWER

    # widok na bufor (tworzysz raz!)
    buf_view = np.frombuffer(rgb_buf, dtype=np.uint8).reshape(bg_h, bg_w, 3)

    running = True
    print("Simulating Hypnagogi")
    img_s = img_map
    img_idx=1
    while running:
        dt = clock.tick(FPS) / 1000.0
        t += dt
        frame += 1

        #img_s = video.read_map()  # shape (bg_h, bg_w), float32 0..1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        phase = (t * 0.10) % 3.0
        i0 = int(phase) % 3
        i1 = (i0 + 1) % 3
        f = phase - int(phase)
        f = f * f * (3 - 2 * f)  # smoothstep
        invf = 1.0 - f

        base0 = base_maps[i0]
        base1 = base_maps[i1]
        shim0 = shimmer_maps[i0]
        shim1 = shimmer_maps[i1]

        speed = 0.19      # jak szybko wchodzi (w jednostkach "promienia" na sekundę)
        sigma = 0.32      # grubość pierścienia (mniej = ostrzej)
        gamma = 0.04       # kontrast pierścienia

        # promień fali: 1 -> 0 -> 1 ...
        r0 =  - ((-t * speed) % 1.0)
        r1 = r0
        r2 = (r0 + 0.50) % 1.0
        r3 = (r0 + 13.0) % 1.0

        ring = (
            0.50 * np.exp(-2.0 * ((R + r1) / sigma) ** 2) +
            0.20 * np.exp(-3.0 * ((R - r2) / sigma) ** 2) +
            0.10 * np.exp(-5.0 * ((R - r3) / sigma) ** 2)
        ).astype(np.float32)

        ring = np.clip(ring, 0.0, 1.0) #** gamma

        #ring = np.exp(-0.5 * ((R - r0) / sigma) ** 2).astype(np.float32)  # 0..1
        #ring = ring ** gamma

        # blend map (wektorowo)
        n_base = invf * base_maps[i0] + f * base_maps[i1]
        n_shim = invf * shimmer_maps[i0] + f * shimmer_maps[i1]

        base_field = 0.55 + 0.45 * np.sin(n_base * 2.5)          # 0..1
        base_field = base_field.astype(np.float32)

        # 2) shimmer (czasowy połysk)
        shimmer_mask = -1.55 + 2.45 * np.sin(n_shim * 1.0 + t * np.sin(t*0.1))
        img_shimmer = (0.15 * img_s * np.sin(1.0 + 0.2* t * np.sin(t*0.5))).astype(np.float32)



        #shimmer_field = (shimmer_mask * img_shimmer).astype(np.float32)
        shimmer_field = (shimmer_mask).astype(np.float32)

        # 3) połącz: baza + połysk (połysk jako "dodatek", nie jako bramka)
        ii = PLASMA_INTENSITY * center_map * (0.20 + 0.80 * base_field) # baza zawsze >0
        ii *= ( 0.15+0.9 * shimmer_field)                               # shimmer moduluje, nie zabija
        ii += (1.1 * ring * n_base)

        ii = np.clip(ii, 0.0, 1)

        # 4) tint tylko do koloru (nie do jasności)
        tint = 0.35 * np.sin(t * 0.8 + n_base * n_shim* 3.0).astype(np.float32)

        b = (-10 + 250 * ii + 20 * tint).clip(0, 255).astype(np.uint8)
        g = (-10 + 190 * ii + 40 * tint).clip(0, 255).astype(np.uint8)
        r = (-10  + 35  * ii + 30 * tint).clip(0, 255).astype(np.uint8)

        buf_view[..., 0] = r
        buf_view[..., 1] = g
        buf_view[..., 2] = b

        surf1 = pygame.image.frombuffer(rgb_buf, (bg_w, bg_h), "RGB")
        surf1f = pygame.transform.smoothscale(surf1, (bg_w*2, bg_h*2))
        screen.blit(surf1f, (-bg_w*0.4, -bg_h*0.5))
        screen.blit(surf1, (0,0), special_flags=pygame.BLEND_MAX)
        #screen.blit(surf4, (0,0), special_flags=pygame.BLEND_MULT)

        fps = clock.get_fps()
        fps_text = font.render(f"{fps:5.1f} FPS", True, (40, 200, 255))
        screen.blit(fps_text, (10, 10))
        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
