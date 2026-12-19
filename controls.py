"""Live controls for the two combined renderers."""
import json
from pathlib import Path

import pygame

SETTINGS = Path(__file__).with_name("hypnagogi-settings.json")
# key, label, minimum, maximum, default
SLIDERS = (
    ("mist", "Intensywność", 0, 3, 1),
    ("edge", "Ostrość krawędzi", 0.3, 3, 1),
    ("drift", "Prędkość", 0, 3, 1),
    ("scale", "Rozmiar chmur", 0.5, 2, 1),
    ("light", "Intensywność", 0, 2, 1),
    ("neural_edge", "Ostrość krawędzi", 0.5, 3, 1),
    ("turbulence", "Turbulencja", 0, 2.5, 1),
    ("speed", "Prędkość", 0.1, 2, 1),
    ("reach", "Zasięg przepływu", 0.25, 2, 1),
    ("loss", "Tłumienie", 0.75, 1.5, 1),
    ("trace", "Czas poświaty", 0.25, 4, 1),
    ("trigger", "Siła pobudzenia", 0.2, 2, 1),
    ("flow", "Prędkość wspomnień", 0, 2, 1),
)
DEFAULTS = {key: default for key, _, _, _, default in SLIDERS}


def load_settings(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not DEFAULTS.keys() & data.keys():
        raise ValueError("Invalid settings")
    result = DEFAULTS.copy()
    for key, _, low, high, default in SLIDERS:
        value = data.get(key, default)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(key)
        result[key] = value
    return result


class Controls:
    def __init__(self, ctx, size, path=SETTINGS):
        self.path = path
        self.visible = False
        self.drag = None
        self.dirty = True
        self.values = DEFAULTS.copy()
        self.status = "Ustawienia domyślne"
        if path.exists():
            self.load()
        height = 218 + 51 * len(SLIDERS)
        self.surface = pygame.Surface((384, height), pygame.SRCALPHA)
        factor = min(1.25, (size[1]-96)/height, (size[0]-32)/384)
        self.rect = pygame.Rect(16, 0, round(384*factor), round(height*factor))
        self.rect.centery = size[1]//2
        self.texture = ctx.texture(self.surface.get_size(), 4)
        self.texture.repeat_x = self.texture.repeat_y = False
        self.font = pygame.font.SysFont("arial", 17)
        self.bold = pygame.font.SysFont("arial", 17, bold=True)
        self.title = pygame.font.SysFont("arial", 23, bold=True)
        self.tracks = [pygame.Rect(24, 114 + i*51 + (37 if i >= 4 else 0), 336, 22)
                       for i in range(len(SLIDERS))]
        self.buttons = [(pygame.Rect(20+i*117, height-87, 110, 39), label, action)
                        for i, (label, action) in enumerate((
                            ("Zapisz", self.save), ("Wczytaj", self.load), ("Domyślne", self.reset)))]

    def save(self):
        tmp = self.path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(self.values, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            self.status = "Zapisano ustawienia"
        except OSError:
            self.status = "Błąd zapisu ustawień"
        self.dirty = True

    def load(self):
        try:
            self.values = load_settings(self.path)
            self.status = "Wczytano ostatni zapis"
        except FileNotFoundError:
            self.status = "Brak zapisu"
        except (ValueError, OSError):
            self.status = "Nie można wczytać pliku"
        self.dirty = True

    def reset(self):
        self.values = DEFAULTS.copy()
        self.status = "Domyślne · kliknij Zapisz, aby zachować"
        self.dirty = True

    def handle(self, event):
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.visible = not self.visible
            self.drag = None
            return True
        if not self.visible:
            return False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.visible = False
            self.drag = None
            return True
        if event.type in (pygame.MOUSEBUTTONUP, pygame.WINDOWFOCUSLOST):
            self.drag = None
        if event.type not in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
            return False
        x = (event.pos[0]-self.rect.left)*384/self.rect.width
        y = (event.pos[1]-self.rect.top)*self.surface.get_height()/self.rect.height
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, _, action in self.buttons:
                if rect.collidepoint(x, y):
                    action()
                    return True
            self.drag = next((i for i, track in enumerate(self.tracks)
                              if track.inflate(16, 6).collidepoint(x, y)), None)
        if self.drag is not None:
            track = self.tracks[self.drag]
            key, _, low, high, _ = SLIDERS[self.drag]
            f = min(1, max(0, (x-track.left)/track.width))
            self.values[key] = round(low + (high-low)*f, 2)
            self.status = "Zmiany niezapisane"
            self.dirty = True
        return True

    def draw(self):
        self.texture.use(7)
        if not self.visible or not self.dirty:
            return
        s = self.surface
        accent = (80, 219, 243)
        text = (220, 237, 247)
        muted = (149, 179, 199)
        s.fill((0, 0, 0, 0))
        pygame.draw.rect(s, (7, 18, 30, 246), s.get_rect(), border_radius=18)
        pygame.draw.rect(s, (38, 68, 87), s.get_rect(), 1, border_radius=18)
        s.blit(self.title.render("Parametry", True, text), (22, 16))
        s.blit(self.font.render("Enter   Zamknij", True, muted), (244, 21))
        for y, heading in [(57, "PLAZMA"), (298, "NEURAL")]:
            s.blit(self.bold.render(heading, True, accent), (22, y))
            pygame.draw.line(s, (39, 67, 83), (108, y+10), (360, y+10))
        for track, (key, label, low, high, default) in zip(self.tracks, SLIDERS):
            value = self.values[key]
            s.blit(self.font.render(label, True, text), (22, track.y-22))
            number = self.bold.render(f"{value:.2f}×", True, accent)
            s.blit(number, (362-number.get_width(), track.y-22))
            x = track.x + round(track.width*(value-low)/(high-low))
            y = track.centery
            pygame.draw.line(s, (46, 71, 91), (track.x,y), (track.right,y), 4)
            pygame.draw.line(s, accent, (track.x,y), (x,y), 4)
            tick = track.x + round(track.width*(default-low)/(high-low))
            pygame.draw.line(s, muted, (tick,y-4), (tick,y+4))
            pygame.draw.circle(s, text, (x,y), 7)
        for rect, label, _ in self.buttons:
            primary = label == "Zapisz"
            pygame.draw.rect(s, accent if primary else (28, 52, 70), rect, border_radius=9)
            button = self.bold.render(label, True, (5, 25, 38) if primary else text)
            s.blit(button, button.get_rect(center=rect.center))
        s.blit(self.font.render(self.status, True, muted), (22, s.get_height()-36))
        self.texture.write(pygame.image.tobytes(s, "RGBA"))
        self.dirty = False
