"""Ekran yardımcıları: pencere açma, yazı ve bilgi paneli (HUD). Tüm modlar ortak kullanır."""
import pygame

_fonts = {}


def font(size=18, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont("consolas", size, bold=bold)
    return _fonts[key]


def open_window(track, title, extra_width=0):
    """Pist boyutunda pencere açar; extra_width > 0 ise sağda yan panel için yer bırakır."""
    pygame.display.set_caption(title)
    w, h = track.screen_size
    return pygame.display.set_mode((w + extra_width, h))


def text(surface, s, pos, size=14, color=(255, 255, 255), bold=False, anchor="topleft"):
    img = font(size, bold).render(str(s), True, color)
    rect = img.get_rect(**{anchor: pos})
    surface.blit(img, rect)
    return rect


BEST_COLOR = (255, 210, 0)    # en iyi fitness çizgisi (sarı)
AVG_COLOR = (0, 190, 255)     # ortalama fitness çizgisi (mavi)


def fitness_chart(history, size=(280, 150)):
    """history = [(jenerasyon, en_iyi, ortalama), ...] → küçük yarı saydam grafik yüzeyi."""
    w, h = size
    surf = pygame.Surface(size, pygame.SRCALPHA)
    surf.fill((0, 0, 0, 170))
    f = font(12)
    surf.blit(f.render("Fitness", True, (255, 255, 255)), (8, 4))
    pygame.draw.line(surf, BEST_COLOR, (w - 118, 11), (w - 104, 11), 2)
    surf.blit(f.render("en iyi", True, BEST_COLOR), (w - 100, 4))
    pygame.draw.line(surf, AVG_COLOR, (w - 56, 11), (w - 42, 11), 2)
    surf.blit(f.render("ort", True, AVG_COLOR), (w - 38, 4))

    # Çizim alanı
    left, top, right, bottom = 38, 22, w - 10, h - 18
    pygame.draw.rect(surf, (90, 90, 90), (left, top, right - left, bottom - top), 1)
    if not history:
        surf.blit(f.render("ilk jenerasyon bekleniyor...", True, (170, 170, 170)), (left + 8, top + 40))
        return surf

    gens = [g for g, _, _ in history]
    lo = min(0.0, min(min(b, a) for _, b, a in history))
    hi = max(b for _, b, _ in history)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    hi += (hi - lo) * 0.08          # üstte biraz boşluk kalsın
    g0, g1 = gens[0], max(gens[-1], gens[0] + 1)

    def pt(g, v):
        x = left + (g - g0) / (g1 - g0) * (right - left)
        y = bottom - (v - lo) / (hi - lo) * (bottom - top)
        return int(x), int(y)

    # Eksen etiketleri
    surf.blit(f.render(f"{hi:.0f}", True, (200, 200, 200)), (2, top - 2))
    surf.blit(f.render(f"{lo:.0f}", True, (200, 200, 200)), (2, bottom - 10))
    surf.blit(f.render(str(g0), True, (200, 200, 200)), (left, bottom + 3))
    last = f.render(str(gens[-1]), True, (200, 200, 200))
    surf.blit(last, (right - last.get_width(), bottom + 3))

    for idx, color in ((2, AVG_COLOR), (1, BEST_COLOR)):
        pts = [pt(r[0], r[idx]) for r in history]
        if len(pts) == 1:
            pygame.draw.circle(surf, color, pts[0], 3)
        else:
            pygame.draw.lines(surf, color, False, pts, 2)
    return surf


def draw_hud(screen, lines, pos=(10, 10)):
    """Sol üstte yarı saydam bir kutu içinde satır satır bilgi yazar."""
    f = font(16)
    w = max(f.size(s)[0] for s in lines) + 16
    h = len(lines) * 20 + 10
    box = pygame.Surface((w, h), pygame.SRCALPHA)
    box.fill((0, 0, 0, 160))
    screen.blit(box, pos)
    for i, s in enumerate(lines):
        screen.blit(f.render(s, True, (255, 255, 255)), (pos[0] + 8, pos[1] + 6 + i * 20))
