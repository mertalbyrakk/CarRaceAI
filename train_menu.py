"""Eğitim menüsü: "Yeni eğitim" (isim sorar) veya "Devam et" (kayıtlı eğitimlerden seçtirir)."""
import time

import pygame

import model_io
import ui
from train import load_fitness_config

MENU = ["Yeni egitim", "Devam et", "Geri"]


def _background(screen, track, alpha=190):
    screen.blit(track.background(), (0, 0))
    shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    shade.fill((0, 0, 0, alpha))
    screen.blit(shade, (0, 0))


def choose_action(screen, track):
    """Dönüş: 'new', 'resume', 'menu', 'quit'."""
    clock = pygame.time.Clock()
    sel = 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "menu"
                if e.key == pygame.K_UP:
                    sel = (sel - 1) % len(MENU)
                if e.key == pygame.K_DOWN:
                    sel = (sel + 1) % len(MENU)
                if e.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return ["new", "resume", "menu"][sel]
        _background(screen, track, 160)
        w, h = screen.get_size()
        ui.text(screen, "Egitim", (w // 2, h // 3), 40, (255, 220, 0), True, "center")
        for i, item in enumerate(MENU):
            col = (255, 255, 255) if i == sel else (140, 140, 140)
            ui.text(screen, ("> " if i == sel else "  ") + item, (w // 2, h // 2 + i * 50), 28, col,
                    i == sel, "center")
        pygame.display.flip()
        clock.tick(30)


def ask_name(screen, track, fitness_path=None):
    """Yeni eğitim için isim yazdırır. Dönüş: isim, 'back' veya 'quit'."""
    personality = load_fitness_config(fitness_path).get("name", "egitim")
    name = f"{personality}_{time.strftime('%m%d_%H%M')}"     # öneri; silip değiştirilebilir
    error = ""
    clock = pygame.time.Clock()
    pygame.key.start_text_input()
    try:
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return "quit"
                if e.type == pygame.TEXTINPUT:
                    name += e.text
                    error = ""
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_ESCAPE:
                        return "back"
                    if e.key == pygame.K_BACKSPACE:
                        name = name[:-1]
                        error = ""
                    if e.key == pygame.K_RETURN:
                        if not model_io.VALID_NAME.match(name):
                            error = "Sadece harf, rakam, _ ve - kullan (en fazla 40 karakter, Turkce harf yok)."
                        elif model_io.os.path.exists(model_io.training_dir(name)):
                            error = f"'{name}' zaten var. Baska bir isim sec ya da 'Devam et'i kullan."
                        else:
                            return name
            _background(screen, track)
            w, h = screen.get_size()
            ui.text(screen, "Yeni egitim: isim ver", (w // 2, h // 3), 30, (255, 220, 0), True, "center")
            ui.text(screen, f"Kisilik (fitness_config): {personality}", (w // 2, h // 3 + 40), 16,
                    (190, 190, 190), anchor="center")
            box = pygame.Rect(0, 0, 520, 50)
            box.center = (w // 2, h // 2)
            pygame.draw.rect(screen, (30, 32, 38), box, border_radius=6)
            pygame.draw.rect(screen, (255, 220, 0), box, 2, border_radius=6)
            cursor = "_" if (pygame.time.get_ticks() // 500) % 2 == 0 else " "
            ui.text(screen, name + cursor, (box.x + 14, box.centery), 24, (255, 255, 255), anchor="midleft")
            ui.text(screen, f"Kayitlar: models/{name or '...'}/   CSV: logs/{name or '...'}_stats.csv",
                    (w // 2, box.bottom + 24), 14, (170, 170, 170), anchor="center")
            ui.text(screen, error, (w // 2, box.bottom + 56), 15, (255, 110, 110), anchor="center")
            ui.text(screen, "Enter: basla | Backspace: sil | ESC: geri", (w // 2, h - 40), 14,
                    (150, 150, 150), anchor="center")
            pygame.display.flip()
            clock.tick(30)
    finally:
        pygame.key.stop_text_input()


def choose_training(screen, track):
    """Devam edilecek eğitimi seçtirir. Dönüş: eğitim adı, 'back' veya 'quit'."""
    runs = model_io.list_trainings()
    clock = pygame.time.Clock()
    sel, top, visible = 0, 0, 18
    msg = ""
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "back"
                if runs and e.key == pygame.K_UP:
                    sel = (sel - 1) % len(runs)
                if runs and e.key == pygame.K_DOWN:
                    sel = (sel + 1) % len(runs)
                if runs and e.key == pygame.K_RETURN:
                    if runs[sel]["checkpoint_gen"] is None:
                        msg = "Bu egitimde checkpoint yok (ilk jenerasyon bitmeden durdurulmus)."
                    else:
                        return runs[sel]["run"]
        top = min(max(top, sel - visible + 1), sel)

        _background(screen, track, 215)
        w, h = screen.get_size()
        ui.text(screen, "Devam edilecek egitimi sec", (30, 24), 26, (255, 220, 0), True)
        cols = [(30, "Egitim"), (280, "Kisilik"), (390, "Biten jen."), (510, "En iyi"),
                (600, "Max hiz"), (690, "Baslangic")]
        for x, hdr in cols:
            ui.text(screen, hdr, (x, 74), 14, (150, 150, 150), True)
        if not runs:
            ui.text(screen, "Henuz klasorlu bir egitim yok. Once 'Yeni egitim' baslat.", (30, 110), 18)
            ui.text(screen, "(models/ altindaki eski duz .pkl kayitlarinin checkpoint'i yok, devam edilemez.)",
                    (30, 140), 14, (170, 170, 170))
        for row, i in enumerate(range(top, min(top + visible, len(runs)))):
            r = runs[i]
            y = 104 + row * 32
            if i == sel:
                pygame.draw.rect(screen, (45, 50, 60), (24, y - 5, w - 48, 30))
            ok = r["checkpoint_gen"] is not None
            col = ((255, 255, 255) if i == sel else (200, 200, 200)) if ok else (120, 120, 120)
            best = r["best_fitness"]
            vals = [r["run"], r["personality"],
                    str(r["checkpoint_gen"]) if ok else "checkpoint yok",
                    f"{best:.1f}" if isinstance(best, (int, float)) else "-",
                    "?" if r["max_speed"] is None else f"{r['max_speed']:g}", r["created"][:16]]
            for (x, _), v in zip(cols, vals):
                ui.text(screen, v, (x, y), 15, col)
        ui.text(screen, msg, (30, h - 64), 15, (255, 110, 110))
        ui.text(screen, "Yukari/Asagi: sec | Enter: devam et | ESC: geri", (30, h - 36), 14, (150, 150, 150))
        pygame.display.flip()
        clock.tick(30)


def run_training_menu(track, fitness_path=None, generations=1000):
    """main.py'deki "Egitim" seçeneği. Dönüş: 'menu' veya 'quit'."""
    import train

    while True:
        screen = ui.open_window(track, "Egitim")
        action = choose_action(screen, track)
        if action in ("menu", "quit"):
            return action
        if action == "new":
            name = ask_name(screen, track, fitness_path)
            if name in ("back", "quit"):
                if name == "quit":
                    return "quit"
                continue
            return train.run_training(track, name, fitness_path, generations, resume=False)
        name = choose_training(screen, track)
        if name == "quit":
            return "quit"
        if name == "back":
            continue
        return train.run_training(track, name, None, generations, resume=True)
