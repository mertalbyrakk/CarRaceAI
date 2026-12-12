"""İzleme modu: models/ klasöründeki kayıtlı bir genomu yükleyip arabayı pistte sürdürür.

Kullanım:
    python replay.py                               # listeden seç
    python replay.py --model models/normal_best.pkl
"""
import glob
import os

import neat
import pygame

import model_io
import ui
from car import ASSETS_DIR, Car, load_car_config
from train import FPS, load_fitness_config, load_neat_config, net_controls


# ---------------------------------------------------------------- model listesi
def list_models():
    """models/*.pkl dosyaları: önce *_best, sonra jenerasyon sırasıyla."""
    paths = glob.glob(os.path.join(model_io.MODELS_DIR, "*.pkl"))
    return sorted(paths, key=lambda p: (not p.endswith("_best.pkl"), os.path.basename(p)))


def describe(path):
    try:
        d = model_io.load_genome(path)
    except Exception as e:  # bozuk / eski dosya
        return f"{os.path.basename(path)}  (okunamadi: {e.__class__.__name__})"
    fit = d.get("fitness")
    gen = d.get("generation", "?")
    fit_s = f"{fit:.1f}" if isinstance(fit, (int, float)) else "?"
    return f"{os.path.basename(path):<24} jen {gen!s:>4}   fitness {fit_s:>7}   pist {d.get('track', '?')}"


def choose_model(screen, track):
    """Ok tuşlarıyla model seçtirir. Dönüş: dosya yolu, 'menu' veya 'quit'."""
    models = list_models()
    labels = [describe(p) for p in models]
    clock = pygame.time.Clock()
    sel, top, visible = 0, 0, 22
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "menu"
                if models and e.key == pygame.K_UP:
                    sel = (sel - 1) % len(models)
                if models and e.key == pygame.K_DOWN:
                    sel = (sel + 1) % len(models)
                if models and e.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return models[sel]
        top = min(max(top, sel - visible + 1), sel)

        screen.blit(track.background(), (0, 0))
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 190))
        screen.blit(shade, (0, 0))
        screen.blit(ui.font(28, True).render("Izlenecek modeli sec", True, (255, 220, 0)), (40, 30))
        if not models:
            screen.blit(ui.font(18).render("models/ klasorunde kayit yok. Once egitim yap.", True,
                                           (255, 255, 255)), (40, 90))
        for row, i in enumerate(range(top, min(top + visible, len(models)))):
            col = (255, 255, 255) if i == sel else (150, 150, 150)
            txt = ("> " if i == sel else "  ") + labels[i]
            screen.blit(ui.font(16, i == sel).render(txt, True, col), (40, 80 + row * 30))
        screen.blit(ui.font(14).render("Yukari/Asagi: sec | Enter: izle | ESC: menu", True,
                                       (200, 200, 200)), (40, screen.get_height() - 30))
        pygame.display.flip()
        clock.tick(30)


# ---------------------------------------------------------------- izleme
def watch(screen, track, path):
    """Seçilen modeli sürdürür. Dönüş: 'back' (listeye), 'quit'."""
    data = model_io.load_genome(path)
    car_cfg = data.get("car_config") or load_car_config()   # eğitildiği fizik
    neat_cfg = load_neat_config(car_cfg=car_cfg)
    net = neat.nn.FeedForwardNetwork.create(data["genome"], neat_cfg)

    sprite_name = data.get("car_sprite") or load_fitness_config().get("car_sprite")
    sprite = os.path.join(ASSETS_DIR, sprite_name) if sprite_name else None
    if sprite and not os.path.isfile(sprite):
        sprite = None

    car = Car(track, sprite=sprite, config=car_cfg)
    clock = pygame.time.Clock()
    show_sensors, show_cps, paused = True, False, False
    title = os.path.basename(path)

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "back"
                if e.key == pygame.K_s:
                    show_sensors = not show_sensors
                if e.key == pygame.K_c:
                    show_cps = not show_cps
                if e.key == pygame.K_r:
                    car.reset()
                if e.key == pygame.K_SPACE:
                    paused = not paused

        if car.alive and not paused:
            throttle, steer = net_controls(net, car)
            car.update(throttle, steer)
            if car.alive and car.idle_frames > 3 * FPS:           # durdu, gaz vermiyor
                car.alive, car.crash_reason = False, "hareketsiz"
            elif car.alive and car.frames_since_cp > 10 * FPS:    # dolanıp duruyor
                car.alive, car.crash_reason = False, "takildi"

        track.draw(screen, show_checkpoints=show_cps, next_cp=car.next_cp)
        car.draw(screen, show_sensors=show_sensors, highlight=True)

        laps = [n / FPS for n in car.lap_frames]
        cur_lap = (car.frames - car._lap_start) / FPS
        lines = [
            f"Model: {title}",
            f"Kisilik: {data.get('name', '?')}   Jenerasyon: {data.get('generation', '?')}   "
            f"Fitness: {data.get('fitness', 0):.1f}",
            f"Hiz: {car.speed:5.2f} / {car.p['max_speed']}",
            f"Tur: {car.laps}   Bu tur: {cur_lap:5.2f} sn",
            "Turlar: " + (", ".join(f"{t:.2f}" for t in laps[-5:]) if laps else "-"),
            f"En hizli tur: {min(laps):.2f} sn" if laps else "En hizli tur: -",
            "DURAKLATILDI" if paused else "",
            "S: sensor | C: checkpoint | Bosluk: duraklat | R: bastan | ESC: liste",
        ]
        if not car.alive:
            lines.insert(0, f"*** Araba durdu ({car.crash_reason}). R ile yeniden baslat ***")
        ui.draw_hud(screen, [s for s in lines if s])
        pygame.display.flip()
        clock.tick(FPS)


def run_replay(track, model_path=None):
    """main.py menüsünden çağrılır. Dönüş: 'menu' veya 'quit'."""
    screen = ui.open_window(track, f"Izle - {track.name}")
    while True:
        path = model_path or choose_model(screen, track)
        if path in ("menu", "quit"):
            return path
        result = watch(screen, track, path)
        if result == "quit":
            return "quit"
        if model_path:            # doğrudan bir model verildiyse ESC menüye döner
            return "menu"


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="Kayitli modeli izle")
    ap.add_argument("--track", default="track1")
    ap.add_argument("--model", default=None, help="ornek: models/normal_best.pkl")
    a = ap.parse_args()
    pygame.init()
    run_replay(Track(a.track), a.model)
    pygame.quit()
