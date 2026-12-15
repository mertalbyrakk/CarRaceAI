"""İzleme modu: models/ klasöründeki kayıtlı bir genomu yükleyip arabayı pistte sürdürür.

Kullanım:
    python replay.py                               # listeden seç
    python replay.py --model models/egitim6/best_validated.pkl
    python replay.py --track generated/g034        # başka pistte izle (listede T ile de seçilir)
"""
import json
import os

import neat
import pygame

import model_io
import nnviz
import ui
from car import ASSETS_DIR, Car, load_car_config
from train import FPS, load_fitness_config, load_neat_config, net_controls


# ---------------------------------------------------------------- pist seçimi
def all_track_names():
    """İzlenebilecek bütün pistler: elle çizilenler (track1, track2...), üretilenler, doğrulama pistleri."""
    from track import TRACKS_DIR, list_tracks
    names = list_tracks()
    for sub in ("generated", "validation"):
        folder = os.path.join(TRACKS_DIR, sub)
        if os.path.isdir(folder):
            names += sorted(f"{sub}/{d}" for d in os.listdir(folder)
                            if os.path.isfile(os.path.join(folder, d, "track.json")))
    return names


def track_label(name):
    from track import TRACKS_DIR
    try:
        with open(os.path.join(TRACKS_DIR, name, "track.json"), encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return name
    g = d.get("generated")
    kind = {"generated": "egitim havuzu", "validation": "dogrulama"}.get(name.split("/")[0], "elle cizilmis")
    if name == "track2":
        kind = "test"
    if g:
        return (f"{name:<16} {g.get('zorluk', '?'):<8} genislik {d.get('track_width', 0):>3.0f}  "
                f"uzunluk {g.get('length_px', 0) / 1000:.1f}k  [{kind}]")
    return f"{name:<16} {'':<8} genislik {d.get('track_width', 0):>3.0f}  [{kind}]"


_PREVIEW = {}


def track_preview(name, size):
    """Pistin arka plan görseli (önbellekli küçük resim)."""
    key = (name, size)
    if key not in _PREVIEW:
        from track import TRACKS_DIR, Track
        folder = os.path.join(TRACKS_DIR, name)
        try:
            with open(os.path.join(folder, "track.json"), encoding="utf-8") as fh:
                d = json.load(fh)
            path = os.path.join(folder, d.get("image", "track_bg.png"))
            if not os.path.isfile(path):
                path = Track._fallback_background(folder, d)
            _PREVIEW[key] = pygame.transform.smoothscale(pygame.image.load(path).convert(), (size, size))
        except (OSError, ValueError, pygame.error):
            _PREVIEW[key] = None
    return _PREVIEW[key]


def choose_track(screen, current):
    """Pist listesi (Yukarı/Aşağı, PgUp/PgDn, Enter: seç, ESC: vazgeç). Dönüş: pist adı veya None."""
    names = all_track_names()
    labels = [track_label(n) for n in names]
    sel = names.index(current) if current in names else 0
    top, visible = 0, 24
    clock = pygame.time.Clock()
    W, H = screen.get_size()
    psize = min(W - 640, H - 140)
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return None
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return None
                if e.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return names[sel]
                step = {pygame.K_UP: -1, pygame.K_DOWN: 1, pygame.K_PAGEUP: -10, pygame.K_PAGEDOWN: 10}.get(e.key)
                if step:
                    sel = max(0, min(len(names) - 1, sel + step))
                if e.key == pygame.K_HOME:
                    sel = 0
                if e.key == pygame.K_END:
                    sel = len(names) - 1
        top = min(max(top, sel - visible + 1), sel)
        screen.fill((18, 20, 24))
        ui.text(screen, "Izlenecek pisti sec", (30, 22), 26, (255, 220, 0), True)
        ui.text(screen, f"{len(names)} pist | Yukari/Asagi, PgUp/PgDn: gez | Enter: sec | ESC: vazgec",
                (30, 60), 13, (170, 170, 170))
        for row, i in enumerate(range(top, min(top + visible, len(names)))):
            col = (255, 255, 255) if i == sel else (150, 150, 150)
            if names[i] == current:
                col = (120, 220, 120) if i != sel else (180, 255, 180)
            ui.text(screen, ("> " if i == sel else "  ") + labels[i], (24, 92 + row * 31), 14, col, i == sel)
        prev = track_preview(names[sel], psize) if psize > 100 else None
        if prev:
            screen.blit(prev, (W - psize - 24, 92))
            ui.text(screen, names[sel], (W - psize - 24, 92 + psize + 8), 16, (255, 255, 255), True)
        pygame.display.flip()
        clock.tick(30)


# ---------------------------------------------------------------- model listesi
def list_models():
    return model_io.list_model_paths()


def describe(path):
    i = model_io.model_info(path)
    if i["error"]:
        return f"{i['file']}  (okunamadi: {i['error']})"
    fit = i["fitness"]
    fit_s = f"{fit:.1f}" if isinstance(fit, (int, float)) else "?"
    spd = "?" if i["max_speed"] is None else f"{i['max_speed']:g}"
    return (f"{i['file']:<22} jen {i['generation']!s:>4}  fitness {fit_s:>6}  "
            f"egitim {i['run']:<11}  max hiz {spd:>4}  pist {i['track']}")


def choose_model(screen, track):
    """Ok tuşlarıyla model seçtirir. Dönüş: dosya yolu, ('track', ad), 'menu' veya 'quit'."""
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
                if e.key == pygame.K_t:
                    name = choose_track(screen, track.name)
                    if name and name != track.name:
                        return ("track", name)
        top = min(max(top, sel - visible + 1), sel)

        screen.blit(track.background(), (0, 0))
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 190))
        screen.blit(shade, (0, 0))
        screen.blit(ui.font(28, True).render("Izlenecek modeli sec", True, (255, 220, 0)), (40, 22))
        ui.text(screen, f"Pist: {track.name}   (T: pist degistir)", (40, 58), 15, (120, 220, 120), True)
        if not models:
            screen.blit(ui.font(18).render("models/ klasorunde kayit yok. Once egitim yap.", True,
                                           (255, 255, 255)), (40, 90))
        for row, i in enumerate(range(top, min(top + visible, len(models)))):
            col = (255, 255, 255) if i == sel else (150, 150, 150)
            txt = ("> " if i == sel else "  ") + labels[i]
            screen.blit(ui.font(16, i == sel).render(txt, True, col), (40, 86 + row * 30))
        screen.blit(ui.font(14).render("Yukari/Asagi: sec | Enter: izle | T: pist sec | ESC: menu", True,
                                       (200, 200, 200)), (40, screen.get_height() - 30))
        pygame.display.flip()
        clock.tick(30)


# ---------------------------------------------------------------- izleme
TIMEOUT_SECONDS = 10      # bu kadar yeni checkpoint geçemezse "zaman aşımı"
DEATH_TEXT = {
    "duvar": "DUVARA CARPTI",
    "zaman asimi": f"ZAMAN ASIMI ({TIMEOUT_SECONDS} sn yeni checkpoint yok)",
    "hareketsiz": "HAREKETSIZ (3 sn durdu)",
    "ters yon": "TERS YONE GITTI",
}


def last_cp(car):
    return "start" if car.cps_passed == 0 else (car.next_cp - 1) % len(car.track.checkpoints)


def draw_death_banner(screen, track, car):
    """Pistin ortasında ölüm sebebini büyük yazar."""
    tw, th = track.screen_size
    box = pygame.Rect(0, 0, 620, 120)
    box.center = (tw // 2, th // 2)
    s = pygame.Surface(box.size, pygame.SRCALPHA)
    s.fill((15, 0, 0, 215))
    screen.blit(s, box)
    pygame.draw.rect(screen, (230, 70, 70), box, 3, border_radius=8)
    ui.text(screen, DEATH_TEXT.get(car.crash_reason, str(car.crash_reason).upper()),
            (box.centerx, box.y + 32), 26, (255, 90, 90), True, "center")
    ui.text(screen, f"{car.laps} tur tamamladi | son gecilen CP: {last_cp(car)} | {car.frames / FPS:.2f} sn",
            (box.centerx, box.y + 70), 16, (235, 235, 235), anchor="center")
    ui.text(screen, "R: yeniden baslat   ESC: liste", (box.centerx, box.y + 98), 13, (170, 170, 170),
            anchor="center")

def watch(screen, track, path):
    """Seçilen modeli sürdürür. Dönüş: 'back' (listeye), 'quit' veya ('track', ad) (T ile pist değişti)."""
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
    show_ahead = bool(car_cfg.get("on_gorus_px"))
    title = os.path.basename(path)

    # Sinir ağı paneli (N ile aç/kapa). Açıkken pencere sağa doğru genişler.
    panel = nnviz.NetPanel(data["genome"], neat_cfg, car.sensor_angles, meta=data)
    ray_cols = nnviz.sensor_colors(len(car.sensor_angles))
    show_net = True
    screen = ui.open_window(track, f"Izle - {title}", extra_width=nnviz.PANEL_W)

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
                if e.key == pygame.K_t:
                    name = choose_track(screen, track.name)
                    if name and name != track.name:
                        return ("track", name)
                if e.key == pygame.K_o:
                    show_ahead = not show_ahead
                if e.key == pygame.K_n:
                    show_net = not show_net
                    screen = ui.open_window(track, f"Izle - {title}",
                                            extra_width=nnviz.PANEL_W if show_net else 0)

        if car.alive and not paused:
            throttle, steer = net_controls(net, car)
            car.update(throttle, steer)
            if car.alive and car.idle_frames > 3 * FPS:           # durdu, gaz vermiyor
                car.alive, car.crash_reason = False, "hareketsiz"
            elif car.alive and car.frames_since_cp > TIMEOUT_SECONDS * FPS:  # dolanıp duruyor
                car.alive, car.crash_reason = False, "zaman asimi"
            if not car.alive:
                print(f"[Izle] {title}: {DEATH_TEXT.get(car.crash_reason, car.crash_reason)} | "
                      f"tur {car.laps}, son CP {last_cp(car)}, {car.frames / FPS:.2f} sn")

        track.draw(screen, show_checkpoints=show_cps, next_cp=car.next_cp)
        car.draw(screen, show_sensors=show_sensors, highlight=True,
                 ray_colors=ray_cols if show_net else None)
        if show_ahead:
            car.draw_lookahead(screen)
        if show_net:
            tw, th = track.screen_size
            panel.draw(screen, pygame.Rect(tw, 0, nnviz.PANEL_W, th), net.values)

        laps = [n / FPS for n in car.lap_frames]
        cur_lap = (car.frames - car._lap_start) / FPS
        lines = [
            f"Model: {title}   Pist: {track.name}",
            f"Kisilik: {data.get('name', '?')}   Jenerasyon: {data.get('generation', '?')}   "
            f"Fitness: {data.get('fitness', 0):.1f}",
            f"Hiz: {car.speed:5.2f} / {car.p['max_speed']}",
            f"Tur: {car.laps}  (sinirsiz; egitimde hedef {data.get('max_laps', '?')})   Bu tur: {cur_lap:5.2f} sn",
            "Turlar: " + (", ".join(f"{t:.2f}" for t in laps[-5:]) if laps else "-"),
            f"En hizli tur: {min(laps):.2f} sn" if laps else "En hizli tur: -",
            "DURAKLATILDI" if paused else "",
            "S: sensor | C: checkpoint | N: sinir agi | O: on gorus | T: pist | Bosluk: duraklat | R: bastan | ESC: liste",
        ]
        ui.draw_hud(screen, [s for s in lines if s])
        if not car.alive:
            draw_death_banner(screen, track, car)
        pygame.display.flip()
        clock.tick(FPS)


def run_replay(track, model_path=None):
    """main.py menüsünden çağrılır. Dönüş: 'menu' veya 'quit'."""
    from track import Track
    path = model_path
    while True:
        # Liste geniş pencerede açılır (eğitim ve max hız sütunları sığsın)
        screen = ui.open_window(track, f"Izle - {track.name}", extra_width=nnviz.PANEL_W)
        if path is None:
            path = choose_model(screen, track)
        if isinstance(path, tuple):               # listede T ile pist değişti
            track, path = Track(path[1]), None
            continue
        if path in ("menu", "quit"):
            return path
        result = watch(screen, track, path)
        if isinstance(result, tuple):             # izlerken T ile pist değişti: aynı modelle devam
            track = Track(result[1])
            continue
        if result == "quit":
            return "quit"
        if model_path:            # doğrudan bir model verildiyse ESC menüye döner
            return "menu"
        path = None


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="Kayitli modeli izle")
    ap.add_argument("--track", default="track1")
    ap.add_argument("--model", default=None, help="ornek: models/egitim6/best_validated.pkl")
    a = ap.parse_args()
    pygame.init()
    run_replay(Track(a.track), a.model)
    pygame.quit()
