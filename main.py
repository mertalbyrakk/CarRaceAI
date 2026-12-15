"""Giriş noktası. Menü: Klavyeyle Sür / Eğitim / İzle.

Kullanım:
    python main.py                      # menü
    python main.py --track track1       # farklı pist
    python main.py --mode drive         # menüyü atla, doğrudan klavye modu
    python main.py --mode train                          # menü: Yeni egitim / Devam et
    python main.py --mode train --name dipgaz1 --fitness dipgaz.json
    python main.py --mode train --resume dipgaz1
    python main.py --mode watch --model models/egitim6/best_validated.pkl
    python main.py --mode compare
"""
import argparse
import sys

import pygame

import ui
from car import Car, available_sprites
from track import Track, list_tracks

FPS = 60


# ---------------------------------------------------------------- klavye modu
def run_keyboard(track):
    """Ok tuşlarıyla sür. Fiziği ve sensörleri test etmek için."""
    screen = ui.open_window(track, f"Klavyeyle Sür - {track.name}")
    clock = pygame.time.Clock()
    sprites = available_sprites()
    car = Car(track, sprite=sprites[0] if sprites else None, allow_reverse=True)
    show_sensors, show_cps = True, False
    best_lap_frames, lap_start = None, 0

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return "menu"
                if e.key == pygame.K_s:
                    show_sensors = not show_sensors
                if e.key == pygame.K_c:
                    show_cps = not show_cps
                if e.key == pygame.K_r:
                    car.reset()
                    lap_start = 0

        keys = pygame.key.get_pressed()
        throttle = (1 if keys[pygame.K_UP] else 0) - (1 if keys[pygame.K_DOWN] else 0)
        steer = (1 if keys[pygame.K_RIGHT] else 0) - (1 if keys[pygame.K_LEFT] else 0)

        laps_before = car.laps
        car.update(throttle, steer)
        if car.laps > laps_before:
            lap_time = car.frames - lap_start
            lap_start = car.frames
            best_lap_frames = lap_time if best_lap_frames is None else min(best_lap_frames, lap_time)

        track.draw(screen, show_checkpoints=show_cps, next_cp=car.next_cp)
        car.draw(screen, show_sensors=show_sensors)
        lines = [
            f"Hiz: {car.speed:5.2f} / {car.p['max_speed']}",
            f"Siradaki CP: {car.next_cp}   Gecilen: {car.cps_passed}   Tur: {car.laps}",
            f"En iyi tur: {best_lap_frames / FPS:.2f} sn" if best_lap_frames else "En iyi tur: -",
            "Sensorler: " + " ".join(f"{int(d):3d}" for d in car.sensors),
            "Oklar: sur | S: sensor | C: checkpoint | R: sifirla | ESC: menu",
        ]
        if not car.alive:
            lines.insert(0, "*** DUVARA CARPTIN! R ile yeniden basla ***")
        ui.draw_hud(screen, lines)
        pygame.display.flip()
        clock.tick(FPS)


# ---------------------------------------------------------------- menü
MENU_ITEMS = ["Klavyeyle Sur", "Egitim", "Izle", "Karsilastir", "Degerlendir", "Cikis"]


def run_menu(track):
    screen = ui.open_window(track, "CarRaceAI")
    clock = pygame.time.Clock()
    sel = 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_UP:
                    sel = (sel - 1) % len(MENU_ITEMS)
                elif e.key == pygame.K_DOWN:
                    sel = (sel + 1) % len(MENU_ITEMS)
                elif e.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return ["drive", "train", "watch", "compare", "evaluate", "quit"][sel]
                elif e.key == pygame.K_ESCAPE:
                    return "quit"

        screen.blit(track.background(), (0, 0))
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 150))
        screen.blit(shade, (0, 0))
        w, h = screen.get_size()
        title = ui.font(44, True).render("CarRaceAI", True, (255, 220, 0))
        screen.blit(title, title.get_rect(center=(w // 2, h // 3)))
        sub = ui.font(16).render(f"Pist: {track.name}", True, (200, 200, 200))
        screen.blit(sub, sub.get_rect(center=(w // 2, h // 3 + 40)))
        for i, item in enumerate(MENU_ITEMS):
            col = (255, 255, 255) if i == sel else (140, 140, 140)
            txt = ui.font(28, i == sel).render(("> " if i == sel else "  ") + item, True, col)
            screen.blit(txt, txt.get_rect(center=(w // 2, h // 2 + i * 50)))
        pygame.display.flip()
        clock.tick(30)


def show_message(track, msg):
    screen = ui.open_window(track, "CarRaceAI")
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                return "menu"
        screen.fill((20, 20, 20))
        t = ui.font(22).render(msg, True, (255, 255, 255))
        screen.blit(t, t.get_rect(center=(screen.get_width() // 2, screen.get_height() // 2)))
        pygame.display.flip()
        clock.tick(30)


def main():
    ap = argparse.ArgumentParser(description="CarRaceAI")
    ap.add_argument("--track", default="track1", help=f"pist adi ({', '.join(list_tracks())})")
    ap.add_argument("--mode", choices=["menu", "drive", "train", "watch", "compare", "evaluate"], default="menu")
    ap.add_argument("--fitness", default=None, help="fitness ayar dosyasi (varsayilan fitness_config.json)")
    ap.add_argument("--generations", type=int, default=1000, help="egitimde en fazla jenerasyon")
    ap.add_argument("--model", default=None, help="izleme modunda dogrudan acilacak model (.pkl)")
    ap.add_argument("--name", default=None, help="egitim: bu isimle yeni egitim baslat (menuyu atlar)")
    ap.add_argument("--resume", default=None, help="egitim: bu isimdeki egitime devam et (menuyu atlar)")
    ap.add_argument("--like", default=None, help="yeni egitim: fizik/fitness ayarlarini bu egitimden kopyala")
    ap.add_argument("--degisiklik", default=None,
                    help="--like ile: kopyalanan ayarlarda sadece bu JSON dosyasindaki alanlari degistir")
    ap.add_argument("--fast", action="store_true", help="egitim hizli modda (cizimsiz) baslasin")
    args = ap.parse_args()

    pygame.init()
    track = Track(args.track)
    action = args.mode
    while action != "quit":
        if action == "menu":
            action = run_menu(track)
        elif action == "drive":
            action = run_keyboard(track)
        elif action == "train":
            import train
            import train_menu
            if args.name or args.resume:      # komut satırından doğrudan
                action = train.run_training(track, args.resume or args.name, args.fitness,
                                            args.generations, resume=bool(args.resume),
                                            like=args.like, fast=args.fast, changes=args.degisiklik)
                args.name = args.resume = None
            else:
                action = train_menu.run_training_menu(track, args.fitness, args.generations)
        elif action == "watch":
            import replay
            action = replay.run_replay(track, args.model)
            args.model = None          # menüden tekrar girilirse liste açılsın
        elif action == "compare":
            import compare
            action = compare.run_compare(track)
        elif action == "evaluate":
            import evaluate
            action = evaluate.run_evaluate(track)
        else:
            action = "menu"
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
