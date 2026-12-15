"""Jenerasyon karşılaştırması: kayıtlı 2-8 arabayı hayalet modda aynı anda yarıştırır.

Hayalet mod: arabalar birbirine çarpmaz, sadece duvarlara çarpar.
Her araba kendi kaydındaki fizik ayarıyla (car_config) sürer.

Kullanım:
    python compare.py
"""
import csv
import os
import time

import neat
import pygame

import model_io
import plot
import ui
from car import Car, load_car_config
from train import FPS, load_neat_config, net_controls

PANEL_W = 300                      # sağdaki sıralama panelinin genişliği
MIN_CARS, MAX_CARS = 2, 8
PALETTE = [                        # 8 kolay ayırt edilen renk
    (230, 57, 70), (69, 123, 255), (46, 204, 113), (255, 196, 0),
    (186, 85, 211), (255, 127, 39), (0, 206, 209), (240, 240, 240),
]
IDLE_SECONDS = 3                   # bu kadar duran araba elenir
STUCK_SECONDS = 10                 # bu kadar yeni checkpoint geçemeyen araba elenir


# ---------------------------------------------------------------- seçim ekranı
def fmt_speed(v):
    return "?" if v is None else f"{v:g}"


def choose_models(screen, track, laps, min_n=MIN_CARS, max_n=MAX_CARS,
                  title="Karsilastirma: kayitlari sec", start_text="yarisi baslat", extra_info=""):
    """min_n..max_n kayıt seçtirir. Dönüş: (seçilen info listesi, tur) | 'menu' | 'quit'.
    Değerlendirme modu da aynı ekranı farklı başlık ve sınırlarla kullanır."""
    infos = [model_io.model_info(p) for p in model_io.list_model_paths()]
    infos = [i for i in infos if not i["error"]]
    selected = []                  # seçilme sırası = renk sırası
    cur, top, visible = 0, 0, 20
    clock = pygame.time.Clock()
    msg = ""
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_ESCAPE:
                return "menu"
            if not infos:
                continue
            if e.key == pygame.K_UP:
                cur = (cur - 1) % len(infos)
            elif e.key == pygame.K_DOWN:
                cur = (cur + 1) % len(infos)
            elif e.key == pygame.K_LEFT:
                laps = max(1, laps - 1)
            elif e.key == pygame.K_RIGHT:
                laps = min(10, laps + 1)
            elif e.key == pygame.K_SPACE:
                if cur in selected:
                    selected.remove(cur)
                elif len(selected) < max_n:
                    selected.append(cur)
                else:
                    msg = f"En fazla {max_n} kayit secilebilir."
            elif e.key == pygame.K_RETURN:
                if len(selected) >= min_n:
                    return [infos[i] for i in selected], laps
                msg = f"En az {min_n} kayit sec."
        top = min(max(top, cur - visible + 1), cur)

        screen.fill((18, 20, 24))
        ui.text(screen, title, (30, 20), 26, (255, 220, 0), True)
        cols = [(30, "Sec"), (80, "Dosya"), (300, "Jen"), (360, "Fitness"), (460, "Egitim"),
                (590, "Max hiz"), (680, "Pist"), (770, "Kisilik")]
        for x, h in cols:
            ui.text(screen, h, (x, 70), 14, (150, 150, 150), True)
        pygame.draw.line(screen, (70, 70, 70), (30, 92), (screen.get_width() - 30, 92))
        if not infos:
            ui.text(screen, "models/ klasorunde kayit yok. Once egitim yap.", (30, 110), 18)

        for row, i in enumerate(range(top, min(top + visible, len(infos)))):
            inf = infos[i]
            y = 102 + row * 30
            if i == cur:
                pygame.draw.rect(screen, (45, 50, 60), (24, y - 4, screen.get_width() - 48, 28))
            if i in selected:
                color = PALETTE[selected.index(i) % len(PALETTE)]
                pygame.draw.rect(screen, color, (34, y, 20, 20))
                ui.text(screen, str(selected.index(i) + 1), (44, y + 10), 13, (0, 0, 0), True, "center")
            else:
                pygame.draw.rect(screen, (120, 120, 120), (34, y, 20, 20), 1)
            fit = inf["fitness"]
            unknown = inf["max_speed"] is None
            vals = [inf["file"], inf["generation"], f"{fit:.1f}" if isinstance(fit, (int, float)) else "?",
                    inf["run"], fmt_speed(inf["max_speed"]), inf["track"], inf["name"]]
            for (x, _), v in zip(cols[1:], vals):
                c = (255, 255, 255) if i == cur else (190, 190, 190)
                if unknown and x in (460, 590):
                    c = (230, 140, 60)
                ui.text(screen, v, (x, y + 2), 15, c)

        # Alt bilgi ve uyarılar
        h = screen.get_height()
        speeds = {infos[i]["max_speed"] for i in selected}
        runs = {infos[i]["run"] for i in selected}
        warn = []
        if None in speeds:
            warn.append("Uyari: secilenlerden bazilari eski kayit; fizikleri bilinmiyor, simdiki car_config ile surulecek.")
        if len(speeds - {None}) > 1:
            warn.append("Uyari: secilenler farkli max hizlarla egitilmis: "
                        + ", ".join(fmt_speed(s) for s in sorted(speeds - {None})) + ". Her biri kendi fizigiyle surer.")
        if len(runs) > 1:
            warn.append("Bilgi: secilenler farkli egitimlerden: " + ", ".join(sorted(runs)))
        if any(infos[i]["track"] not in ("?", track.name) for i in selected):
            warn.append(f"Uyari: bazi kayitlar baska pistte egitilmis (simdiki pist: {track.name}).")
        for k, w in enumerate(warn):
            ui.text(screen, w, (30, h - 120 + k * 20), 14, (255, 170, 70))
        ui.text(screen, msg, (30, h - 58), 15, (255, 100, 100))
        ui.text(screen, f"Secili: {len(selected)}/{max_n}    Tur sayisi: {laps}  (Sol/Sag){extra_info}", (30, h - 36), 16,
                (255, 255, 255), True)
        ui.text(screen, f"Yukari/Asagi: gez | Bosluk: sec/birak | Enter: {start_text} | ESC: menu",
                (screen.get_width() - 30, h - 36), 14, (170, 170, 170), anchor="topright")
        pygame.display.flip()
        clock.tick(30)


# ---------------------------------------------------------------- yarış
class Racer:
    """Yarıştaki bir araba: ağ + araba + etiket + sonuç."""

    def __init__(self, track, info, color, label):
        self.info, self.color, self.label = info, color, label
        d = info["data"]
        cfg = d.get("car_config") or load_car_config()
        self.net = neat.nn.FeedForwardNetwork.create(d["genome"], load_neat_config(car_cfg=cfg))
        self.car = Car(track, sprite=None, color=color, config=cfg)
        self.status = "yarista"     # yarista / bitirdi / elendi / durduruldu
        self.finish_time = None

    def step(self, target_laps):
        c = self.car
        if self.status != "yarista":
            return
        c.update(*net_controls(self.net, c))
        if not c.alive:
            self.status = "elendi"                    # crash_reason = "duvar"
        elif c.laps >= target_laps:
            c.alive, c.finished, c.crash_reason = False, True, "bitirdi"
            self.status, self.finish_time = "bitirdi", c.frames / FPS
        elif c.idle_frames > IDLE_SECONDS * FPS:
            c.alive, c.crash_reason, self.status = False, "hareketsiz", "elendi"
        elif c.frames_since_cp > STUCK_SECONDS * FPS:
            c.alive, c.crash_reason, self.status = False, "zaman asimi", "elendi"

    def speed_text(self):
        """Sürüldüğü max hız; eski kayıtta fizik bilinmediği için '?' eklenir."""
        v = f"{self.car.p['max_speed']:g}"
        return v if self.info["max_speed"] is not None else v + " (?)"

    def progress(self):
        """Sıralama için ilerleme: geçilen checkpoint + sıradakine yakınlık."""
        c, t = self.car, self.car.track
        gap = t.cp_gap[(c.next_cp - 1) % len(t.checkpoints)]
        near = max(0.0, min(1.0, 1 - c.distance_to_next_cp() / gap))
        return c.cps_passed + near

    def sort_key(self):
        if self.status == "bitirdi":
            return (0, self.finish_time)
        return (1, -self.progress())

    def last_cp(self):
        c = self.car
        if c.cps_passed == 0:
            return "start"
        return str((c.next_cp - 1) % len(c.track.checkpoints))

    def result_text(self):
        if self.status == "bitirdi":
            return f"Bitirdi {self.finish_time:.2f} sn"
        if self.status == "elendi":
            return f"Elendi: CP {self.last_cp()} ({self.car.crash_reason})"
        if self.status == "durduruldu":
            return f"Durduruldu: CP {self.last_cp()}"
        return f"Yarista: CP {self.last_cp()}"


def make_labels(infos):
    """'G10' gibi etiketler; aynı jenerasyondan iki kayıt varsa harf eklenir."""
    base = [f"G{i['generation']}" if i.get("generation") is not None else i["file"][:6] for i in infos]
    out = []
    for k, b in enumerate(base):
        if base.count(b) > 1:
            out.append(b + "abcdefgh"[base[:k].count(b)])
        else:
            out.append(b)
    return out


def draw_label(screen, racer):
    c = racer.car
    sx, sy = c.track.to_screen(c.x, c.y)
    img = ui.font(12, True).render(racer.label, True, (0, 0, 0))
    r = img.get_rect(midbottom=(sx, sy - 12))
    bg = r.inflate(6, 2)
    col = racer.color if racer.status in ("yarista", "bitirdi") else (150, 150, 150)
    pygame.draw.rect(screen, col, bg, border_radius=3)
    screen.blit(img, r)


def draw_standings(screen, x0, racers, target_laps, elapsed, fast, paused):
    h = screen.get_height()
    pygame.draw.rect(screen, (18, 20, 24), (x0, 0, PANEL_W, h))
    ui.text(screen, "Canli siralama", (x0 + 16, 16), 20, (255, 220, 0), True)
    ui.text(screen, f"Sure: {elapsed:6.2f} sn   Hedef: {target_laps} tur", (x0 + 16, 46), 14, (200, 200, 200))
    order = sorted(racers, key=lambda r: r.sort_key())
    y = 80
    for rank, r in enumerate(order, 1):
        c = r.car
        pygame.draw.rect(screen, (34, 38, 46), (x0 + 10, y, PANEL_W - 20, 62), border_radius=6)
        pygame.draw.rect(screen, r.color, (x0 + 10, y, 6, 62), border_radius=3)
        ui.text(screen, f"{rank}.", (x0 + 24, y + 6), 18, (255, 255, 255), True)
        ui.text(screen, r.label, (x0 + 56, y + 6), 18, r.color, True)
        st = {"yarista": ((120, 220, 120), "yarista"), "bitirdi": ((255, 220, 0), "BITIRDI"),
              "elendi": ((230, 90, 90), "ELENDI"), "durduruldu": ((170, 170, 170), "durduruldu")}[r.status]
        ui.text(screen, st[1], (x0 + PANEL_W - 20, y + 9), 13, st[0], True, "topright")
        t = r.finish_time if r.finish_time is not None else c.frames / FPS
        ui.text(screen, f"CP {c.cps_passed:3d}   Tur {c.laps}/{target_laps}   {t:6.2f} sn",
                (x0 + 24, y + 34), 14, (210, 210, 210))
        y += 70
    tips = "Bosluk: duraklat | F: hizli | ESC: bitir"
    if paused:
        ui.text(screen, "DURAKLATILDI", (x0 + 16, h - 60), 16, (255, 170, 70), True)
    elif fast:
        ui.text(screen, "HIZLI (x4)", (x0 + 16, h - 60), 16, (255, 170, 70), True)
    ui.text(screen, tips, (x0 + 16, h - 30), 13, (150, 150, 150))


def race(screen, track, infos, target_laps):
    """Yarışı çalıştırır. Dönüş: (racers, toplam süre) | 'quit'."""
    labels = make_labels(infos)
    racers = [Racer(track, inf, PALETTE[k], labels[k]) for k, inf in enumerate(infos)]
    clock = pygame.time.Clock()
    frame, paused, fast, show_cps = 0, False, False, False
    tw = track.screen_size[0]
    while any(r.status == "yarista" for r in racers):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    for r in racers:
                        if r.status == "yarista":
                            r.status = "durduruldu"
                if e.key == pygame.K_SPACE:
                    paused = not paused
                if e.key == pygame.K_f:
                    fast = not fast
                if e.key == pygame.K_c:
                    show_cps = not show_cps
        if not paused:
            for _ in range(4 if fast else 1):
                for r in racers:
                    r.step(target_laps)
                frame += 1

        track.draw(screen, show_checkpoints=show_cps)
        # Önce elenenler (altta kalsın), sonra yarışanlar
        for r in sorted(racers, key=lambda r: r.status == "yarista"):
            r.car.draw(screen)
        for r in racers:
            draw_label(screen, r)
        draw_standings(screen, tw, racers, target_laps, frame / FPS, fast, paused)
        pygame.display.flip()
        clock.tick(FPS)
    return racers, frame / FPS


# ---------------------------------------------------------------- sonuçlar
def save_results(racers, target_laps, track):
    os.makedirs(plot.LOGS_DIR, exist_ok=True)
    path = os.path.join(plot.LOGS_DIR, f"compare_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    order = sorted(racers, key=lambda r: r.sort_key())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sira", "etiket", "dosya", "egitim", "run_id", "jenerasyon", "fitness", "max_hiz",
                    "fizik_kayitli", "pist", "hedef_tur", "durum", "bitirme_sn", "gecen_sure_sn", "gecilen_cp", "tur",
                    "son_cp", "sebep"])
        for rank, r in enumerate(order, 1):
            i, c = r.info, r.car
            w.writerow([rank, r.label, i["file"], i["run"], i["run_id"] or "", i["generation"],
                        f"{i['fitness']:.3f}" if isinstance(i["fitness"], (int, float)) else "",
                        c.p["max_speed"], "evet" if i["max_speed"] is not None else "hayir",
                        track.name, target_laps, r.status,
                        f"{r.finish_time:.3f}" if r.finish_time is not None else "",
                        f"{c.frames / FPS:.3f}", c.cps_passed, c.laps, r.last_cp(),
                        c.crash_reason or ""])
    return path


def show_results(screen, track, racers, csv_path):
    """Sonuç tablosu. Dönüş: 'again' (aynı arabalarla tekrar), 'select', 'quit'."""
    order = sorted(racers, key=lambda r: r.sort_key())
    clock = pygame.time.Clock()
    snapshot = screen.copy()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_r:
                    return "again"
                if e.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                    return "select"
        screen.blit(snapshot, (0, 0))
        W, H = screen.get_size()
        box = pygame.Rect(0, 0, 900, 120 + 40 * len(order))
        box.center = (W // 2, H // 2)
        s = pygame.Surface(box.size, pygame.SRCALPHA)
        s.fill((10, 12, 16, 235))
        screen.blit(s, box)
        pygame.draw.rect(screen, (255, 220, 0), box, 2, border_radius=6)
        ui.text(screen, "Sonuclar", (box.x + 24, box.y + 16), 24, (255, 220, 0), True)
        cols = [(24, "Sira"), (80, "Etiket"), (160, "Dosya"), (370, "Egitim"), (480, "Max hiz"), (570, "Sonuc")]
        for x, hdr in cols:
            ui.text(screen, hdr, (box.x + x, box.y + 56), 14, (150, 150, 150), True)
        for k, r in enumerate(order):
            y = box.y + 82 + k * 40
            i = r.info
            vals = [f"{k + 1}.", r.label, i["file"], i["run"], r.speed_text(), r.result_text()]
            for (x, _), v in zip(cols, vals):
                col = r.color if x == 80 else (230, 230, 230)
                ui.text(screen, v, (box.x + x, y), 16, col, x == 80)
        ui.text(screen, f"CSV: {os.path.relpath(csv_path, os.path.dirname(plot.LOGS_DIR))}",
                (box.x + 24, box.bottom - 30), 13, (170, 170, 170))
        ui.text(screen, "R: tekrar yaris | Enter/ESC: secime don", (box.right - 24, box.bottom - 30), 13,
                (170, 170, 170), anchor="topright")
        pygame.display.flip()
        clock.tick(30)


def run_compare(track, laps=None):
    """main.py menüsünden çağrılır. Dönüş: 'menu' veya 'quit'.
    laps verilmezse fitness_config.json'daki max_laps kullanılır (eğitimle aynı yarış)."""
    if laps is None:
        from train import load_fitness_config
        laps = int(load_fitness_config().get("max_laps", 1))
    screen = ui.open_window(track, f"Karsilastir - {track.name}", extra_width=PANEL_W)
    while True:
        chosen = choose_models(screen, track, laps)
        if chosen in ("menu", "quit"):
            ui.open_window(track, "CarRaceAI")       # menü normal boyuta dönsün
            return chosen
        infos, laps = chosen
        while True:
            result = race(screen, track, infos, laps)
            if result == "quit":
                return "quit"
            racers, total = result
            path = save_results(racers, laps, track)
            print(f"Karsilastirma sonucu kaydedildi: {path}")
            for k, r in enumerate(sorted(racers, key=lambda r: r.sort_key()), 1):
                print(f"  {k}. {r.label:<6} {r.info['file']:<22} {r.result_text()}")
            nxt = show_results(screen, track, racers, path)
            if nxt == "quit":
                return "quit"
            if nxt == "select":
                break


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="Kayitli arabalari karsilastir")
    ap.add_argument("--track", default="track1")
    ap.add_argument("--laps", type=int, default=None)
    a = ap.parse_args()
    pygame.init()
    run_compare(Track(a.track), a.laps)
    pygame.quit()
