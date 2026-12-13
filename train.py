"""NEAT eğitimi.

Akış (her jenerasyon):
  1. NEAT 40 genom (sinir ağı tarifi) üretir.
  2. Her genomdan bir ağ kurulur, her ağa bir araba verilir; 40 araba aynı anda sürer.
  3. Her karede ağ, arabanın sensörlerini okuyup gaz ve direksiyon kararı verir.
  4. Araba duvara çarpınca, zaman aşımına uğrayınca veya yarışı bitirince durur.
  5. Herkes durunca fitness (puan) hesaplanır. NEAT iyileri seçip çaprazlar,
     mutasyona uğratır ve yeni jenerasyonu üretir.

Fitness ağırlıkları fitness_config.json'dan okunur; kodu değiştirmeden
farklı "kişilikte" arabalar eğitebilirsin.
"""
import csv
import json
import os
import time

import neat
import pygame

import model_io
import plot
import ui
from car import ASSETS_DIR, Car, load_car_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NEAT_CONFIG = os.path.join(BASE_DIR, "config-neat.txt")
DEFAULT_FITNESS_CONFIG = os.path.join(BASE_DIR, "fitness_config.json")
FPS = 60


class StopTraining(Exception):
    """ESC'ye basılınca eğitimi temiz şekilde durdurmak için."""


# ---------------------------------------------------------------- ayarlar
def load_fitness_config(path=None):
    with open(path or DEFAULT_FITNESS_CONFIG, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def load_neat_config(path=None, car_cfg=None):
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                      neat.DefaultSpeciesSet, neat.DefaultStagnation,
                      path or DEFAULT_NEAT_CONFIG)
    car_cfg = car_cfg or load_car_config()
    expected = len(car_cfg["sensor_angles_deg"]) + 1
    if cfg.genome_config.num_inputs != expected:
        raise ValueError(f"config-neat.txt'de num_inputs = {cfg.genome_config.num_inputs}, "
                         f"ama car_config.json'daki sensor sayisi + hiz = {expected}. Ikisini esitle.")
    return cfg


def sprite_path(fit_cfg):
    name = fit_cfg.get("car_sprite")
    if name:
        p = os.path.join(ASSETS_DIR, name)
        if os.path.isfile(p):
            return p
    return None


# ---------------------------------------------------------------- yapay zeka
def net_controls(net, car):
    """Ağı arabanın girdileriyle çalıştırır → (gaz, direksiyon), ikisi de -1..1."""
    throttle, steer = net.activate(car.get_inputs())
    return throttle, steer


def fitness_breakdown(car, f):
    """Fitness'ı parçalarına ayırır. Dönüş: {parça adı: puan}. Toplamı = fitness."""
    track = car.track
    n = len(track.checkpoints)
    prev = (car.next_cp - 1) % n
    # Yaklaşma: önceki checkpoint'ten sıradakine olan yolun ne kadarı katedildi (0..1)
    approach = 1.0 - car.distance_to_next_cp() / track.cp_gap[prev]
    approach = max(0.0, min(1.0, approach))
    speed_norm = max(0.0, car.avg_speed() / car.p["max_speed"])

    parts = {
        "checkpoint": f["checkpoint_weight"] * car.cps_passed,
        "yaklasma": f["approach_weight"] * approach,
        "tur": f["lap_weight"] * car.laps,
        "hiz": f["speed_weight"] * speed_norm * car.cps_passed,
        "sure": 0.0,
        "carpma": 0.0,
    }
    # Bitirme süresi bonusu: arabanın KENDİ bitirme süresinden hesaplanır.
    # Tek sınır alttan 0: max_seconds'tan yavaş bitiren eksi puan almaz. Üst sınır yok.
    if car.finished:
        finish_seconds = car.frames / FPS
        parts["sure"] = f.get("finish_time_weight", 0.0) * max(0.0, f["max_seconds"] - finish_seconds)
    if car.crash_reason == "duvar":
        parts["carpma"] = -f["crash_penalty"]
    return parts


def compute_fitness(car, f):
    """fitness = checkpoint + yaklaşma + tur bonusu + hız bonusu + bitirme süresi bonusu
    (- çarpma cezası)."""
    return sum(fitness_breakdown(car, f).values())


def breakdown_summary(car, f):
    """En iyi arabanın fitness dökümünü tek satırda, formülleriyle birlikte yazar."""
    p = fitness_breakdown(car, f)
    s = (f"Fitness dokumu: checkpoint {p['checkpoint']:.1f} ({car.cps_passed}x{f['checkpoint_weight']:g})"
         f" + tur {p['tur']:.1f} ({car.laps}x{f['lap_weight']:g})"
         f" + yaklasma {p['yaklasma']:.1f} + hiz {p['hiz']:.1f}")
    if car.finished:
        t = car.frames / FPS
        s += (f" + sure {p['sure']:.1f} ({f.get('finish_time_weight', 0):g}x"
              f"({f['max_seconds']:g}-{t:.2f}))")
    else:
        s += " + sure 0 (bitirmedi)"
    if p["carpma"]:
        s += f" {p['carpma']:.1f} carpma"
    return s + f" = {sum(p.values()):.1f}"


def lap_summary(car):
    """En iyi arabanın tur sürelerini okunur bir satıra çevirir."""
    if not car.lap_frames:
        return f"En iyi araba: tur tamamlayamadi ({car.cps_passed} checkpoint, {car.crash_reason})"
    laps = [n / FPS for n in car.lap_frames]
    text = "En iyi araba turlari: " + ", ".join(f"{t:.2f}" for t in laps) + " sn"
    text += f"  | en hizli tur: {min(laps):.2f} sn"
    if car.finished:
        text += f"  | toplam (bitirme): {car.frames / FPS:.2f} sn"
    return text


def robustness_kwargs(f):
    """fitness_config'teki sağlamlık ayarlarını Car parametrelerine çevirir (kapalıysa sıfır)."""
    jitter = (0.0, 0.0)
    if f.get("start_jitter_enabled", False):
        jitter = (float(f.get("start_jitter_px", 0)), float(f.get("start_jitter_deg", 0)))
    noise = float(f.get("sensor_noise", 0.0)) if f.get("sensor_noise_enabled", False) else 0.0
    return {"start_jitter": jitter, "sensor_noise": noise}


def step_car(car, net, f):
    """Bir arabayı bir kare ilerletir ve eleme kurallarını uygular."""
    if not car.alive:
        return
    throttle, steer = net_controls(net, car)
    car.update(throttle, steer)
    if not car.alive:
        return
    if car.laps >= f["max_laps"]:
        car.alive, car.finished, car.crash_reason = False, True, "bitirdi"
    elif car.idle_frames > f.get("idle_seconds", 1.5) * FPS:
        car.alive, car.crash_reason = False, "hareketsiz"
    elif car.frames_since_cp > f["timeout_seconds"] * FPS:
        car.alive, car.crash_reason = False, "zaman asimi"


# ---------------------------------------------------------------- eğitim
class Trainer:
    def __init__(self, track, fitness_path=None, neat_path=None, headless=False, save_models=True):
        self.track = track
        self.fit = load_fitness_config(fitness_path)
        self.car_cfg = load_car_config()
        self.neat_config = load_neat_config(neat_path, self.car_cfg)
        self.sprite = sprite_path(self.fit)
        self.headless = headless          # True: hiç pencere yok (test için)
        self.screen = None if headless else ui.open_window(track, f"Egitim - {self.fit['name']}")
        self.clock = pygame.time.Clock()
        self.show_sensors = False
        self.show_cps = False
        self.show_chart = True
        self.fast = headless
        self.quit_requested = False
        self.save_models = save_models    # False: models/ klasörüne hiçbir şey yazma (test için)
        self.generation = 1               # 1'den başlar (kayıt takvimi de buna göre)
        self.run_id = time.strftime("%Y%m%d-%H%M%S")   # bu eğitimin kimliği (kayıtlara yazılır)
        self.best_ever = None
        self.best_lap = None              # tüm eğitimdeki en hızlı tur (sn)
        self.history = []                 # [(jenerasyon, en iyi, ortalama)]
        self.chart_surface = None         # köşedeki canlı grafik (jenerasyon bitince yenilenir)

    # --- klavye ---
    def handle_events(self):
        if self.headless:
            return
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.quit_requested = True
                raise StopTraining
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    raise StopTraining
                if e.key == pygame.K_s:
                    self.show_sensors = not self.show_sensors
                if e.key == pygame.K_c:
                    self.show_cps = not self.show_cps
                if e.key == pygame.K_f:
                    self.fast = not self.fast
                if e.key == pygame.K_g:
                    self.show_chart = not self.show_chart

    # --- NEAT'in her jenerasyonda çağırdığı fonksiyon ---
    def eval_genomes(self, genomes, config):
        f = self.fit
        cars, nets = [], []
        for _, genome in genomes:
            genome.fitness = 0.0
            nets.append(neat.nn.FeedForwardNetwork.create(genome, config))
            cars.append(Car(self.track, sprite=self.sprite, config=self.car_cfg, **robustness_kwargs(f)))

        max_frames = int(f["max_seconds"] * FPS)
        frame = 0
        last_draw = 0.0
        while frame < max_frames and any(c.alive for c in cars):
            self.handle_events()
            for car, net in zip(cars, nets):
                step_car(car, net, f)
            frame += 1

            if not self.headless:
                now = time.perf_counter()
                if not self.fast:
                    self.draw(cars, frame)
                    self.clock.tick(FPS)
                elif now - last_draw > 0.25:       # hızlı modda saniyede ~4 kez çiz
                    self.draw(cars, frame)
                    last_draw = now

        scores = []
        for (_, genome), car in zip(genomes, cars):
            genome.fitness = compute_fitness(car, f)
            scores.append(genome.fitness)

        best, avg = max(scores), sum(scores) / len(scores)
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        best_genome, best_car = genomes[best_i][1], cars[best_i]
        self.history.append((self.generation, best, avg))
        self.chart_surface = None                    # grafik yeniden çizilsin
        finished = sum(c.finished for c in cars)
        print(f"[Jenerasyon {self.generation}] en iyi: {best:.1f}  ortalama: {avg:.1f}  "
              f"bitiren: {finished}/{len(cars)}  sure: {frame / FPS:.1f} sn")
        print("    " + lap_summary(best_car))
        print("    " + breakdown_summary(best_car, f))
        all_laps = [n for c in cars for n in c.lap_frames]
        if all_laps:
            fastest = min(all_laps) / FPS
            self.best_lap = fastest if self.best_lap is None else min(self.best_lap, fastest)
            print(f"    Jenerasyonun en hizli turu: {fastest:.2f} sn  | tum zamanlar: {self.best_lap:.2f} sn")
        else:
            fastest = None
            print("    Jenerasyonun en hizli turu: - (tur tamamlayan yok)")
        self.write_csv_row(best, avg, finished, fastest)

        # --- Kayıt: rekor kırıldıysa ve/veya takvimdeki jenerasyonsa ---
        # car_config ve sprite da saklanır: izleme modu arabayı eğitildiği fizikle sürer
        meta = {"generation": self.generation, "name": f["name"], "track": self.track.name,
                "run_id": self.run_id, "max_laps": f["max_laps"], "robustness": robustness_kwargs(f),
                "car_config": self.car_cfg, "car_sprite": f.get("car_sprite")}
        if self.best_ever is None or best > self.best_ever:
            self.best_ever = best
            if self.save_models:
                path = model_io.best_path(f["name"])
                model_io.save_genome(path, best_genome, reason="rekor", **meta)
                print(f"    Yeni rekor {best:.1f} -> {os.path.relpath(path, BASE_DIR)}")
        if self.save_models and model_io.is_scheduled_generation(self.generation):
            path = model_io.generation_path(f["name"], self.generation)
            model_io.save_genome(path, best_genome, reason="takvim", **meta)
            print(f"    Takvim kaydi -> {os.path.relpath(path, BASE_DIR)}")
        self.generation += 1

    # --- CSV ---
    def start_csv(self):
        """Her eğitim logs/<isim>_stats.csv dosyasını baştan yazar."""
        if not self.save_models:
            self.csv_path = None
            return
        os.makedirs(plot.LOGS_DIR, exist_ok=True)
        self.csv_path = plot.stats_path(self.fit["name"])
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(plot.CSV_HEADER)

    def write_csv_row(self, best, avg, finished, fastest):
        if not getattr(self, "csv_path", None):
            return
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([self.generation, f"{best:.3f}", f"{avg:.3f}", finished,
                                     f"{fastest:.3f}" if fastest is not None else ""])

    # --- çizim ---
    def draw(self, cars, frame):
        f = self.fit
        live = [compute_fitness(c, f) for c in cars]
        best_i = max(range(len(cars)), key=lambda i: live[i])
        best_car = cars[best_i]

        self.track.draw(self.screen, show_checkpoints=self.show_cps, next_cp=best_car.next_cp)
        for i, c in enumerate(cars):
            if c.alive and i != best_i:
                c.draw(self.screen, show_sensors=self.show_sensors)
        best_car.draw(self.screen, show_sensors=self.show_sensors, highlight=True)

        alive = sum(c.alive for c in cars)
        lines = [
            f"Kisilik: {f['name']}",
            f"Jenerasyon: {self.generation}",
            f"Hayatta: {alive} / {len(cars)}",
            f"En iyi fitness (bu jen.): {live[best_i]:.1f}",
            f"En iyi fitness (tum):     {max(self.best_ever or 0, live[best_i]):.1f}",
            f"Sure: {frame / FPS:5.1f} / {f['max_seconds']:.0f} sn",
            "HIZLI MOD" if self.fast else "",
            "S: sensor | C: checkpoint | G: grafik | F: hizli | ESC: bitir",
        ]
        ui.draw_hud(self.screen, [s for s in lines if s])

        # Sağ alt köşede canlı grafik (sadece jenerasyon bitince yeniden oluşturulur)
        if self.show_chart:
            if self.chart_surface is None:
                self.chart_surface = ui.fitness_chart(self.history)
            sw, sh = self.screen.get_size()
            cw, ch = self.chart_surface.get_size()
            self.screen.blit(self.chart_surface, (sw - cw - 10, sh - ch - 10))
        pygame.display.flip()

    # --- ana döngü ---
    def run(self, generations=1000):
        pop = neat.Population(self.neat_config)
        self.start_csv()
        rk = robustness_kwargs(self.fit)
        print(f"Egitim basliyor: {self.fit['name']} | max tur {self.fit['max_laps']} | "
              f"baslangic sapmasi: {'±%gpx ±%gderece' % rk['start_jitter'] if any(rk['start_jitter']) else 'kapali'} | "
              f"sensor gurultusu: {'%g' % rk['sensor_noise'] if rk['sensor_noise'] else 'kapali'}")
        try:
            pop.run(self.eval_genomes, generations)
        except StopTraining:
            print("Egitim kullanici tarafindan durduruldu.")
        # Eğitim nasıl biterse bitsin (sınır, ESC, pencere kapatma) grafiği çiz
        if self.csv_path and self.history:
            png = plot.plot_stats(self.csv_path, title=f"Egitim: {self.fit['name']} ({self.track.name})")
            print(f"Istatistikler: {os.path.relpath(self.csv_path, BASE_DIR)}  |  "
                  f"Grafik: {os.path.relpath(png, BASE_DIR)}")
        return pop.best_genome


def run_training(track, fitness_path=None, generations=1000):
    """main.py menüsünden çağrılır. Dönüş: 'menu' veya 'quit'."""
    trainer = Trainer(track, fitness_path)
    trainer.run(generations)
    return "quit" if trainer.quit_requested else "menu"


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="NEAT egitimi")
    ap.add_argument("--track", default="track1")
    ap.add_argument("--fitness", default=None, help="fitness ayar dosyasi (varsayilan fitness_config.json)")
    ap.add_argument("--generations", type=int, default=1000)
    ap.add_argument("--headless", action="store_true", help="pencere acmadan calis (test)")
    a = ap.parse_args()
    if a.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    t = Track(a.track)
    if a.headless:
        pygame.display.set_mode((1, 1))
    Trainer(t, a.fitness, headless=a.headless).run(a.generations)
    pygame.quit()
