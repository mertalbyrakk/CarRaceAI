"""Araba: kuşbakışı basit fizik, 7 ışın sensörü, çarpışma ve checkpoint takibi.

Araba kimin sürdüğünü bilmez. Her karede update(gaz, direksiyon) çağrılır:
  gaz        : -1 (tam fren/geri) ... +1 (tam gaz)
  direksiyon : -1 (sola) ... +1 (sağa)
Bu komutu klavye de verebilir, bir NEAT ağı da. İleride Yarış Modu'nda
farklı "kişilikte" 8 ağ aynı Car sınıfını kullanacak.
"""
import glob
import json
import math
import os
import random

import numpy as np
import pygame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets", "cars")
DEFAULT_CAR_CONFIG = os.path.join(BASE_DIR, "car_config.json")

# car_config.json'da bir değer eksikse kullanılacak yedek değerler
FALLBACK_CONFIG = {
    "max_speed": 9.0, "max_reverse": 2.5, "accel": 0.18, "brake": 0.40,
    "drag": 0.04, "friction": 0.008, "turn_rate": 4.2, "full_turn_speed": 2.5,
    "sensor_range": 300.0, "sensor_angles_deg": [-90, -60, -30, 0, 30, 60, 90],
}


def load_car_config(path=None):
    """car_config.json'u okur; '_' ile başlayan açıklama alanlarını atlar."""
    cfg = dict(FALLBACK_CONFIG)
    path = path or DEFAULT_CAR_CONFIG
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if not k.startswith("_")})
    return cfg


IDLE_SPEED = 0.3             # bu hızın altı "duruyor" sayılır
CAR_LENGTH = 40              # dünya pikseli
CAR_WIDTH = 22

_sprite_cache = {}


def available_sprites():
    return sorted(glob.glob(os.path.join(ASSETS_DIR, "*.png")))


def load_sprite(path, scale):
    """PNG'yi yükleyip arabanın burnu +x yönüne bakacak şekilde döndürür ve ölçekler."""
    key = (path, round(scale, 4))
    if key not in _sprite_cache:
        img = pygame.image.load(path).convert_alpha()
        img = pygame.transform.rotate(img, -90)           # görseller yukarı bakıyor → sağa çevir
        size = (max(1, int(CAR_LENGTH * scale)), max(1, int(CAR_WIDTH * scale)))
        _sprite_cache[key] = pygame.transform.smoothscale(img, size)
    return _sprite_cache[key]


class Car:
    def __init__(self, track, sprite=None, color=(230, 60, 60), allow_reverse=False, config=None,
                 start_jitter=(0.0, 0.0), sensor_noise=0.0):
        """config: load_car_config() sonucu (dict). Verilmezse car_config.json okunur.
        start_jitter: (piksel, derece) → başlangıç konumu ±piksel, açısı ±derece rastgele kayar.
        sensor_noise: sensör okumalarına eklenen bağıl gürültü (0.02 = ±%2 civarı). 0 = kapalı.
        Bu ikisi eğitimde arabanın tek bir yörüngeyi ezberlemesini zorlaştırır."""
        self.track = track
        self.start_jitter = start_jitter
        self.sensor_noise = float(sensor_noise)
        self.sprite_path = sprite      # None → renkli dikdörtgen
        self.color = color
        self.allow_reverse = allow_reverse
        self.p = config if config is not None else load_car_config()
        self.sensor_range = float(self.p["sensor_range"])
        self.sensor_angles = list(self.p["sensor_angles_deg"])
        self.reset()

    # ------------------------------------------------------------------ durum
    def reset(self):
        x, y, ang = self.track.start
        self.x, self.y = x, y
        self.angle = ang          # derece; 0 = sağ, pozitif = saat yönü (y aşağı)
        self._apply_start_jitter()
        self.speed = 0.0
        self.alive = True
        self.finished = False     # max tur sayısını tamamladı mı
        self.crash_reason = None  # "duvar", "zaman asimi", "bitirdi"
        # Checkpoint takibi: araba 0 numaralı çizginin üzerinde başlar, ilk hedef 1
        self.next_cp = 1 % len(self.track.checkpoints)
        self.cps_passed = 0
        self.laps = 0
        self.lap_frames = []      # her turun kaç karede tamamlandığı
        self._lap_start = 0
        self.frames = 0
        self.frames_since_cp = 0
        self.idle_frames = 0      # art arda kaç karedir neredeyse duruyor
        self.speed_sum = 0.0
        self.sensors = np.full(len(self.sensor_angles), self.sensor_range)
        self.read_sensors()

    # ------------------------------------------------------------------ fizik
    def update(self, throttle, steer):
        """Bir kare ilerlet. Dönüş: bu karede yeni checkpoint geçildiyse True."""
        if not self.alive:
            return False
        p = self.p
        throttle = max(-1.0, min(1.0, float(throttle)))
        steer = max(-1.0, min(1.0, float(steer)))

        # 1) Hız: gaz / fren / sürtünme
        if throttle > 0:
            self.speed += p["accel"] * throttle
        elif throttle < 0:
            if self.speed > 0:
                self.speed += p["brake"] * throttle          # fren
            elif self.allow_reverse:
                self.speed += p["accel"] * 0.6 * throttle    # geri vites
        else:
            # gaz yok: sıfıra doğru yavaşla
            if self.speed > 0:
                self.speed = max(0.0, self.speed - p["drag"])
            elif self.speed < 0:
                self.speed = min(0.0, self.speed + p["drag"])
        self.speed -= self.speed * p["friction"]
        min_speed = -p["max_reverse"] if self.allow_reverse else 0.0
        self.speed = max(min_speed, min(p["max_speed"], self.speed))

        # 2) Dönüş: dururken dönemez, geri giderken direksiyon ters çalışır
        grip = min(1.0, abs(self.speed) / p["full_turn_speed"])
        direction = 1 if self.speed >= 0 else -1
        self.angle = (self.angle + steer * p["turn_rate"] * grip * direction) % 360

        # 3) Konum
        old = (self.x, self.y)
        rad = math.radians(self.angle)
        self.x += math.cos(rad) * self.speed
        self.y += math.sin(rad) * self.speed

        self.frames += 1
        self.frames_since_cp += 1
        self.idle_frames = self.idle_frames + 1 if abs(self.speed) < IDLE_SPEED else 0
        self.speed_sum += self.speed

        # 4) Çarpışma: köşelerden biri siyah piksele değerse elenir
        if not all(self.track.is_road(cx, cy) for cx, cy in self.corners()):
            self.alive = False
            self.crash_reason = "duvar"

        # 5) Checkpoint: sadece SIRADAKİ checkpoint, sadece DOĞRU yönde sayılır
        new_cp = False
        if self.alive and self.track.crossed_checkpoint(self.next_cp, old, (self.x, self.y)):
            if self.next_cp == 0:
                self.laps += 1                # start/finish çizgisi → tur tamam
                self.lap_frames.append(self.frames - self._lap_start)
                self._lap_start = self.frames
            self.cps_passed += 1
            self.next_cp = (self.next_cp + 1) % len(self.track.checkpoints)
            self.frames_since_cp = 0
            new_cp = True

        self.read_sensors()
        return new_cp

    def corners(self):
        rad = math.radians(self.angle)
        c, s = math.cos(rad), math.sin(rad)
        hl, hw = CAR_LENGTH / 2, CAR_WIDTH / 2
        return [(self.x + c * dx - s * dy, self.y + s * dx + c * dy)
                for dx, dy in ((hl, hw), (hl, -hw), (-hl, hw), (-hl, -hw))]

    def _apply_start_jitter(self):
        """Başlangıç konumunu/açısını rastgele kaydırır; araba yol dışında kalırsa yeniden dener."""
        pos_j, ang_j = self.start_jitter
        if not pos_j and not ang_j:
            return
        x0, y0, a0 = self.x, self.y, self.angle
        for _ in range(20):
            self.x = x0 + random.uniform(-pos_j, pos_j)
            self.y = y0 + random.uniform(-pos_j, pos_j)
            self.angle = a0 + random.uniform(-ang_j, ang_j)
            if all(self.track.is_road(cx, cy) for cx, cy in self.corners()):
                return
        self.x, self.y, self.angle = x0, y0, a0

    def read_sensors(self):
        angles = [math.radians(self.angle + a) for a in self.sensor_angles]
        self.sensors = self.track.raycast(self.x, self.y, angles, self.sensor_range)
        if self.sensor_noise > 0:
            # Her ışına bağıl gauss gürültüsü; değer 0..menzil dışına çıkmasın
            noise = np.random.normal(1.0, self.sensor_noise, len(self.sensors))
            self.sensors = np.clip(self.sensors * noise, 0.0, self.sensor_range)
        return self.sensors

    # ------------------------------------------------------------------ yapay zeka için
    def get_inputs(self):
        """NEAT girdileri: 7 sensör (0-1) + hız (0-1)."""
        return [float(d) / self.sensor_range for d in self.sensors] + [self.speed / self.p["max_speed"]]

    def avg_speed(self):
        return self.speed_sum / self.frames if self.frames else 0.0

    def distance_to_next_cp(self):
        mx, my = self.track.cp_mid[self.next_cp]
        return math.hypot(mx - self.x, my - self.y)

    # ------------------------------------------------------------------ çizim
    def draw(self, screen, show_sensors=False, highlight=False, ray_colors=None):
        """ray_colors: her ışının ucu için renk listesi (sinir ağı paneliyle eşleştirmek için)."""
        t = self.track
        sx, sy = t.to_screen(self.x, self.y)

        if show_sensors and self.alive:
            for i, (a, d) in enumerate(zip(self.sensor_angles, self.sensors)):
                rad = math.radians(self.angle + a)
                end = t.to_screen(self.x + math.cos(rad) * d, self.y + math.sin(rad) * d)
                pygame.draw.line(screen, (0, 200, 255), (sx, sy), end, 1)
                tip = ray_colors[i] if ray_colors else (255, 80, 80)
                pygame.draw.circle(screen, tip, end, 5 if ray_colors else 3)

        if self.sprite_path:
            img = load_sprite(self.sprite_path, t.scale)
            img = pygame.transform.rotate(img, -self.angle)   # pygame saat yönünün tersine döndürür
            if not self.alive:
                img = img.copy()
                img.set_alpha(90)
            screen.blit(img, img.get_rect(center=(sx, sy)))
        else:
            pts = [t.to_screen(cx, cy) for cx, cy in self.corners()]
            pts = [pts[0], pts[1], pts[3], pts[2]]          # ön-sağ, ön-sol, arka-sol, arka-sağ
            if self.alive or self.finished:
                pygame.draw.polygon(screen, self.color, pts)
                pygame.draw.polygon(screen, (20, 20, 20), pts, 1)
                # Ön cam: arabanın hangi yöne baktığı görünsün
                fr, fl = pts[0], pts[1]
                cx, cy = (fr[0] + fl[0] + 2 * sx) / 4, (fr[1] + fl[1] + 2 * sy) / 4
                pygame.draw.line(screen, (230, 240, 255),
                                 ((fr[0] + cx) / 2, (fr[1] + cy) / 2), ((fl[0] + cx) / 2, (fl[1] + cy) / 2), 2)
            else:
                # Elenen araba: kendi renginin soluk hali, yarı saydam
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ox, oy = min(xs) - 1, min(ys) - 1
                tmp = pygame.Surface((max(xs) - ox + 2, max(ys) - oy + 2), pygame.SRCALPHA)
                faded = tuple(int(c * 0.55 + 110 * 0.45) for c in self.color[:3]) + (120,)
                pygame.draw.polygon(tmp, faded, [(x - ox, y - oy) for x, y in pts])
                pygame.draw.polygon(tmp, (0, 0, 0, 120), [(x - ox, y - oy) for x, y in pts], 1)
                screen.blit(tmp, (ox, oy))

        if highlight:
            r = int(CAR_LENGTH * t.scale * 0.9)
            pygame.draw.circle(screen, (255, 255, 0), (sx, sy), r, 2)
