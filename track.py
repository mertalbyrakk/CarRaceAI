"""Pist yükleme ve çizim.

Bir pist, tracks/<isim>/ klasöründeki üç dosyadan oluşur:
  - track.json          : start noktası, checkpoint'ler, orta çizgi, yol genişliği
  - track_bg.png        : sadece ekranda gösterilen arka plan
  - collision_mask.png  : beyaz = yol, siyah = duvar (fizik SADECE buradan okunur)

Tüm fizik "dünya" koordinatlarında (görselin kendi pikselleri) çalışır.
Ekrana çizerken tek bir ölçek katsayısı (scale) ile küçültülür.
"""
import json
import math
import os

import numpy as np
import pygame

TRACKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracks")


def list_tracks():
    """tracks/ altındaki geçerli pist klasörlerinin adlarını döndürür."""
    if not os.path.isdir(TRACKS_DIR):
        return []
    return sorted(
        d for d in os.listdir(TRACKS_DIR)
        if os.path.isfile(os.path.join(TRACKS_DIR, d, "track.json"))
    )


def segments_intersect(p1, p2, q1, q2):
    """p1-p2 doğru parçası q1-q2 doğru parçasını kesiyor mu?"""
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(q1, q2, p1)
    d2 = cross(q1, q2, p2)
    d3 = cross(p1, p2, q1)
    d4 = cross(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


class Track:
    def __init__(self, name="track1", window_size=900):
        self.name = name
        folder = os.path.join(TRACKS_DIR, name)
        with open(os.path.join(folder, "track.json"), encoding="utf-8") as f:
            data = json.load(f)

        # --- Çarpışma maskesi: road[x, y] == True ise yol ---
        mask_img = pygame.image.load(os.path.join(folder, data.get("collision_mask", "collision_mask.png")))
        rgb = pygame.surfarray.array3d(mask_img)          # şekil: (genişlik, yükseklik, 3)
        self.road = rgb.mean(axis=2) > 127                 # beyaz → True
        self.width, self.height = self.road.shape

        self.bg_path = os.path.join(folder, data.get("image", "track_bg.png"))
        self.track_width = float(data.get("track_width", 140))

        s = data["start"]
        self.start = (float(s["x"]), float(s["y"]), float(s["angle_deg"]))

        self.checkpoints = [((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))
                            for a, b in data["checkpoints"]]
        self.centerline = [(float(x), float(y)) for x, y in data["centerline"]]
        self.cp_mid = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in self.checkpoints]
        self.cp_forward = [self._forward_dir(m) for m in self.cp_mid]
        # Bir checkpoint'ten sonrakine olan düz mesafe ("yaklaşma" hesabı için)
        n = len(self.checkpoints)
        self.cp_gap = [math.dist(self.cp_mid[i], self.cp_mid[(i + 1) % n]) for i in range(n)]

        # --- Çizim ölçeği ---
        self.scale = window_size / max(self.width, self.height)
        self.screen_size = (int(self.width * self.scale), int(self.height * self.scale))
        self._bg_scaled = None

    # ------------------------------------------------------------------ fizik
    def is_road(self, x, y):
        xi, yi = int(x), int(y)
        if 0 <= xi < self.width and 0 <= yi < self.height:
            return bool(self.road[xi, yi])
        return False

    def raycast(self, x, y, angles, max_dist, step=2.0):
        """Verilen açılarda (radyan) duvara kadar olan mesafeleri numpy ile ölçer."""
        angles = np.asarray(angles)
        d = np.arange(step, max_dist + step, step)                      # (k,)
        xs = (x + np.cos(angles)[:, None] * d).astype(np.int32)          # (ışın, k)
        ys = (y + np.sin(angles)[:, None] * d).astype(np.int32)
        inside = (xs >= 0) & (xs < self.width) & (ys >= 0) & (ys < self.height)
        hit = ~inside
        hit[inside] = ~self.road[xs[inside], ys[inside]]
        # Her ışın için ilk duvar indeksini bul; hiç yoksa max_dist
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        return np.where(any_hit, d[first], max_dist)

    def _forward_dir(self, point):
        """Bir noktaya en yakın orta çizgi noktasından yarış yönünü (birim vektör) bulur."""
        cl = self.centerline
        i = min(range(len(cl)), key=lambda k: (cl[k][0] - point[0]) ** 2 + (cl[k][1] - point[1]) ** 2)
        a = cl[i - 1]
        b = cl[(i + 1) % len(cl)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1.0
        return dx / L, dy / L

    def crossed_checkpoint(self, idx, old_pos, new_pos):
        """old_pos→new_pos hareketi checkpoint idx'i DOĞRU yönde kesti mi?"""
        a, b = self.checkpoints[idx]
        if not segments_intersect(old_pos, new_pos, a, b):
            return False
        fx, fy = self.cp_forward[idx]
        return (new_pos[0] - old_pos[0]) * fx + (new_pos[1] - old_pos[1]) * fy > 0

    # ------------------------------------------------------------------ çizim
    def to_screen(self, x, y):
        return int(x * self.scale), int(y * self.scale)

    def background(self):
        if self._bg_scaled is None:  # convert() için pencere açık olmalı, o yüzden geç yükleme
            img = pygame.image.load(self.bg_path).convert()
            self._bg_scaled = pygame.transform.smoothscale(img, self.screen_size)
        return self._bg_scaled

    def draw(self, screen, show_checkpoints=False, next_cp=None):
        screen.blit(self.background(), (0, 0))
        if show_checkpoints:
            font = pygame.font.SysFont("consolas", 14, bold=True)
            for i, (a, b) in enumerate(self.checkpoints):
                color = (255, 60, 60) if i == 0 else (255, 220, 0)
                if i == next_cp:
                    color = (0, 255, 120)
                pygame.draw.line(screen, color, self.to_screen(*a), self.to_screen(*b), 3)
                screen.blit(font.render(str(i), True, (255, 255, 255)), self.to_screen(*b))
