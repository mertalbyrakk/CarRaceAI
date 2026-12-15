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

import cv2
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


def load_road_mask(path):
    """Maskeyi okur: road[x, y] == True ise yol. Kural: RGB ortalaması > 127 (beyaz = yol).
    OpenCV ile okunur (pygame'den ~5 kat hızlı); ortalama > 127 ⇔ R+G+B > 381 tam sayı karşılığıyla
    pygame'li eski okumayla bit bit aynı sonucu verir."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)     # (yükseklik, genişlik, 3) BGR
    if img is None:
        raise IOError(f"Maske okunamadi: {path}")
    return np.ascontiguousarray((img.sum(axis=2, dtype=np.uint16) > 381).T)  # → (genişlik, yükseklik)


class Track:
    def __init__(self, name="track1", window_size=900):
        self.name = name
        folder = os.path.join(TRACKS_DIR, name)
        with open(os.path.join(folder, "track.json"), encoding="utf-8") as f:
            data = json.load(f)

        # --- Çarpışma maskesi: road[x, y] == True ise yol ---
        self.road = load_road_mask(os.path.join(folder, data.get("collision_mask", "collision_mask.png")))
        self.width, self.height = self.road.shape
        self._prepare_ray_marching()

        self.bg_path = os.path.join(folder, data.get("image", "track_bg.png"))
        if not os.path.isfile(self.bg_path):
            self.bg_path = self._fallback_background(folder, data)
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
        # Bir turun uzunluğu = kapalı orta çizginin uzunluğu (verimlilik puanı ve süre ölçeği için)
        cl = self.centerline
        self.lap_length = sum(math.dist(cl[i], cl[(i + 1) % len(cl)]) for i in range(len(cl)))
        self._prepare_centerline_map()

        # --- Çizim ölçeği ---
        self.scale = window_size / max(self.width, self.height)
        self.screen_size = (int(self.width * self.scale), int(self.height * self.scale))
        self._bg_scaled = None

    @staticmethod
    def _fallback_background(folder, data):
        """track.json'daki arka plan dosyası yoksa klasördeki başka bir görseli (yoksa maskeyi) kullan.
        Arka plan sadece görüntüdür; fiziği etkilemez."""
        skip = {data.get("collision_mask", "collision_mask.png"), "track_check.png"}
        others = sorted(fn for fn in os.listdir(folder)
                        if fn.lower().endswith((".png", ".jpg", ".jpeg")) and fn not in skip)
        pick = others[0] if others else data.get("collision_mask", "collision_mask.png")
        print(f"Uyari: {os.path.basename(folder)}/{data.get('image', 'track_bg.png')} yok, "
              f"arka plan olarak {pick} kullaniliyor.")
        return os.path.join(folder, pick)

    # ------------------------------------------------------------------ fizik
    def is_road(self, x, y):
        xi, yi = int(x), int(y)
        if 0 <= xi < self.width and 0 <= yi < self.height:
            return bool(self.road[xi, yi])
        return False

    CL_STEP = 3.0     # orta çizgi haritası için örnekleme aralığı (px)

    def _prepare_centerline_map(self):
        """Her piksel için en yakın orta çizgi noktası (OpenCV distanceTransformWithLabels).
        Böylece her karede tek tablo okumasıyla: arabanın pist boyunca konumu (yay uzunluğu, px)
        ve o noktadaki yarış yönü bulunur. Yön girdisi ve ters gitme kontrolü bunu kullanır."""
        cl = np.asarray(self.centerline, float)
        closed = np.vstack([cl, cl[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        total = cum[-1]
        s = np.linspace(0, total, max(8, int(total / self.CL_STEP)), endpoint=False)
        px = np.interp(s, cum, closed[:, 0])
        py = np.interp(s, cum, closed[:, 1])
        # Yarış yönü: komşu noktalardan (orta çizgi yarış yönünde sıralı)
        dx = np.roll(px, -2) - np.roll(px, 2)
        dy = np.roll(py, -2) - np.roll(py, 2)
        heading = np.arctan2(dy, dx)
        img = np.full((self.height, self.width), 255, np.uint8)        # (y, x)
        xi = np.clip(np.round(px).astype(int), 0, self.width - 1)
        yi = np.clip(np.round(py).astype(int), 0, self.height - 1)
        img[yi, xi] = 0                                                # orta çizgi pikselleri = 0
        _, labels = cv2.distanceTransformWithLabels(img, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lab2idx = np.zeros(labels.max() + 1, np.int32)
        lab2idx[labels[yi, xi]] = np.arange(len(s))                    # aynı piksele düşen noktalar: sonuncusu
        nearest = lab2idx[labels].T                                    # (x, y) → orta çizgi indeksi
        self._cl_index = memoryview(np.ascontiguousarray(nearest, dtype=np.uint16).tobytes()).cast("H")
        self.cl_s = s.tolist()                                         # indeks → pist boyunca konum (px)
        self.cl_heading = heading.tolist()                             # indeks → yarış yönü (radyan)
        self.cl_x, self.cl_y = px.tolist(), py.tolist()                # indeks → nokta (ön görüş çizimi için)
        self.cl_total = float(total)
        self.cl_step = float(total) / len(s)                           # ardışık noktalar arası (~3 px)

    def ahead_index(self, idx, dist):
        """idx noktasından yarış yönünde dist px ilerideki orta çizgi noktasının indeksi (tur başına sarar)."""
        return (idx + int(round(dist / self.cl_step))) % len(self.cl_s)

    def track_position(self, x, y):
        """(x, y) için en yakın orta çizgi noktasının indeksi (görsel dışında en yakın kenar)."""
        xi = min(max(int(x), 0), self.width - 1)
        yi = min(max(int(y), 0), self.height - 1)
        return self._cl_index[xi * self.height + yi]

    def _prepare_ray_marching(self):
        """Sensörler için önceden hesaplanan duvar mesafesi haritası (OpenCV distanceTransform).
        dist[x, y] = o yol pikselinden en yakın duvara (veya görsel dışına) uzaklık, aşağı yuvarlanmış.
        Hızlı erişim için düz bytes olarak saklanır (indeks = x * yükseklik + y)."""
        padded = np.pad(self.road, 1, constant_values=False).astype(np.uint8)   # görsel dışı = duvar
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        self._dist = np.minimum(np.floor(dt), 255).astype(np.uint8).tobytes()
        self._road_bytes = self.road.astype(np.uint8).tobytes()
        self._ray_steps = {}

    def raycast(self, x, y, angles, max_dist, step=2.0):
        """Duvara kadar olan mesafeler: distanceTransform haritası üzerinde "ray marching".
        Işın her adımda bulunduğu yerdeki duvar mesafesi - 1.5 px kadar ilerler (1.5 px, piksele
        yuvarlamanın payı: atlanan kısmın tamamı kesinlikle yoldur). Duvara yaklaşınca eski yöntemin
        2 px'lik adımlarıyla bitirir. Böylece sonuç raycast_steps ile BİREBİR aynıdır, sadece çoğu
        boş yol tek tek örneklenmeden atlanır."""
        key = (max_dist, step)
        dl = self._ray_steps.get(key)
        if dl is None:      # eski yöntemle aynı örnek mesafeleri (2, 4, ..., max_dist)
            dl = self._ray_steps[key] = np.arange(step, max_dist + step, step).tolist()
        n = len(dl)
        W, H, D, R = self.width, self.height, self._dist, self._road_bytes
        angles = np.asarray(angles)
        out = []
        for c, s in zip(np.cos(angles).tolist(), np.sin(angles).tolist()):
            t = 0.0
            while True:                                   # 1) büyük adımlarla atla
                px, py = int(x + c * t), int(y + s * t)
                if px < 0 or py < 0 or px >= W or py >= H:
                    break
                safe = D[px * H + py] - 1.5
                if safe < step:
                    break
                t += safe
                if t >= max_dist:
                    break
            k = int(t // step)                            # 2) kalan kısmı eski 2 px adımlarla
            hit = max_dist
            while k < n:
                d = dl[k]
                px, py = int(x + c * d), int(y + s * d)
                if px < 0 or py < 0 or px >= W or py >= H or not R[px * H + py]:
                    hit = d
                    break
                k += 1
            out.append(hit)
        return np.array(out)

    def raycast_steps(self, x, y, angles, max_dist, step=2.0):
        """ESKİ yöntem (karşılaştırma/test için): her ışın boyunca 2 px'de bir örnek, numpy ile."""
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

    def crossed_checkpoint_backward(self, idx, old_pos, new_pos):
        """old_pos→new_pos hareketi checkpoint idx'i TERS yönde kesti mi? (geri dönen araba)"""
        a, b = self.checkpoints[idx]
        if not segments_intersect(old_pos, new_pos, a, b):
            return False
        fx, fy = self.cp_forward[idx]
        return (new_pos[0] - old_pos[0]) * fx + (new_pos[1] - old_pos[1]) * fy < 0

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
