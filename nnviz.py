"""Sinir ağı görselleştirme paneli (izleme modunda arabanın "beyni").

Düzen: solda giriş nöronları (sensörler + hız), sağda çıkışlar (gaz/fren, direksiyon),
ortada gizli nöronlar (NEAT'in eklediği ara katmanlar).
Bağlantı: kalınlık = |ağırlık|, yeşil = pozitif, kırmızı = negatif; devre dışı olanlar çizilmez.
Canlı: nöronların parlaklığı o anki değerlerini, bağlantıların opaklığı taşıdıkları sinyali gösterir.
"""
import pygame
from neat.graphs import feed_forward_layers

import ui

PANEL_W = 380

# Sensör ışınlarıyla eşleşen renkler (car.draw(ray_colors=...) aynı listeyi kullanır)
SENSOR_COLORS = [
    (255, 99, 132), (255, 159, 64), (255, 214, 0), (80, 220, 120),
    (54, 162, 235), (120, 110, 255), (230, 110, 230),
    (190, 190, 190), (150, 150, 150),     # (fazladan sensör olursa)
]
POS = (60, 200, 110)
NEG = (230, 70, 70)


def sensor_colors(n):
    return [SENSOR_COLORS[i % len(SENSOR_COLORS)] for i in range(n)]


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class NetPanel:
    def __init__(self, genome, neat_config, sensor_angles, meta=None):
        gc = neat_config.genome_config
        self.inputs = list(gc.input_keys)
        self.outputs = list(gc.output_keys)
        self.sensor_angles = list(sensor_angles)
        self.meta = meta or {}
        # Sadece açık (enabled) bağlantılar
        self.conns = [(k, c.weight) for k, c in genome.connections.items() if c.enabled]
        keys = [k for k, _ in self.conns]
        layers, required = feed_forward_layers(self.inputs, self.outputs, keys)
        # Gizli nöronlar: çıkış olmayan ve çıkışı etkileyen nöronlar; katman sırasına göre sütunlar
        self.hidden_cols = []
        for layer in layers:
            hid = sorted(n for n in layer if n not in self.outputs)
            if hid:
                self.hidden_cols.append(hid)
        self.hidden = [n for col in self.hidden_cols for n in col]
        self.n_total_hidden = len([n for n in genome.nodes if n not in self.outputs])
        cc = (meta or {}).get("car_config") or {}
        self.labels_in = [f"Sensor {a:+d}" for a in self.sensor_angles] + ["Hiz"]
        self.colors_in = sensor_colors(len(self.sensor_angles)) + [(255, 255, 255)]
        if cc.get("yon_girdisi") or len(self.inputs) == len(self.sensor_angles) + 3:
            self.labels_in += ["Yon sin", "Yon cos"]
            self.colors_in += [(255, 170, 60), (255, 120, 200)]
        ahead_cols = [(255, 200, 60), (255, 140, 40), (255, 80, 80)]
        for k, d in enumerate(cc.get("on_gorus_px") or []):
            self.labels_in.append(f"Ileri {d}")
            self.colors_in.append(ahead_cols[k % len(ahead_cols)])
        self.n_unsigned = len(self.sensor_angles) + 1     # sensörler + hız 0..1; yön girdileri -1..1
        self.pos = {}
        self._layout_size = None

    # --- yerleşim ---
    def _layout(self, w, h):
        top, bottom = 70, h - 120
        x_in, x_out = 150, w - 115
        n_cols = len(self.hidden_cols)

        def column(nodes, x):
            gap = (bottom - top) / max(1, len(nodes))
            for i, n in enumerate(nodes):
                self.pos[n] = (int(x), int(top + gap * (i + 0.5)))

        column(self.inputs, x_in)
        column(self.outputs, x_out)
        for c, nodes in enumerate(self.hidden_cols):
            column(nodes, x_in + (x_out - x_in) * (c + 1) / (n_cols + 1))
        self._layout_size = (w, h)

    # --- çizim ---
    def draw(self, screen, rect, values):
        """values: net.values (nöron anahtarı → o anki değer)."""
        if self._layout_size != rect.size:
            self._layout(*rect.size)
        surf = pygame.Surface(rect.size, pygame.SRCALPHA)
        surf.fill((16, 18, 22, 255))
        w, h = rect.size
        ui.text(surf, "Sinir agi (canli)", (16, 14), 20, (255, 220, 0), True)
        ui.text(surf, "yesil = + agirlik  kirmizi = -  kalinlik = |agirlik|",
                (16, 42), 12, (150, 150, 150))

        # Bağlantılar: opaklık = taşınan sinyal |değer × ağırlık|
        for (a, b), wgt in self.conns:
            if a not in self.pos or b not in self.pos:
                continue
            signal = min(1.0, abs(values.get(a, 0.0) * wgt))
            alpha = int(50 + 205 * signal)
            col = (POS if wgt >= 0 else NEG) + (alpha,)
            width = max(1, min(7, int(1 + abs(wgt) * 1.5)))
            pygame.draw.line(surf, col, self.pos[a], self.pos[b], width)

        r = 13
        # Girişler: değer 0..1 (sensör = ışın uzunluğu / menzil)
        for i, k in enumerate(self.inputs):
            signed = i >= self.n_unsigned
            raw = values.get(k, 0.0)
            v = abs(max(-1.0, min(1.0, raw))) if signed else max(0.0, min(1.0, raw))
            x, y = self.pos[k]
            base = self.colors_in[i] if i < len(self.colors_in) else (200, 200, 200)
            pygame.draw.circle(surf, _mix((25, 25, 25), base, 0.15 + 0.85 * v), (x, y), r)
            pygame.draw.circle(surf, base, (x, y), r, 2)
            label = self.labels_in[i] if i < len(self.labels_in) else f"Giris {i}"
            ui.text(surf, label, (x - r - 8, y - 15), 13, base, True, "topright")
            # Değer çubuğu: ışının ne kadar uzun olduğu
            bx, bw = x - r - 98, 90
            pygame.draw.rect(surf, (50, 50, 50), (bx, y + 3, bw, 6))
            if signed:                                        # ortadan sağa (+) / sola (-)
                mid = bx + bw // 2
                w = int(bw / 2 * v)
                pygame.draw.rect(surf, base, (mid if raw >= 0 else mid - w, y + 3, w, 6))
                ui.text(surf, f"{raw:+.2f}", (x - r - 8, y + 12), 11, (170, 170, 170), anchor="topright")
            else:
                pygame.draw.rect(surf, base, (bx, y + 3, int(bw * v), 6))
                ui.text(surf, f"{v:.2f}", (x - r - 8, y + 12), 11, (170, 170, 170), anchor="topright")

        # Gizli ve çıkış nöronları: tanh değeri -1..1
        def signed_node(k, radius):
            v = max(-1.0, min(1.0, values.get(k, 0.0)))
            col = _mix((35, 35, 35), POS if v >= 0 else NEG, abs(v))
            x, y = self.pos[k]
            pygame.draw.circle(surf, col, (x, y), radius)
            pygame.draw.circle(surf, (200, 200, 200), (x, y), radius, 1)
            return v, x, y

        for k in self.hidden:
            signed_node(k, 10)

        out_names = ["Gaz/Fren", "Direksiyon"]
        for i, k in enumerate(self.outputs):
            v, x, y = signed_node(k, 16)
            name = out_names[i] if i < len(out_names) else f"Cikis {i}"
            if i == 0:
                meaning = "gaz" if v > 0 else ("fren" if v < 0 else "-")
            elif i == 1:
                meaning = "sag" if v > 0.05 else ("sol" if v < -0.05 else "duz")
            else:
                meaning = ""
            ui.text(surf, name, (x + 22, y - 16), 13, (255, 255, 255), True)
            ui.text(surf, f"{v:+.2f} {meaning}", (x + 22, y + 1), 13, (200, 200, 200))

        # Alt özet
        y0 = h - 100
        pygame.draw.line(surf, (60, 60, 60), (16, y0), (w - 16, y0))
        m = self.meta
        n_nodes = len(self.inputs) + len(self.outputs) + self.n_total_hidden
        fit = m.get("fitness")
        lines = [
            f"Noron: {n_nodes}  ({len(self.inputs)} giris + {self.n_total_hidden} gizli + {len(self.outputs)} cikis)",
            f"Baglanti: {len(self.conns)} acik" + (f"  ({len(self.hidden)} gizli noron aktif)" if self.hidden else ""),
            f"Jenerasyon: {m.get('generation', '?')}    "
            f"Fitness: {fit:.1f}" if isinstance(fit, (int, float)) else f"Jenerasyon: {m.get('generation', '?')}",
            "N: paneli kapat",
        ]
        for i, s in enumerate(lines):
            ui.text(surf, s, (16, y0 + 10 + i * 21), 14, (220, 220, 220) if i < 3 else (140, 140, 140))
        screen.blit(surf, rect.topleft)
