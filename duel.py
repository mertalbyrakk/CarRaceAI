"""İki kaydın detaylı karşılaştırması (düello).

İki araba AYNI tohumla (aynı başlangıç sapması + aynı sensör gürültüsü dizisi) ayrı ayrı sürülür,
her karede kayıt tutulur:
  - yörünge (x, y)
  - her checkpoint geçişindeki hız
  - duvara en yakın mesafe: arabanın merkezinden 36 yöne gürültüsüz ışın atılır, en kısası alınır
Sonra aynı karşılaştırma N tohumla (varsayılan 10) tekrarlanıp ortalama farklar özetlenir.

Çıktılar: logs/duel_<A>_vs_<B>_<zaman>/
  yorunge.png, cp_hiz.png, duvar_mesafesi.png, tek_seed.csv, coklu_seed.csv, ozet.txt

Kullanım:
    python duel.py --training egitim1 --a 365 --b 545
    python duel.py --model-a models/egitim1/gen365.pkl --model-b models/x/gen100.pkl --seeds 20
"""
import csv
import os
import random
import sys
import time

import neat
import numpy as np

import model_io
import plot
from car import CAR_WIDTH, Car, load_car_config
from evaluate import (BASE_SEED, IDLE_SECONDS, LAPS, SECONDS_PER_LAP_LIMIT, STUCK_SECONDS,
                      robustness_settings)
from train import FPS, load_neat_config, net_controls

COLORS = ("#1f6fff", "#ff7a00")       # A = mavi, B = turuncu
CLEARANCE_RAYS = np.radians(np.arange(0, 360, 10))
CLEARANCE_RANGE = 200.0
HALF_W = CAR_WIDTH / 2                # merkez-duvar mesafesi bunun altına inerse yan taraf duvara değiyor


# ---------------------------------------------------------------- yükleme
class Racer:
    def __init__(self, path):
        self.path = path
        self.info = model_io.model_info(path)
        if self.info["error"]:
            raise SystemExit(f"Okunamadi: {path} ({self.info['error']})")
        d = self.info["data"]
        self.genome = d["genome"]
        self.car_cfg = d.get("car_config") or load_car_config()
        self.neat_cfg = load_neat_config(car_cfg=self.car_cfg)
        self.net = neat.nn.FeedForwardNetwork.create(self.genome, self.neat_cfg)
        g = self.info.get("generation")
        self.label = f"G{g}" if g is not None and not path.endswith("best.pkl") else os.path.basename(path)


# ---------------------------------------------------------------- simülasyon
def simulate(racer, track, seed, laps, jitter, noise):
    """Tek sürüş; her kareyi kaydeder."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    car = Car(track, config=racer.car_cfg, start_jitter=jitter, sensor_noise=noise)
    xs, ys, speeds, clear = [car.x], [car.y], [0.0], []
    cp_log = []                       # (geçiş sırası, checkpoint no, hız, zaman)
    limit = int(laps * SECONDS_PER_LAP_LIMIT * FPS)
    n = len(track.checkpoints)
    reason = None

    def clearance():
        return float(track.raycast(car.x, car.y, CLEARANCE_RAYS, CLEARANCE_RANGE, step=1.0).min())

    clear.append(clearance())
    while True:
        before = car.cps_passed
        car.update(*net_controls(racer.net, car))
        xs.append(car.x)
        ys.append(car.y)
        speeds.append(car.speed)
        clear.append(clearance())
        if car.cps_passed > before:
            cp_log.append((car.cps_passed, (car.next_cp - 1) % n, car.speed, car.frames / FPS))
        if not car.alive:
            reason = car.crash_reason or "duvar"
        elif car.laps >= laps:
            reason = "bitirdi"
        elif car.idle_frames > IDLE_SECONDS * FPS:
            reason = "hareketsiz"
        elif car.frames_since_cp > STUCK_SECONDS * FPS:
            reason = "zaman asimi"
        elif car.frames >= limit:
            reason = "sure siniri"
        if reason:
            break
    t = np.arange(len(xs)) / FPS
    return {
        "seed": seed, "reason": reason, "success": reason == "bitirdi",
        "x": np.array(xs), "y": np.array(ys), "t": t, "speed": np.array(speeds), "clear": np.array(clear),
        "cp_log": cp_log, "laps": car.laps, "lap_times": [f / FPS for f in car.lap_frames],
        "time": car.frames / FPS, "cps": car.cps_passed,
        "avg_speed": float(np.mean(speeds[1:])) if len(speeds) > 1 else 0.0,
        "min_clear": float(np.min(clear)), "avg_clear": float(np.mean(clear)),
        "min_clear_t": float(t[int(np.argmin(clear))]),
        "min_clear_xy": (xs[int(np.argmin(clear))], ys[int(np.argmin(clear))]),
    }


# ---------------------------------------------------------------- grafikler
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_trajectory(track, racers, runs, path):
    plt = _plt()
    import matplotlib.image as mpimg
    bg = mpimg.imread(track.bg_path)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(bg, extent=(0, track.width, track.height, 0), alpha=0.55)
    for rc, run, col in zip(racers, runs, COLORS):
        ax.plot(run["x"], run["y"], color=col, lw=1.6, alpha=0.9,
                label=f"{rc.label}: {run['reason']}, {run['time']:.2f} sn, {run['laps']} tur")
        ax.plot(run["x"][0], run["y"][0], "o", color=col, ms=7, mec="white")
        if not run["success"]:
            ax.plot(run["x"][-1], run["y"][-1], "X", color=col, ms=14, mec="black")
        mx, my = run["min_clear_xy"]
        ax.plot(mx, my, "s", color=col, ms=8, mec="black")
    for i, (a, b) in enumerate(track.checkpoints):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="white", lw=0.8, alpha=0.6)
        ax.text(b[0], b[1], str(i), color="white", fontsize=7)
    ax.set_xlim(0, track.width)
    ax.set_ylim(track.height, 0)
    ax.set_title(f"Yorunge (seed {runs[0]['seed']}): o = baslangic, X = kaza, kare = duvara en yakin an")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_cp_speed(racers, runs, n_cp, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for rc, run, col in zip(racers, runs, COLORS):
        if run["cp_log"]:
            k = [c[0] for c in run["cp_log"]]
            v = [c[2] for c in run["cp_log"]]
            ax.plot(k, v, "-o", color=col, ms=3.5, lw=1.5, label=f"{rc.label} (ort. {np.mean(v):.2f})")
    max_k = max((len(r["cp_log"]) for r in runs), default=0)
    for lap in range(1, max_k // n_cp + 1):
        ax.axvline(lap * n_cp + 0.5, color="gray", ls=":", lw=1)
    ticks = list(range(1, max_k + 1))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(i % n_cp) for i in ticks], fontsize=7)
    ax.set_xlabel("Gecilen checkpoint (numara; noktali cizgi = tur sonu)")
    ax.set_ylabel("Hiz (piksel/kare)")
    ax.set_title("Her checkpoint gecisindeki hiz")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_clearance(racers, runs, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for rc, run, col in zip(racers, runs, COLORS):
        ax.plot(run["t"], run["clear"], color=col, lw=1, alpha=0.85, label=f"{rc.label}")
        ax.plot(run["min_clear_t"], run["min_clear"], "v", color=col, ms=10, mec="black")
        ax.annotate(f"min {run['min_clear']:.1f} px\n({run['min_clear_t']:.2f} sn)",
                    (run["min_clear_t"], run["min_clear"]), textcoords="offset points", xytext=(6, -28),
                    color=col, fontsize=9, fontweight="bold")
        acc = 0.0
        for lt in run["lap_times"]:
            acc += lt
            ax.axvline(acc, color=col, ls=":", lw=0.9)
    ax.axhline(HALF_W, color="red", ls="--", lw=1)
    ax.text(0.2, HALF_W + 1, f"arabanin yan kenari ({HALF_W:g} px)", color="red", fontsize=8)
    ax.set_xlabel("Zaman (sn; noktali cizgi = tur sonu)")
    ax.set_ylabel("Merkezden en yakin duvara (px)")
    ax.set_title("Duvara en yakin mesafe (36 yonde gurultusuz olcum)")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- sinir ağı
def node_name(key, racer):
    if key < 0:
        angles = racer.car_cfg["sensor_angles_deg"]
        i = -key - 1
        return f"Sensor {angles[i]:+d}" if i < len(angles) else "Hiz"
    return {0: "Gaz/Fren", 1: "Direksiyon"}.get(key, f"Gizli {key}")


def network_summary(racer, top=5):
    g = racer.genome
    enabled = [(k, c.weight) for k, c in g.connections.items() if c.enabled]
    n_in = len(racer.car_cfg["sensor_angles_deg"]) + 1
    hidden = [k for k in g.nodes if k not in (0, 1)]
    strongest = sorted(enabled, key=lambda kw: -abs(kw[1]))[:top]
    return {
        "nodes": n_in + len(g.nodes), "inputs": n_in, "hidden": len(hidden), "outputs": 2,
        "enabled": len(enabled), "disabled": len(g.connections) - len(enabled),
        "top": [(f"{node_name(a, racer)} -> {node_name(b, racer)}", w) for (a, b), w in strongest],
    }


# ---------------------------------------------------------------- yardımcılar
class Tee:
    """Terminale yazılanı ozet.txt'ye de yazar."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, s=""):
        print(s)
        self.f.write(s + "\n")

    def close(self):
        self.f.close()


def result_text(run):
    if run["success"]:
        return f"bitirdi {run['time']:.2f} sn"
    return f"{run['reason']} ({run['laps']} tur, {run['cps']} CP, {run['time']:.2f} sn)"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- ana akış
def duel(path_a, path_b, track, seeds=10, laps=LAPS, first_seed=BASE_SEED):
    jitter, noise = robustness_settings()
    A, B = Racer(path_a), Racer(path_b)
    if A.label == B.label:
        A.label, B.label = A.label + "a", B.label + "b"
    racers = (A, B)
    out = os.path.join(plot.LOGS_DIR, f"duel_{A.label}_vs_{B.label}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, "ozet.txt"))
    n_cp = len(track.checkpoints)

    log(f"DUELLO: {A.label} ({A.info['file']})  vs  {B.label} ({B.info['file']})")
    log(f"Hedef {laps} tur | baslangic ±{jitter[0]:g}px ±{jitter[1]:g}derece | sensor gurultusu {noise:g}")
    if A.car_cfg.get("max_speed") != B.car_cfg.get("max_speed"):
        log(f"UYARI: farkli fizik! max hiz {A.car_cfg.get('max_speed')} vs {B.car_cfg.get('max_speed')}")

    # ---- 1) tek tohumla detaylı karşılaştırma
    seed = first_seed
    runs = [simulate(r, track, seed, laps, jitter, noise) for r in racers]
    log(f"\n=== 1) Ayni seed ({seed}) ile detayli karsilastirma ===")
    for r, run in zip(racers, runs):
        laps_s = ", ".join(f"{x:.2f}" for x in run["lap_times"]) or "-"
        log(f"  {r.label:<6} {result_text(run):<38} turlar: {laps_s}")
    plot_trajectory(track, racers, runs, os.path.join(out, "yorunge.png"))
    plot_cp_speed(racers, runs, n_cp, os.path.join(out, "cp_hiz.png"))
    plot_clearance(racers, runs, os.path.join(out, "duvar_mesafesi.png"))

    log("\n  Checkpoint hizlari (piksel/kare):")
    k = min(len(runs[0]["cp_log"]), len(runs[1]["cp_log"]))
    if k:
        va = [c[2] for c in runs[0]["cp_log"][:k]]
        vb = [c[2] for c in runs[1]["cp_log"][:k]]
        diffs = [b - a for a, b in zip(va, vb)]
        log(f"    ortak {k} checkpoint'te ort. hiz: {A.label} {np.mean(va):.2f} | {B.label} {np.mean(vb):.2f} "
            f"| fark (B-A) {np.mean(diffs):+.2f}")
        i_max = int(np.argmax(np.abs(diffs)))
        cp_no = runs[0]["cp_log"][i_max][1]
        log(f"    en buyuk fark: {i_max + 1}. gecis (CP {cp_no}): {A.label} {va[i_max]:.2f} vs "
            f"{B.label} {vb[i_max]:.2f}")
        slow_a = min(range(k), key=lambda i: va[i])
        slow_b = min(range(k), key=lambda i: vb[i])
        log(f"    en yavas gecis: {A.label} CP {runs[0]['cp_log'][slow_a][1]} ({va[slow_a]:.2f}) | "
            f"{B.label} CP {runs[1]['cp_log'][slow_b][1]} ({vb[slow_b]:.2f})")

    log("\n  Duvara en yakin mesafe (arabanin merkezinden; yan kenar = "
        f"{HALF_W:g} px, bunun alti = temas):")
    for r, run in zip(racers, runs):
        log(f"    {r.label:<6} en kucuk {run['min_clear']:.1f} px ({run['min_clear_t']:.2f}. sn) | "
            f"ortalama {run['avg_clear']:.1f} px | {HALF_W + 5:g} px'in altinda gecen sure "
            f"{np.sum(run['clear'] < HALF_W + 5) / FPS:.2f} sn")

    with open(os.path.join(out, "tek_seed.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["araba", "gecis_sirasi", "checkpoint", "hiz", "zaman_sn"])
        for r, run in zip(racers, runs):
            for c in run["cp_log"]:
                w.writerow([r.label, c[0], c[1], f"{c[2]:.3f}", f"{c[3]:.3f}"])

    # ---- 2) sinir ağları
    log("\n=== 2) Sinir aglari ===")
    nets = [network_summary(r) for r in racers]
    log(f"  {'':<26}{A.label:>12}{B.label:>12}")
    for key, name in (("nodes", "Noron (toplam)"), ("hidden", "  gizli noron"), ("enabled", "Acik baglanti"),
                      ("disabled", "Kapali baglanti")):
        log(f"  {name:<26}{nets[0][key]:>12}{nets[1][key]:>12}")
    for r, nsum in zip(racers, nets):
        log(f"\n  {r.label}: en guclu 5 baglanti")
        log(f"    {'#':<3}{'Baglanti':<36}{'Agirlik':>9}")
        for i, (name, wgt) in enumerate(nsum["top"], 1):
            log(f"    {i:<3}{name:<36}{wgt:>+9.3f}")

    # ---- 3) çok tohumlu tekrar
    log(f"\n=== 3) {seeds} farkli seed ile tekrar (seed {first_seed}..{first_seed + seeds - 1}) ===")
    log(f"  {'seed':<10}{A.label + ' sonuc':<32}{B.label + ' sonuc':<32}{'min duvar A/B':>16}{'ort hiz A/B':>14}")
    rows = []
    for s in range(first_seed, first_seed + seeds):
        ra, rb = (simulate(r, track, s, laps, jitter, noise) for r in racers)
        rows.append((s, ra, rb))
        log(f"  {s:<10}{result_text(ra):<32}{result_text(rb):<32}"
            f"{ra['min_clear']:>7.1f} /{rb['min_clear']:>6.1f}{ra['avg_speed']:>7.2f} /{rb['avg_speed']:>5.2f}")

    with open(os.path.join(out, "coklu_seed.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "araba", "sonuc", "bitirdi", "sure_sn", "tur", "gecilen_cp", "tur_sureleri",
                    "ort_hiz", "min_duvar_px", "ort_duvar_px"])
        for s, ra, rb in rows:
            for r, run in ((A, ra), (B, rb)):
                w.writerow([s, r.label, run["reason"], int(run["success"]), f"{run['time']:.3f}", run["laps"],
                            run["cps"], " ".join(f"{x:.3f}" for x in run["lap_times"]),
                            f"{run['avg_speed']:.3f}", f"{run['min_clear']:.2f}", f"{run['avg_clear']:.2f}"])

    # ---- 4) ortalama farklar
    both = [(ra, rb) for _, ra, rb in rows if ra["success"] and rb["success"]]
    succ_a = sum(ra["success"] for _, ra, _ in rows)
    succ_b = sum(rb["success"] for _, _, rb in rows)
    log(f"\n=== Ozet ({seeds} seed; fark = {B.label} - {A.label}) ===")
    log(f"  Basari:               {A.label} {succ_a}/{seeds}   {B.label} {succ_b}/{seeds}")

    def line(name, va, vb, unit, better_low):
        if va is None or vb is None:
            log(f"  {name:<22}-")
            return
        d = vb - va
        who = (B.label if (d < 0) == better_low else A.label) if abs(d) > 1e-9 else "esit"
        log(f"  {name:<22}{A.label} {va:7.2f}   {B.label} {vb:7.2f}   fark {d:+6.2f} {unit}  -> daha iyi: {who}")

    if both:
        line("Bitirme suresi*", mean([a["time"] for a, _ in both]), mean([b["time"] for _, b in both]), "sn", True)
        line("Ort. tur suresi*", mean([np.mean(a["lap_times"]) for a, _ in both]),
             mean([np.mean(b["lap_times"]) for _, b in both]), "sn", True)
        faster_b = sum(b["time"] < a["time"] for a, b in both)
        log(f"  {'Kim once bitirdi*':<22}{B.label} {faster_b} kez, {A.label} {len(both) - faster_b} kez")
    line("Ort. hiz", mean([ra["avg_speed"] for _, ra, _ in rows]), mean([rb["avg_speed"] for _, _, rb in rows]),
         "px/kare", False)
    line("Min. duvar mesafesi", mean([ra["min_clear"] for _, ra, _ in rows]),
         mean([rb["min_clear"] for _, _, rb in rows]), "px", False)
    line("Ort. duvar mesafesi", mean([ra["avg_clear"] for _, ra, _ in rows]),
         mean([rb["avg_clear"] for _, _, rb in rows]), "px", False)
    worst_a = min(ra["min_clear"] for _, ra, _ in rows)
    worst_b = min(rb["min_clear"] for _, _, rb in rows)
    log(f"  {'En riskli an':<22}{A.label} {worst_a:.1f} px   {B.label} {worst_b:.1f} px  (tum seed'lerde en kucuk)")
    if both:
        log(f"  * sadece ikisinin de bitirdigi {len(both)} seed uzerinden")
    log(f"\nCiktilar: {os.path.relpath(out)}  (yorunge.png, cp_hiz.png, duvar_mesafesi.png, "
        f"tek_seed.csv, coklu_seed.csv, ozet.txt)")
    log.close()
    return out


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="Iki kaydi ayni seed ile detayli karsilastir")
    ap.add_argument("--track", default="track1")
    ap.add_argument("--training", default=None, help="egitim adi (models/<ad>/)")
    ap.add_argument("--a", type=int, help="--training ile: A jenerasyonu")
    ap.add_argument("--b", type=int, help="--training ile: B jenerasyonu")
    ap.add_argument("--model-a", default=None)
    ap.add_argument("--model-b", default=None)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--laps", type=int, default=LAPS)
    ap.add_argument("--seed", type=int, default=BASE_SEED, help="ilk seed (detayli karsilastirma bununla)")
    a = ap.parse_args()

    pa, pb = a.model_a, a.model_b
    if a.training:
        pa = pa or model_io.generation_path(a.training, a.a)
        pb = pb or model_io.generation_path(a.training, a.b)
    if not (pa and pb):
        ap.error("--model-a/--model-b veya --training ile --a/--b ver")
    for p in (pa, pb):
        if not os.path.isfile(p):
            sys.exit(f"Kayit yok: {p}")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    duel(pa, pb, Track(a.track), a.seeds, a.laps, a.seed)
    pygame.quit()
