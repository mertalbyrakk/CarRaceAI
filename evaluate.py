"""Değerlendirme modu: seçilen kayıtları rastgele başlangıç + sensör gürültüsü AÇIK halde,
çizim yapmadan N kez (varsayılan 100) sürdürür ve sağlamlığını ölçer.

Adil karşılaştırma: deneme i, her kayıt için AYNI rastgele tohumla (seed) başlar; yani
bütün kayıtlar aynı 100 başlangıç konumu/açısı ve aynı gürültü dizisiyle sınanır.

Ölçülenler (her kayıt için):
  Basari      : hedef turu (varsayılan 3) kazasız bitiren denemelerin yüzdesi
  Ort. tur    : bütün denemelerde tamamlanan TÜM turların ortalama süresi
  En iyi tur  : tamamlanan en hızlı tur
  Ort. bitirme: başarılı denemelerin toplam süresi ortalaması
  Elenme      : başarısız denemelerin sebepleri (duvar / zaman aşımı / hareketsiz)

Kullanım:
    python main.py --mode evaluate                           # menüden seç
    python evaluate.py --training egitim1 --gens 100 300 500 # pencere açmadan
    python evaluate.py --training egitim1 egitim2 --gens 100 200 300   # iki eğitimi karşılaştır
    python evaluate.py --models models/egitim1/best.pkl --trials 200
    python evaluate.py --track track1 track2 --training egitim2 --gens 100 335 --best   # pistler arasi
"""
import csv
import os
import random
import re
import time
from collections import Counter

import neat
import numpy as np
import pygame

import model_io
import plot
import ui
from car import Car, load_car_config
from train import FPS, load_fitness_config, load_neat_config, net_controls

TRIALS = 100
LAPS = 3
BASE_SEED = 20261214        # deneme i'nin tohumu = BASE_SEED + i (bütün kayıtlar için aynı)
IDLE_SECONDS = 3
STUCK_SECONDS = 10          # bu kadar yeni checkpoint geçemezse "zaman asimi"
SECONDS_PER_LAP_LIMIT = 60  # güvenlik sınırı: tur başına en fazla bu kadar simülasyon saniyesi
MAX_SELECT = 16
# Eğitim renkleri: tablo ve grafikte her eğitim kendi rengiyle gösterilir (sırayla atanır)
RUN_COLORS = ["#1f6fff", "#ff7a00", "#2a9d55", "#c2185b", "#7b52c7", "#00897b", "#8d6e63", "#546e7a"]


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- ayarlar
def robustness_settings():
    """Sapma ve gürültü miktarlarını fitness_config.json'dan alır; bu modda HER ZAMAN açıktır."""
    f = load_fitness_config()
    jitter = (float(f.get("start_jitter_px", 10)), float(f.get("start_jitter_deg", 5)))
    noise = float(f.get("sensor_noise", 0.02))
    return jitter, noise


# ---------------------------------------------------------------- simülasyon
def run_trial(net, track, car_cfg, laps, jitter, noise, seed):
    """Tek deneme. Dönüş: sonuç sözlüğü."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    car = Car(track, config=car_cfg, start_jitter=jitter, sensor_noise=noise)
    limit = int(laps * SECONDS_PER_LAP_LIMIT * FPS)
    reason = None
    while True:
        car.update(*net_controls(net, car))
        if not car.alive:
            reason = car.crash_reason or "duvar"
            break
        if car.laps >= laps:
            reason = "bitirdi"
            break
        if car.idle_frames > IDLE_SECONDS * FPS:
            reason = "hareketsiz"
            break
        if car.frames_since_cp > STUCK_SECONDS * FPS:
            reason = "zaman asimi"
            break
        if car.frames >= limit:
            reason = "sure siniri"
            break
    return {
        "success": reason == "bitirdi",
        "reason": reason,
        "laps": car.laps,
        "lap_times": [n / FPS for n in car.lap_frames],
        "time": car.frames / FPS,
        "cps": car.cps_passed,
    }


def evaluate_model(info, track, trials, laps, jitter, noise, on_trial=None):
    """Bir kaydı `trials` kez dener. on_trial(i, sonuç) her denemeden sonra çağrılır."""
    d = info["data"]
    car_cfg = d.get("car_config") or load_car_config()
    net = neat.nn.FeedForwardNetwork.create(d["genome"], load_neat_config(car_cfg=car_cfg))
    runs = []
    for i in range(trials):
        r = run_trial(net, track, car_cfg, laps, jitter, noise, BASE_SEED + i)
        runs.append(r)
        if on_trial:
            on_trial(i, r)
    ok = [r for r in runs if r["success"]]
    all_laps = [t for r in runs for t in r["lap_times"]]
    return {
        "info": info,
        "track": track.name,
        "n_cps": len(track.checkpoints),
        "max_speed": car_cfg.get("max_speed"),
        "trials": trials,
        "laps": laps,
        "n_success": len(ok),
        "success_rate": 100.0 * len(ok) / trials,
        "avg_lap": sum(all_laps) / len(all_laps) if all_laps else None,
        "best_lap": min(all_laps) if all_laps else None,
        "n_laps": len(all_laps),
        "avg_finish": sum(r["time"] for r in ok) / len(ok) if ok else None,
        "avg_cps": sum(r["cps"] for r in runs) / trials,
        "reasons": Counter(r["reason"] for r in runs if not r["success"]),
        "ci": wilson_ci(len(ok), trials),
    }


def wilson_ci(k, n, z=1.96):
    """Başarı oranı için %95 Wilson güven aralığı (yüzde olarak). Küçük n ve 0/100% uçlarında da
    düzgün çalışır. Örn. 100 denemede 95 başarı → yaklaşık %88,8 - %97,8."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return 100 * max(0.0, center - half), 100 * min(1.0, center + half)


def run_colors(results):
    """Eğitim adı → renk (sonuçlarda görünme sırasına göre)."""
    out = {}
    for r in results:
        out.setdefault(r["info"]["run"], RUN_COLORS[len(out) % len(RUN_COLORS)])
    return out


def label_of(info):
    g = info.get("generation")
    if info["file"].endswith("best_validated.pkl"):
        return f"bestV(G{g})"
    return "best" if info["file"].endswith("best.pkl") else (f"G{g}" if g is not None else info["file"])


# ---------------------------------------------------------------- çıktılar
def fmt(v, suffix=""):
    return "-" if v is None else f"{v:.2f}{suffix}"


def num(v):
    """CSV için: boşsa boş hücre."""
    return "" if v is None else f"{v:.3f}"


def reasons_text(c):
    return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "-"


def print_table(results, jitter, noise):
    if not results:
        return
    r0 = results[0]
    print(f"\nDegerlendirme: {r0['trials']} deneme/kayit, hedef {r0['laps']} tur, "
          f"baslangic ±{jitter[0]:g}px ±{jitter[1]:g}derece, sensor gurultusu {noise:g}")
    head = (f"{'Kayit':<26}{'Egitim':<10}{'Jen':>5}{'Basari':>9}{'%95 guven ar.':>16}{'Ort.tur':>9}{'En iyi':>8}"
            f"{'Ort.bitis':>10}{'Ort.CP':>8}  Elenme")
    print(head)
    print("-" * (len(head) + 20))
    for r in results:
        i = r["info"]
        lo, hi = r["ci"]
        print(f"{i['file']:<26}{str(i['run']):<10}{str(i.get('generation', '?')):>5}"
              f"{r['success_rate']:>8.1f}%{f'{lo:.1f}-{hi:.1f}%':>16}{fmt(r['avg_lap']):>9}{fmt(r['best_lap']):>8}"
              f"{fmt(r['avg_finish']):>10}{r['avg_cps']:>8.1f}  {reasons_text(r['reasons'])}")
    print("(sureler saniye; Basari = hedef turu kazasiz bitirme yuzdesi; guven araligi = %95 Wilson)")
    # Eğitim bazında özet (aynı seed seti → doğrudan karşılaştırılabilir)
    runs = {}
    for r in results:
        runs.setdefault(r["info"]["run"], []).append(r)
    if len(runs) > 1:
        print("Egitim bazinda (secilen kayitlarin toplami):")
        for run, rs in runs.items():
            k = sum(r["n_success"] for r in rs)
            n = sum(r["trials"] for r in rs)
            lo, hi = wilson_ci(k, n)
            laps = [r["avg_lap"] for r in rs if r["avg_lap"] is not None]
            print(f"  {run:<12} {len(rs)} kayit  basari %{100 * k / n:.1f} ({k}/{n}, %95 GA {lo:.1f}-{hi:.1f})"
                  + (f"  ort. tur {sum(laps) / len(laps):.2f} sn" if laps else ""))


def save_csv(results, jitter, noise, stamp):
    os.makedirs(plot.LOGS_DIR, exist_ok=True)
    path = os.path.join(plot.LOGS_DIR, f"evaluate_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dosya", "egitim", "jenerasyon", "kayitli_fitness", "max_hiz", "deneme", "hedef_tur",
                    "basarili", "basari_yuzde", "ga95_alt", "ga95_ust", "ort_tur_sn", "en_iyi_tur_sn", "tamamlanan_tur",
                    "ort_bitirme_sn", "ort_gecilen_cp", "elenme_duvar", "elenme_zaman_asimi",
                    "elenme_hareketsiz", "elenme_sure_siniri", "baslangic_px", "baslangic_derece",
                    "sensor_gurultusu", "tohum"])
        for r in results:
            i = r["info"]
            c = r["reasons"]
            w.writerow([i["file"], i["run"], i.get("generation"),
                        f"{i['fitness']:.3f}" if isinstance(i.get("fitness"), (int, float)) else "",
                        r["max_speed"], r["trials"], r["laps"], r["n_success"], f"{r['success_rate']:.1f}",
                        f"{r['ci'][0]:.1f}", f"{r['ci'][1]:.1f}",
                        num(r["avg_lap"]), num(r["best_lap"]), r["n_laps"],
                        num(r["avg_finish"]), f"{r['avg_cps']:.2f}",
                        c.get("duvar", 0), c.get("zaman asimi", 0), c.get("hareketsiz", 0),
                        c.get("sure siniri", 0), jitter[0], jitter[1], noise, BASE_SEED])
    return path


def save_chart(results, stamp):
    """Çubuk grafik: üstte başarı oranı, altta ortalama ve en iyi tur süresi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.patches import Patch

    colors = run_colors(results)
    cols = [colors[r["info"]["run"]] for r in results]
    labels = [f"{label_of(r['info'])}\n{r['info']['run']}" for r in results]
    x = np.arange(len(results))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(7, 1.3 * len(results) + 3), 7.5), sharex=True)

    rates = [r["success_rate"] for r in results]
    err = np.clip([[r["success_rate"] - r["ci"][0] for r in results],
                   [r["ci"][1] - r["success_rate"] for r in results]], 0, None)
    bars = ax1.bar(x, rates, color=cols, width=0.6, yerr=err, capsize=5, ecolor="#333333",
                   error_kw={"elinewidth": 1.2})
    for b, r in zip(bars, results):
        ax1.text(b.get_x() + b.get_width() / 2, r["ci"][1] + 1.5,
                 f"%{r['success_rate']:.0f}\n({r['n_success']}/{r['trials']})", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, 122)
    ax1.legend(handles=[Patch(color=c, label=n) for n, c in colors.items()]
               + [Patch(facecolor="none", edgecolor="none", label="cizgi = %95 guven araligi")],
               loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax1.set_ylabel("Basari orani (%)")
    r0 = results[0]
    ax1.set_title(f"Degerlendirme: {r0['trials']} deneme/kayit, {r0['laps']} tur, rastgele baslangic + sensor gurultusu")
    ax1.grid(axis="y", alpha=0.3)

    w = 0.36
    avg = [r["avg_lap"] or 0 for r in results]
    best = [r["best_lap"] or 0 for r in results]
    b1 = ax2.bar(x - w / 2, avg, w, color=cols, label="Ortalama tur (dolu)")
    b2 = ax2.bar(x + w / 2, best, w, color="white", edgecolor=cols, hatch="///", linewidth=1.2,
                 label="En iyi tur (taranmis)")
    for bars_, vals in ((b1, [r["avg_lap"] for r in results]), (b2, [r["best_lap"] for r in results])):
        for b, v in zip(bars_, vals):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, "-" if v is None else f"{v:.2f}",
                     ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("Tur suresi (sn)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.legend(loc="upper center", ncol=2)
    ax2.grid(axis="y", alpha=0.3)
    top = max(avg + best + [1])
    ax2.set_ylim(0, top * 1.35)

    fig.tight_layout()
    path = os.path.join(plot.LOGS_DIR, f"evaluate_{stamp}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def evaluate_all(infos, track, trials=TRIALS, laps=LAPS, on_trial=None):
    """Hepsini çalıştırır, tablo/CSV/grafik üretir. Dönüş: (sonuçlar, csv yolu, png yolu)."""
    jitter, noise = robustness_settings()
    results = []
    for k, info in enumerate(infos):
        cb = (lambda i, r, k=k: on_trial(k, i, r)) if on_trial else None
        t0 = time.perf_counter()
        results.append(evaluate_model(info, track, trials, laps, jitter, noise, cb))
        r = results[-1]
        print(f"  {info['file']}: %{r['success_rate']:.0f} basari ({time.perf_counter() - t0:.1f} sn)")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    print_table(results, jitter, noise)
    csv_path = save_csv(results, jitter, noise, stamp)
    png_path = save_chart(results, stamp)
    print(f"CSV: {os.path.relpath(csv_path)}  |  Grafik: {os.path.relpath(png_path)}")
    return results, csv_path, png_path


# ---------------------------------------------------------------- pistler arası (genelleme)
TRACK_COLORS = ["#4a6fa5", "#e07b39", "#3f9e5a", "#9b59b6", "#c0392b", "#16a085"]


def evaluate_tracks(infos, tracks, trials=TRIALS, laps=LAPS, on_trial=None):
    """Her kaydı her pistte AYNI tohumlarla dener (eğitim yok, sadece sürüş).
    Tek pist verilirse normal değerlendirmeyle aynıdır.
    Dönüş: ({pist adı: [sonuçlar]}, csv yolu, png yolu)."""
    if len(tracks) == 1:
        results, csv_path, png_path = evaluate_all(infos, tracks[0], trials, laps, on_trial)
        return {tracks[0].name: results}, csv_path, png_path
    jitter, noise = robustness_settings()
    by_track, k = {}, 0
    for t in tracks:
        rs = []
        for info in infos:
            cb = (lambda i, r, k=k: on_trial(k, i, r)) if on_trial else None
            t0 = time.perf_counter()
            rs.append(evaluate_model(info, t, trials, laps, jitter, noise, cb))
            print(f"  [{t.name}] {info['file']}: %{rs[-1]['success_rate']:.0f} basari "
                  f"({time.perf_counter() - t0:.1f} sn)")
            k += 1
        by_track[t.name] = rs
    stamp = time.strftime("%Y%m%d_%H%M%S")
    print_cross_table(by_track, jitter, noise)
    csv_path = save_cross_csv(by_track, jitter, noise, stamp)
    png_path = save_cross_chart(by_track, stamp)
    print(f"CSV: {os.path.relpath(csv_path)}  |  Grafik: {os.path.relpath(png_path)}")
    return by_track, csv_path, png_path


def trained_on(info):
    """Kaydın eğitildiği pist (meta'dan)."""
    return info["data"].get("track") or "?"


def cross_rows(by_track):
    """Her satır = bir kayıt, içinde pist sırasıyla sonuçları."""
    return [list(rs) for rs in zip(*by_track.values())]


def progress_pct(r):
    """Ortalama geçilen checkpoint, hedef turların toplam checkpoint sayısına oranla (%)."""
    return min(100.0, 100.0 * r["avg_cps"] / (r["laps"] * r["n_cps"])) if r.get("n_cps") else 0.0


def success_cell(r):
    lo, hi = r["ci"]
    return f"%{r['success_rate']:.0f} ({lo:.0f}-{hi:.0f})"


def print_cross_table(by_track, jitter, noise):
    names = list(by_track)
    rows = cross_rows(by_track)
    r0 = rows[0][0]
    print(f"\nPistler arasi degerlendirme (yan yana): {r0['trials']} deneme/kayit/pist, hedef {r0['laps']} tur, "
          f"baslangic ±{jitter[0]:g}px ±{jitter[1]:g}derece, sensor gurultusu {noise:g}")
    head = f"{'Kayit':<26}{'Egitildigi':<11}"
    for n in names:
        head += f"| {n + ' basari (%95 GA)':<24}{'Ort.CP':>7}{'Ort.tur':>8}{'En iyi':>8} "
    print(head)
    print("-" * len(head))
    for rs in rows:
        i = rs[0]["info"]
        line = f"{i['file']:<26}{trained_on(i):<11}"
        for r in rs:
            line += f"| {success_cell(r):<24}{r['avg_cps']:>7.1f}{fmt(r['avg_lap']):>8}{fmt(r['best_lap']):>8} "
        print(line)
    print("(Egitildigi = kaydin egitildigi pist; digerlerini hic gormedi. Sureler saniye; "
          "farkli pistlerin tur sureleri pist uzunlugu farkli oldugu icin dogrudan kiyaslanmaz.)")
    print("Pist bazinda toplam:")
    for n, rs in by_track.items():
        k = sum(r["n_success"] for r in rs)
        tot = sum(r["trials"] for r in rs)
        lo, hi = wilson_ci(k, tot)
        reasons = Counter()
        for r in rs:
            reasons.update(r["reasons"])
        print(f"  {n:<10} basari %{100 * k / tot:.1f} ({k}/{tot}, %95 GA {lo:.1f}-{hi:.1f})   "
              f"elenme: {reasons_text(reasons)}")


def save_cross_csv(by_track, jitter, noise, stamp):
    """Uzun format: her satır bir (pist, kayıt) çifti."""
    os.makedirs(plot.LOGS_DIR, exist_ok=True)
    path = os.path.join(plot.LOGS_DIR, f"evaluate_pistler_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pist", "egitildigi_pist", "dosya", "egitim", "jenerasyon", "deneme", "hedef_tur",
                    "basarili", "basari_yuzde", "ga95_alt", "ga95_ust", "ort_tur_sn", "en_iyi_tur_sn",
                    "tamamlanan_tur", "ort_bitirme_sn", "ort_gecilen_cp", "elenme_duvar", "elenme_zaman_asimi",
                    "elenme_hareketsiz", "elenme_sure_siniri", "baslangic_px", "baslangic_derece",
                    "sensor_gurultusu", "tohum"])
        for name, rs in by_track.items():
            for r in rs:
                i, c = r["info"], r["reasons"]
                w.writerow([name, trained_on(i), i["file"], i["run"], i.get("generation"), r["trials"], r["laps"],
                            r["n_success"], f"{r['success_rate']:.1f}", f"{r['ci'][0]:.1f}", f"{r['ci'][1]:.1f}",
                            num(r["avg_lap"]), num(r["best_lap"]), r["n_laps"], num(r["avg_finish"]),
                            f"{r['avg_cps']:.2f}", c.get("duvar", 0), c.get("zaman asimi", 0),
                            c.get("hareketsiz", 0), c.get("sure siniri", 0), jitter[0], jitter[1], noise, BASE_SEED])
    return path


def save_cross_chart(by_track, stamp):
    """Yan yana çubuklar: her kayıt için pist başına bir çubuk (pist rengi).
    Üstte başarı oranı (+%95 GA), altta ortalama checkpoint (ilerleme) ve ortalama tur."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(by_track)
    rows = cross_rows(by_track)
    tcol = {n: TRACK_COLORS[j % len(TRACK_COLORS)] for j, n in enumerate(names)}
    labels = [f"{label_of(rs[0]['info'])}\n{rs[0]['info']['run']}" for rs in rows]
    x = np.arange(len(rows))
    w = 0.8 / len(names)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(8, 1.6 * len(rows) + 3), 8), sharex=True)
    for j, n in enumerate(names):
        rs = by_track[n]
        off = x - 0.4 + w * (j + 0.5)
        rates = [r["success_rate"] for r in rs]
        err = np.clip([[r["success_rate"] - r["ci"][0] for r in rs], [r["ci"][1] - r["success_rate"] for r in rs]],
                      0, None)            # kayan nokta: %0/%100 uçlarında minicik negatif olabilir
        ax1.bar(off, rates, w * 0.92, color=tcol[n], yerr=err, capsize=3, ecolor="#333333",
                label=f"{n}" + (" (egitildigi pist)" if any(trained_on(r["info"]) == n for r in rs) else ""))
        for xx, r in zip(off, rs):
            ax1.text(xx, r["ci"][1] + 1.5, f"%{r['success_rate']:.0f}", ha="center", va="bottom", fontsize=8)
        prog = [progress_pct(r) for r in rs]
        b = ax2.bar(off, prog, w * 0.92, color=tcol[n])
        for bb, r in zip(b, rs):
            ax2.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1,
                     f"{r['avg_cps']:.1f} CP", ha="center", va="bottom", fontsize=8)
    r0 = rows[0][0]
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Basari orani (%)")
    ax1.set_title(f"Pistler arasi genelleme: {r0['trials']} deneme/kayit/pist, {r0['laps']} tur "
                  f"(cizgi = %95 guven araligi)")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    ax2.set_ylabel("Ortalama ilerleme (%)")
    ax2.set_title(f"Kaza/eleme oncesi ortalama ilerleme: gecilen checkpoint / {r0['laps']} turun toplam checkpoint'i "
                  f"(pistler arasi kiyaslanabilir)", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_ylim(0, 118)
    fig.tight_layout()
    path = os.path.join(plot.LOGS_DIR, f"evaluate_pistler_{stamp}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- pencere
def choose_tracks(screen, current):
    """Değerlendirilecek pist(ler)i seçtirir. Dönüş: pist adları listesi | 'menu' | 'quit'."""
    from track import list_tracks

    names = list_tracks()
    chosen = {current} if current in names else {names[0]}
    cur = names.index(current) if current in names else 0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_ESCAPE:
                return "menu"
            if e.key == pygame.K_UP:
                cur = (cur - 1) % len(names)
            elif e.key == pygame.K_DOWN:
                cur = (cur + 1) % len(names)
            elif e.key == pygame.K_SPACE:
                chosen ^= {names[cur]}
            elif e.key == pygame.K_a:
                chosen = set(names) if len(chosen) < len(names) else {names[cur]}
            elif e.key == pygame.K_RETURN and chosen:
                return [n for n in names if n in chosen]
        screen.fill((18, 20, 24))
        ui.text(screen, "Degerlendirme: pist sec", (30, 24), 26, (255, 220, 0), True)
        ui.text(screen, "Yukari/Asagi: gez   Bosluk: sec/birak   A: hepsi   Enter: devam   ESC: menu",
                (30, 64), 14, (170, 170, 170))
        ui.text(screen, "Birden fazla pist secersen sonuclar pist pist yan yana gosterilir (genelleme testi).",
                (30, 86), 14, (170, 170, 170))
        for j, n in enumerate(names):
            y = 130 + j * 34
            mark = "[x]" if n in chosen else "[ ]"
            col = (255, 255, 255) if j == cur else (180, 180, 180)
            ui.text(screen, f"{'>' if j == cur else ' '} {mark} {n}", (40, y), 20, col, j == cur)
        pygame.display.flip()
        clock.tick(30)


def cross_results_screen(screen, by_track, png_path, csv_path):
    """Pistler arası sonuç ekranı: her kayıt bir satır, her pist yan yana sütunlar."""
    W, H = screen.get_size()
    rows = cross_rows(by_track)
    names = list(by_track)
    chart = None
    try:
        img = pygame.image.load(png_path)
        scale = min((W - 40) / img.get_width(), (H - 150 - 26 * len(rows)) / img.get_height(), 1.0)
        if scale > 0.2:
            chart = pygame.transform.smoothscale(img, (int(img.get_width() * scale), int(img.get_height() * scale)))
    except (pygame.error, FileNotFoundError):
        pass
    col_w = max(150, (W - 330) // max(1, len(names)))
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                return "select"
        screen.fill((18, 20, 24))
        ui.text(screen, "Pistler arasi sonuclar (basari, %95 GA | ort. gecilen CP | ort. tur)", (24, 14), 22, (255, 220, 0), True)
        ui.text(screen, "Kayit", (24, 52), 14, (150, 150, 150), True)
        ui.text(screen, "Egitildigi", (230, 52), 14, (150, 150, 150), True)
        for j, n in enumerate(names):
            c = TRACK_COLORS[j % len(TRACK_COLORS)]
            ui.text(screen, n, (330 + j * col_w, 52), 14, tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)), True)
        for k, rs in enumerate(rows):
            y = 76 + k * 24
            i = rs[0]["info"]
            ui.text(screen, i["file"], (24, y), 14, (230, 230, 230))
            ui.text(screen, trained_on(i), (230, y), 14, (170, 170, 170))
            for j, r in enumerate(rs):
                sr = r["success_rate"]
                col = (120, 220, 120) if sr >= 80 else ((255, 200, 80) if sr >= 40 else (240, 110, 110))
                ui.text(screen, f"{success_cell(r)} | {r['avg_cps']:.1f} CP | {fmt(r['avg_lap'], ' sn')}",
                        (330 + j * col_w, y), 14, col)
        if chart:
            screen.blit(chart, chart.get_rect(midtop=(W // 2, 90 + 24 * len(rows))))
        ui.text(screen, f"CSV: logs/{os.path.basename(csv_path)}   Grafik: logs/{os.path.basename(png_path)}",
                (24, H - 28), 13, (160, 160, 160))
        ui.text(screen, "Enter/ESC: secime don", (W - 24, H - 28), 13, (160, 160, 160), anchor="topright")
        pygame.display.flip()
        clock.tick(30)


def progress_screen(screen, labels, trials):
    """Her denemeden sonra çağrılan ilerleme çizicisi (ESC iptal eder). labels: satır adları."""
    state = {"last": 0.0, "succ": [0] * len(labels)}
    row_h = max(22, min(46, (screen.get_height() - 130) // max(1, len(labels))))

    def on_trial(k, i, r):
        state["succ"][k] += r["success"]
        now = time.perf_counter()
        if now - state["last"] < 0.05 and i < trials - 1:
            return
        state["last"] = now
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                raise Cancelled
        screen.fill((18, 20, 24))
        ui.text(screen, "Degerlendiriliyor (cizimsiz)...", (30, 24), 26, (255, 220, 0), True)
        ui.text(screen, f"{trials} deneme/kayit, rastgele baslangic + sensor gurultusu acik | ESC: iptal",
                (30, 62), 14, (170, 170, 170))
        for j, label in enumerate(labels):
            y = 110 + j * row_h
            done = trials if j < k else (i + 1 if j == k else 0)
            ui.text(screen, label, (30, y), 16, (255, 255, 255) if j == k else (170, 170, 170))
            bar = pygame.Rect(330, y + 2, 500, 18)
            pygame.draw.rect(screen, (50, 54, 62), bar, border_radius=4)
            if done:
                pygame.draw.rect(screen, (46, 160, 90), (bar.x, bar.y, int(bar.w * done / trials), bar.h),
                                 border_radius=4)
            ui.text(screen, f"{done}/{trials}   basarili: {state['succ'][j]}", (850, y), 15, (220, 220, 220))
        pygame.display.flip()

    return on_trial


def results_screen(screen, results, png_path, csv_path):
    """Tablo + çubuk grafik. Dönüş: 'select' veya 'quit'."""
    W, H = screen.get_size()
    chart = None
    try:
        img = pygame.image.load(png_path)
        scale = min((W - 40) / img.get_width(), (H - 150 - 34 * len(results)) / img.get_height(), 1.0)
        if scale > 0.2:
            chart = pygame.transform.smoothscale(img, (int(img.get_width() * scale), int(img.get_height() * scale)))
    except (pygame.error, FileNotFoundError):
        pass
    clock = pygame.time.Clock()
    colors = run_colors(results)
    cols = [(24, "Kayit"), (290, "Egitim"), (420, "Basari (%95 GA)"), (580, "Ort. tur"), (670, "En iyi"),
            (750, "Ort. bitis"), (850, "Elenme sebepleri")]
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return "quit"
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_RETURN):
                return "select"
        screen.fill((18, 20, 24))
        ui.text(screen, "Degerlendirme sonuclari", (24, 14), 24, (255, 220, 0), True)
        for x, h in cols:
            ui.text(screen, h, (x, 52), 14, (150, 150, 150), True)
        for k, r in enumerate(results):
            y = 76 + k * 26
            i = r["info"]
            col = (120, 220, 120) if r["success_rate"] >= 80 else ((255, 200, 80) if r["success_rate"] >= 40
                                                                    else (240, 110, 110))
            vals = [i["file"], i["run"], f"%{r['success_rate']:.0f} ({r['n_success']}/{r['trials']})",
                    fmt(r["avg_lap"], " sn"), fmt(r["best_lap"], " sn"), fmt(r["avg_finish"], " sn"),
                    reasons_text(r["reasons"])]
            lo, hi = r["ci"]
            vals[2] = f"%{r['success_rate']:.0f} ({lo:.0f}-{hi:.0f})"
            rc = tuple(int(colors[i["run"]][j:j + 2], 16) for j in (1, 3, 5))
            for (x, _), v in zip(cols, vals):
                c = col if x == 420 else (rc if x in (24, 290) else (230, 230, 230))
                ui.text(screen, v, (x, y), 14, c)
        if chart:
            screen.blit(chart, chart.get_rect(midtop=(W // 2, 90 + 26 * len(results))))
        ui.text(screen, f"CSV: logs/{os.path.basename(csv_path)}   Grafik: logs/{os.path.basename(png_path)}",
                (24, H - 28), 13, (160, 160, 160))
        ui.text(screen, "Enter/ESC: secime don", (W - 24, H - 28), 13, (160, 160, 160), anchor="topright")
        pygame.display.flip()
        clock.tick(30)


def run_evaluate(track, trials=TRIALS, laps=LAPS):
    """main.py menüsünden çağrılır. Dönüş: 'menu' veya 'quit'."""
    from compare import PANEL_W, choose_models

    from track import Track

    screen = ui.open_window(track, f"Degerlendir - {track.name}", extra_width=PANEL_W)
    while True:
        names = choose_tracks(screen, track.name)
        if names in ("menu", "quit"):
            return names
        tracks = [track if n == track.name else Track(n) for n in names]
        chosen = choose_models(screen, tracks[0], laps, min_n=1, max_n=MAX_SELECT,
                               title=f"Degerlendirme ({', '.join(names)}): kayitlari sec",
                               start_text="degerlendir", extra_info=f"    Deneme: {trials} / kayit / pist")
        if chosen == "quit":
            return chosen
        if chosen == "menu":
            continue                      # pist seçimine geri dön
        infos, laps = chosen
        labels = [f"[{t.name}] {i['file']}" if len(tracks) > 1 else i["file"] for t in tracks for i in infos]
        try:
            by_track, csv_path, png_path = evaluate_tracks(infos, tracks, trials, laps,
                                                           progress_screen(screen, labels, trials))
        except Cancelled:
            print("Degerlendirme iptal edildi.")
            continue
        if len(tracks) == 1:
            res = results_screen(screen, by_track[tracks[0].name], png_path, csv_path)
        else:
            res = cross_results_screen(screen, by_track, png_path, csv_path)
        if res == "quit":
            return "quit"


# ---------------------------------------------------------------- komut satırı
def resolve_gens(training, gens):
    """--gens 100 300 için eğitimdeki EN YAKIN takvim kaydını bulur (ör. 100 → gen095)."""
    folder = model_io.training_dir(training)
    have = {}
    for fn in os.listdir(folder):
        m = re.fullmatch(r"gen(\d+)\.pkl", fn)
        if m:
            have[int(m.group(1))] = os.path.join(folder, fn)
    if not have:
        raise SystemExit(f"{folder} icinde genNNN.pkl yok.")
    paths = []
    for g in gens:
        near = min(have, key=lambda h: (abs(h - g), h))
        if near != g:
            print(f"  gen {g} kaydi yok, en yakini kullaniliyor: gen{near:03d}.pkl")
        if have[near] not in paths:
            paths.append(have[near])
    return paths


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="Kayitlari rastgele baslangic + gurultuyle degerlendir")
    ap.add_argument("--track", nargs="+", default=["track1"],
                    help="pist(ler); birden fazla verilirse sonuclar yan yana (genelleme testi)")
    ap.add_argument("--models", nargs="*", default=[], help="kayit dosyalari (.pkl)")
    ap.add_argument("--training", nargs="*", default=[], help="egitim adlari (models/<ad>/), birden fazla olabilir")
    ap.add_argument("--gens", nargs="*", type=int, default=[], help="--training ile: jenerasyonlar")
    ap.add_argument("--best", action="store_true", help="--training ile: best.pkl'i de ekle")
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--laps", type=int, default=LAPS)
    a = ap.parse_args()

    paths = list(a.models)
    for tr in a.training:
        paths += resolve_gens(tr, a.gens) if a.gens else []
        if a.best or not a.gens:
            paths.append(model_io.best_path(tr))
    if not paths:
        ap.error("--models veya --training ver (pencereli secim icin: python main.py --mode evaluate)")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    tracks = [Track(n) for n in a.track]
    infos = [model_io.model_info(p) for p in paths]
    bad = [i["file"] for i in infos if i["error"]]
    if bad:
        raise SystemExit(f"Okunamayan kayit: {bad}")
    evaluate_tracks(infos, tracks, a.trials, a.laps)
    pygame.quit()
