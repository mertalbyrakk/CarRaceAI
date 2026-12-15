"""Eğitim istatistiklerini (CSV) matplotlib ile grafiğe çevirir.

Kullanım:
    python plot.py                       # logs/normal_stats.csv → logs/normal_stats.png
    python plot.py --name dipgaz         # logs/dipgaz_stats.csv
    python plot.py --show                # ayrıca pencerede göster
"""
import csv
import os

LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
CSV_HEADER = ["jenerasyon", "en_iyi_fitness", "ortalama_fitness", "bitiren", "en_hizli_tur_sn"]
# Çok pistli eğitimin ek sütunları (tur süreleri pistler arası kıyaslanmadığı için en_hizli_tur_sn boş kalır)
MULTI_COLUMNS = ["pistler", "en_iyi_verimlilik", "test_pisti", "test_basari_yuzde", "test_ort_cp"]


def stats_path(name, ext="csv"):
    return os.path.join(LOGS_DIR, f"{name}_stats.{ext}")


VALIDATION_HEADER = ["jenerasyon", "pist", "deneme", "basarili", "basari_yuzde", "ort_cp_yuzde"]


def validation_path(name, ext="csv"):
    return os.path.join(LOGS_DIR, f"{name}_dogrulama.{ext}")


def plot_validation(csv_path, png_path=None, title=None, test_track="track2"):
    """Sabit doğrulama setinin grafiği: üstte başarı oranı, altta geçilen checkpoint yüzdesi.
    Kalın çizgi = test pisti hariç pistlerin ortalaması, kırmızı = test pisti (track2),
    ince gri çizgiler = tek tek pistler (CP yüzdesi)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["jenerasyon"]), r["pist"], float(r["basari_yuzde"]), float(r["ort_cp_yuzde"])))
    if not rows:
        return None
    gens = sorted({g for g, *_ in rows})
    tracks = sorted({t for _, t, *_ in rows if t != test_track})
    by = {(g, t): (s, c) for g, t, s, c in rows}

    def avg(g, i):
        v = [by[(g, t)][i] for t in tracks if (g, t) in by]
        return sum(v) / len(v) if v else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax, i, lab in ((ax1, 0, "Basari orani (%)"), (ax2, 1, "Gecilen checkpoint (%)")):
        if i == 1:
            for t in tracks:
                pts = [(g, by[(g, t)][1]) for g in gens if (g, t) in by]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#bbbbbb", lw=0.7, zorder=1)
        ax.plot(gens, [avg(g, i) for g in gens], color="#1f6fff", lw=2.2, marker="o", ms=3,
                label=f"ortalama ({len(tracks)} pist)", zorder=3)
        tp = [(g, by[(g, test_track)][i]) for g in gens if (g, test_track) in by]
        if tp:
            ax.plot([p[0] for p in tp], [p[1] for p in tp], color="#d62728", lw=1.6, marker="s", ms=3,
                    label=f"{test_track} (egitimde yok)", zorder=4)
        ax.set_ylim(-3, 103)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    from matplotlib.ticker import MaxNLocator
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_title(title or "Dogrulama")
    ax2.set_xlabel("Jenerasyon")
    ax2.text(0.99, 0.02, "ince gri: tek tek pistler", transform=ax2.transAxes, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    png_path = png_path or os.path.splitext(csv_path)[0] + ".png"
    fig.savefig(png_path, dpi=110)
    plt.close(fig)
    return png_path


def _num(v):
    return float(v) if v not in (None, "") else None


def read_stats(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "gen": int(r["jenerasyon"]),
                "best": float(r["en_iyi_fitness"]),
                "avg": float(r["ortalama_fitness"]),
                "finished": int(r["bitiren"]),
                "lap": float(r["en_hizli_tur_sn"]) if r["en_hizli_tur_sn"] else None,
                "eff": _num(r.get("en_iyi_verimlilik")),
                "test": _num(r.get("test_basari_yuzde")),
                "test_cp": _num(r.get("test_ort_cp")),
                "test_track": r.get("test_pisti") or None,
            })
    return rows


def plot_stats(csv_path, png_path=None, show=False, title=None):
    """CSV'den iki panelli grafik çizer: üstte fitness, altta en hızlı tur süresi."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")          # pencere açmadan dosyaya çiz
    import matplotlib.pyplot as plt

    rows = read_stats(csv_path)
    if not rows:
        return None
    gens = [r["gen"] for r in rows]

    multi = any(r["eff"] is not None for r in rows) or any(r["test"] is not None for r in rows)
    has_test = any(r["test"] is not None for r in rows)
    n_panels = 2 + (1 if has_test else 0)
    fig, axes = plt.subplots(n_panels, 1, figsize=(9, 3 + 2.2 * n_panels), sharex=True,
                             gridspec_kw={"height_ratios": [2] + [1] * (n_panels - 1)})
    ax1, ax2 = axes[0], axes[1]
    ax1.plot(gens, [r["best"] for r in rows], color="#d4a000", lw=2, label="En iyi fitness")
    ax1.plot(gens, [r["avg"] for r in rows], color="#1f8fd6", lw=1.5, label="Ortalama fitness")
    ax1.set_ylabel("Fitness")
    ax1.set_title(title or os.path.basename(csv_path))
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right")

    if multi:
        eg = [r["gen"] for r in rows if r["eff"] is not None]
        ev = [r["eff"] for r in rows if r["eff"] is not None]
        if ev:
            ax2.plot(eg, ev, color="#2a9d55", lw=1.2, marker=".", ms=3)
            ax2.set_ylim(0, 1.05)
        else:
            ax2.text(0.5, 0.5, "Henuz butun turlari bitiren araba yok", ha="center", va="center",
                     transform=ax2.transAxes, color="gray")
        ax2.set_ylabel("En iyi verimlilik")
    else:
        lap_g = [r["gen"] for r in rows if r["lap"] is not None]
        lap_v = [r["lap"] for r in rows if r["lap"] is not None]
        if lap_v:
            ax2.plot(lap_g, lap_v, color="#2a9d55", lw=1.5, marker=".", ms=3)
        else:
            ax2.text(0.5, 0.5, "Henuz tur tamamlayan araba yok", ha="center", va="center",
                     transform=ax2.transAxes, color="gray")
            ax2.set_yticks([])
        ax2.set_ylabel("En hizli tur (sn)")
    ax2.grid(alpha=0.3)

    if has_test:
        ax3 = axes[2]
        tg = [r["gen"] for r in rows if r["test"] is not None]
        tv = [r["test"] for r in rows if r["test"] is not None]
        name = next(r["test_track"] for r in rows if r["test"] is not None)
        ax3.plot(tg, tv, color="#c2185b", lw=1.5, marker="o", ms=4)
        for g, v in zip(tg, tv):
            ax3.annotate(f"%{v:.0f}", (g, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
        ax3.set_ylim(-5, 110)
        ax3.set_ylabel(f"{name} basari (%)")
        ax3.set_title(f"Test: {name} (egitimde hic gorulmedi), en iyi genom", fontsize=9)
        ax3.grid(alpha=0.3)
    axes[-1].set_xlabel("Jenerasyon")

    fig.tight_layout()
    png_path = png_path or os.path.splitext(csv_path)[0] + ".png"
    fig.savefig(png_path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)
    return png_path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Egitim grafigi ciz")
    ap.add_argument("--name", default="normal", help="kisilik adi (logs/<name>_stats.csv)")
    ap.add_argument("--csv", default=None, help="dogrudan CSV yolu")
    ap.add_argument("--show", action="store_true", help="grafigi pencerede de goster")
    a = ap.parse_args()
    path = a.csv or stats_path(a.name)
    out = plot_stats(path, show=a.show, title=f"Egitim: {a.name}")
    print(f"Grafik kaydedildi: {out}" if out else "CSV bos.")
