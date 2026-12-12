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


def stats_path(name, ext="csv"):
    return os.path.join(LOGS_DIR, f"{name}_stats.{ext}")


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

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(gens, [r["best"] for r in rows], color="#d4a000", lw=2, label="En iyi fitness")
    ax1.plot(gens, [r["avg"] for r in rows], color="#1f8fd6", lw=1.5, label="Ortalama fitness")
    ax1.set_ylabel("Fitness")
    ax1.set_title(title or os.path.basename(csv_path))
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right")

    lap_g = [r["gen"] for r in rows if r["lap"] is not None]
    lap_v = [r["lap"] for r in rows if r["lap"] is not None]
    if lap_v:
        ax2.plot(lap_g, lap_v, color="#2a9d55", lw=1.5, marker=".", ms=3)
    else:
        ax2.text(0.5, 0.5, "Henuz tur tamamlayan araba yok", ha="center", va="center",
                 transform=ax2.transAxes, color="gray")
        ax2.set_yticks([])
    ax2.set_ylabel("En hizli tur (sn)")
    ax2.set_xlabel("Jenerasyon")
    ax2.grid(alpha=0.3)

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
