"""Bir eğitimin kayıtlı genomlarını sabit seçim setinde puanlar ve en iyisini best_validated.pkl yapar.

Eğitim sırasında her `secim_araligi` jenerasyonda yapılan seçimin aynısı (aynı pistler, aynı tohumlar,
3 tur, aynı skor), ama geriye dönük: o özellik gelmeden önce kaydedilmiş genNNN.pkl / test_genNNN.pkl /
best.pkl dosyaları için. Skor = seçim pistlerinde ortalama başarı (%), eşitlikte ortalama CP (%).
Test pisti (track2) skora girmez.

Kullanım:
    python secim.py --training egitim4
"""
import argparse
import glob
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def main():
    import evaluate
    import model_io
    import train
    from track import Track

    ap = argparse.ArgumentParser(description="Kayitli genomlari secim setinde puanla, best_validated.pkl sec")
    ap.add_argument("--training", required=True)
    ap.add_argument("--yazma", action="store_true", help="sadece tabloyu goster, best_validated.pkl yazma")
    a = ap.parse_args()

    meta = model_io.load_training_meta(a.training)
    fit, car_cfg = meta["fitness_config"], meta["car_config"]
    cur = train.load_fitness_config()
    vf = fit if "secim_pistleri" in fit else cur
    names = train.expand_tracks(vf["secim_pistleri"], "secim_pistleri")
    trials = int(vf.get("dogrulama_deneme", 5))
    neat_path = os.path.join(train.BASE_DIR, fit["neat_config"]) if fit.get("neat_config") else train.DEFAULT_NEAT_CONFIG
    jitter = (float(fit.get("start_jitter_px", 10)), float(fit.get("start_jitter_deg", 5)))
    noise = float(fit.get("sensor_noise", 0.02))
    seeds = [evaluate.BASE_SEED + i for i in range(trials)]
    folder = model_io.training_dir(a.training)
    paths = sorted(glob.glob(os.path.join(folder, "gen*.pkl")) + glob.glob(os.path.join(folder, "test_gen*.pkl"))
                   + [model_io.best_path(a.training)])
    paths = [p for p in paths if os.path.isfile(p)]
    totals = {n: evaluate.LAPS * len(Track(n).checkpoints) for n in names}
    print(f"{a.training}: {len(paths)} kayit x {len(names)} pist x {trials} deneme ({evaluate.LAPS} tur)")

    t0 = time.perf_counter()
    ev = train.TrainingEvaluator(train.worker_count(fit), fit, car_cfg, neat_path)
    try:
        jobs = {p: (model_io.load_genome(p), None) for p in paths}
        jobs = {p: (d, ev.submit_checks(d["genome"], names, seeds, evaluate.LAPS, jitter, noise))
                for p, (d, _) in jobs.items()}
        rows = []
        for p, (d, js) in jobs.items():
            per = {}
            for tn, _, j in js:
                per.setdefault(tn, []).append(j.get())
            succ = [100.0 * sum(r["success"] for r in rs) / len(rs) for rs in per.values()]
            cps = [100.0 * min(1.0, sum(r["cps"] for r in rs) / len(rs) / totals[tn]) for tn, rs in per.items()]
            rows.append((sum(succ) / len(succ), sum(cps) / len(cps), d.get("generation") or 0, p, d))
    finally:
        ev.close()
    print(f"({time.perf_counter() - t0:.1f} sn)\n")
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    print(f"{'Kayit':<22}{'Jen':>5}{'Basari %':>10}{'CP %':>8}")
    for s, c, g, p, _ in rows[:15]:
        print(f"{os.path.basename(p):<22}{g:>5}{s:>10.1f}{c:>8.1f}")
    s, c, g, p, d = rows[0]
    print(f"\nEn iyi: {os.path.basename(p)} (gen {g}): basari %{s:.1f}, CP %{c:.1f}")
    out = model_io.validated_path(a.training)
    if a.yazma:
        return
    if os.path.isfile(out):
        old = model_io.load_genome(out)
        if (old.get("val_score", -1), old.get("val_cp", -1)) >= (s, c):
            print(f"Mevcut best_validated.pkl (gen {old.get('generation')}, %{old.get('val_score', 0):.1f}) "
                  f"daha iyi veya esit; degistirilmedi.")
            return
    extra = {k: v for k, v in d.items() if k not in ("genome", "fitness", "reason")}
    extra.update(val_score=s, val_cp=c, val_tracks=names)
    model_io.save_genome(out, d["genome"], reason=f"dogrulama secimi ({os.path.basename(p)})", **extra)
    print(f"-> {os.path.relpath(out, train.BASE_DIR)}")


if __name__ == "__main__":
    main()
