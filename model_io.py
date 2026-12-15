"""Eğitilmiş genomları models/ klasörüne kaydetme ve geri yükleme.

Her eğitimin kendi klasörü vardır:
  models/<egitim_adi>/training.json          eğitimin ayarları (fitness + araba fiziği anlık görüntüsü)
  models/<egitim_adi>/best.pkl               rekor kıran en iyi araba (çok pistli eğitimde şansa açık)
  models/<egitim_adi>/best_validated.pkl     doğrulama setinde en iyi skor (çok pistli eğitimde güvenilir)
  models/<egitim_adi>/gen010.pkl ...         takvim kayıtları
  models/<egitim_adi>/checkpoints/neat-checkpoint-<N>   NEAT popülasyonu (devam etmek için)
models/ altındaki düz .pkl dosyaları eski (klasörsüz) eğitimlerdendir.

Her .pkl dosyası bir sözlük tutar:
  genome     : NEAT genomu (ağın tarifi)
  fitness    : o genomun puanı
  generation : kaçıncı jenerasyonda kaydedildi (1'den başlar)
  name       : kişilik adı (fitness_config.json'daki "name")
  track      : eğitildiği pist
  reason     : neden kaydedildi ("rekor" veya "takvim")
"""
import json
import os
import pickle
import re

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def save_genome(path, genome, **meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {"genome": genome, "fitness": genome.fitness, **meta}
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, path)          # yarım yazılmış dosya kalmasın


def load_genome(path):
    """Dönüş: kayıt sözlüğü. Eski tarzda düz genom kaydedildiyse onu da sarar."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        data = {"genome": data, "fitness": getattr(data, "fitness", None)}
    return data


# ---------------------------------------------------------------- eğitim klasörleri
VALID_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
CHECKPOINT_PREFIX = "neat-checkpoint-"


def training_dir(run):
    return os.path.join(MODELS_DIR, run)


def checkpoints_dir(run):
    return os.path.join(training_dir(run), "checkpoints")


def training_meta_path(run):
    return os.path.join(training_dir(run), "training.json")


def best_path(run):
    return os.path.join(training_dir(run), "best.pkl")


def validated_path(run):
    """Doğrulama setine göre seçilen en iyi kayıt (çok pistli eğitimde best.pkl'den güvenilir)."""
    return os.path.join(training_dir(run), "best_validated.pkl")


def generation_path(run, generation):
    return os.path.join(training_dir(run), f"gen{generation:03d}.pkl")


def save_training_meta(run, meta):
    os.makedirs(training_dir(run), exist_ok=True)
    with open(training_meta_path(run), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_training_meta(run):
    with open(training_meta_path(run), encoding="utf-8") as f:
        return json.load(f)


def list_checkpoints(run):
    """[(N, yol)] küçükten büyüğe. N = tamamlanmış jenerasyon sayısı."""
    d = checkpoints_dir(run)
    out = []
    if os.path.isdir(d):
        for fn in os.listdir(d):
            if fn.startswith(CHECKPOINT_PREFIX) and fn[len(CHECKPOINT_PREFIX):].isdigit():
                out.append((int(fn[len(CHECKPOINT_PREFIX):]), os.path.join(d, fn)))
    return sorted(out)


def latest_checkpoint(run):
    cps = list_checkpoints(run)
    return cps[-1] if cps else (None, None)


def list_trainings():
    """models/ altındaki eğitim klasörleri, en yeniden eskiye. Her biri bir özet sözlük."""
    out = []
    if not os.path.isdir(MODELS_DIR):
        return out
    for run in os.listdir(MODELS_DIR):
        if not os.path.isfile(training_meta_path(run)):
            continue
        try:
            meta = load_training_meta(run)
        except (OSError, ValueError):
            continue
        n, _ = latest_checkpoint(run)
        best = None
        if os.path.isfile(best_path(run)):
            try:
                best = load_genome(best_path(run)).get("fitness")
            except Exception:
                pass
        out.append({
            "run": run,
            "created": meta.get("created", ""),
            "personality": meta.get("fitness_config", {}).get("name", "?"),
            "track": meta.get("track", "?"),
            "max_speed": meta.get("car_config", {}).get("max_speed"),
            "checkpoint_gen": n,
            "best_fitness": best,
        })
    return sorted(out, key=lambda t: t["created"], reverse=True)


def is_scheduled_generation(gen):
    """1, 5, 10, 20, sonra her 15'te bir: 35, 50, 65, ..."""
    return gen in (1, 5, 10, 20) or (gen > 20 and (gen - 20) % 15 == 0)


def run_label(run_id):
    """'20261212-164012' → '12.12 16:40'. Kimliği olmayan eski kayıtlar için 'eski'."""
    if not run_id:
        return "eski"
    try:
        d, t = run_id.split("-")
        return f"{d[6:8]}.{d[4:6]} {t[0:2]}:{t[2:4]}"
    except ValueError:
        return str(run_id)


def model_info(path):
    """Listelerde gösterilecek özet bilgiler. Dosya okunamazsa error alanı dolu döner."""
    info = {"path": path, "file": os.path.basename(path), "error": None}
    try:
        d = load_genome(path)
    except Exception as e:
        info["error"] = e.__class__.__name__
        return info
    cfg = d.get("car_config") or {}
    folder = os.path.basename(os.path.dirname(path))
    in_training = os.path.normpath(os.path.dirname(os.path.dirname(path))) == os.path.normpath(MODELS_DIR)
    info["file"] = f"{folder}/{info['file']}" if in_training else info["file"]
    info.update({
        "data": d,
        "generation": d.get("generation"),
        "fitness": d.get("fitness"),
        "name": d.get("name", "?"),
        "track": d.get("track", "?"),
        "run_id": d.get("run_id"),
        "run": d.get("training") or run_label(d.get("run_id")),
        "max_speed": cfg.get("max_speed"),      # None → eski kayıt, fizik bilinmiyor
    })
    return info


def list_model_paths():
    """Eğitim klasörlerindeki kayıtlar (en yeni eğitim önce, best başta), sonra eski düz kayıtlar."""
    import glob
    paths = []
    for t in list_trainings():
        ps = glob.glob(os.path.join(training_dir(t["run"]), "*.pkl"))
        paths += sorted(ps, key=lambda p: (not p.endswith("best_validated.pkl"), not p.endswith("best.pkl"),
                                           os.path.basename(p)))
    old = glob.glob(os.path.join(MODELS_DIR, "*.pkl"))
    paths += sorted(old, key=lambda p: (not p.endswith("_best.pkl"), os.path.basename(p)))
    return paths
