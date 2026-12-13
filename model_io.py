"""Eğitilmiş genomları models/ klasörüne kaydetme ve geri yükleme.

Her .pkl dosyası bir sözlük tutar:
  genome     : NEAT genomu (ağın tarifi)
  fitness    : o genomun puanı
  generation : kaçıncı jenerasyonda kaydedildi (1'den başlar)
  name       : kişilik adı (fitness_config.json'daki "name")
  track      : eğitildiği pist
  reason     : neden kaydedildi ("rekor" veya "takvim")
"""
import os
import pickle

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


def best_path(name):
    return os.path.join(MODELS_DIR, f"{name}_best.pkl")


def generation_path(name, generation):
    return os.path.join(MODELS_DIR, f"{name}_gen{generation:03d}.pkl")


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
    info.update({
        "data": d,
        "generation": d.get("generation"),
        "fitness": d.get("fitness"),
        "name": d.get("name", "?"),
        "track": d.get("track", "?"),
        "run_id": d.get("run_id"),
        "run": run_label(d.get("run_id")),
        "max_speed": cfg.get("max_speed"),      # None → eski kayıt, fizik bilinmiyor
    })
    return info


def list_model_paths():
    """models/*.pkl: önce *_best, sonra isim sırasıyla."""
    import glob
    paths = glob.glob(os.path.join(MODELS_DIR, "*.pkl"))
    return sorted(paths, key=lambda p: (not p.endswith("_best.pkl"), os.path.basename(p)))
