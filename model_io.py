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
