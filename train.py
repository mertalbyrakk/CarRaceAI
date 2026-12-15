"""NEAT eğitimi.

Akış (her jenerasyon):
  1. NEAT 40 genom (sinir ağı tarifi) üretir.
  2. Her genomdan bir ağ kurulur, her ağa bir araba verilir; 40 araba aynı anda sürer.
  3. Her karede ağ, arabanın sensörlerini okuyup gaz ve direksiyon kararı verir.
  4. Araba duvara çarpınca, zaman aşımına uğrayınca veya yarışı bitirince durur.
  5. Herkes durunca fitness (puan) hesaplanır. NEAT iyileri seçip çaprazlar,
     mutasyona uğratır ve yeni jenerasyonu üretir.

Fitness ağırlıkları fitness_config.json'dan okunur; kodu değiştirmeden
farklı "kişilikte" arabalar eğitebilirsin.
"""
import csv
import glob
import json
import os
import random
import time
import zlib

import neat
import pygame

import model_io
import plot
import ui
from car import ASSETS_DIR, Car, load_car_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NEAT_CONFIG = os.path.join(BASE_DIR, "config-neat.txt")
DEFAULT_FITNESS_CONFIG = os.path.join(BASE_DIR, "fitness_config.json")
FPS = 60


class StopTraining(Exception):
    """ESC'ye basılınca eğitimi temiz şekilde durdurmak için."""


# ---------------------------------------------------------------- ayarlar
def load_fitness_config(path=None):
    with open(path or DEFAULT_FITNESS_CONFIG, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def load_neat_config(path=None, car_cfg=None):
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                      neat.DefaultSpeciesSet, neat.DefaultStagnation,
                      path or DEFAULT_NEAT_CONFIG)
    car_cfg = car_cfg or load_car_config()
    expected = input_count(car_cfg)
    if cfg.genome_config.num_inputs != expected:
        if path is not None:
            raise ValueError(f"{os.path.basename(path)}'de num_inputs = {cfg.genome_config.num_inputs}, ama "
                             f"car_config'e gore giris sayisi {expected} (sensor + hiz"
                             f"{' + yon sin/cos' if car_cfg.get('yon_girdisi') else ''}"
                             f"{' + on gorus ' + str(len(car_cfg['on_gorus_px'])) if car_cfg.get('on_gorus_px') else ''}"
                             f"). Ikisini esitle.")
        # Varsayılan dosya (izleme/değerlendirme): kayıttaki arabanın giriş sayısına uydur
        cfg.genome_config.num_inputs = expected
        cfg.genome_config.input_keys = [-i - 1 for i in range(expected)]
    return cfg


def input_count(car_cfg):
    """Ağın giriş sayısı: sensörler + hız (+ yön girdisi açıksa sin ve cos) (+ ön görüş noktaları)."""
    return (len(car_cfg["sensor_angles_deg"]) + 1 + (2 if car_cfg.get("yon_girdisi") else 0)
            + len(car_cfg.get("on_gorus_px") or []))


def sprite_path(fit_cfg):
    name = fit_cfg.get("car_sprite")
    if name:
        p = os.path.join(ASSETS_DIR, name)
        if os.path.isfile(p):
            return p
    return None


# ---------------------------------------------------------------- yapay zeka
def net_controls(net, car):
    """Ağı arabanın girdileriyle çalıştırır → (gaz, direksiyon), ikisi de -1..1."""
    throttle, steer = net.activate(car.get_inputs())
    return throttle, steer


def fitness_breakdown(car, f):
    """Fitness'ı parçalarına ayırır. Dönüş: {parça adı: puan}. Toplamı = fitness."""
    track = car.track
    n = len(track.checkpoints)
    prev = (car.next_cp - 1) % n
    # Yaklaşma: önceki checkpoint'ten sıradakine olan yolun ne kadarı katedildi (0..1)
    approach = 1.0 - car.distance_to_next_cp() / track.cp_gap[prev]
    approach = max(0.0, min(1.0, approach))
    parts = {
        "checkpoint": f["checkpoint_weight"] * car.cps_passed,
        "yaklasma": f["approach_weight"] * approach,
        "tur": f["lap_weight"] * car.laps,
    }
    if uses_efficiency(f):
        # Verimlilik puanı (pist uzunluğuna göre ölçülür → pistler arası kıyaslanabilir).
        # Sadece BÜTÜN turları bitirenler alır.
        parts["verimlilik"] = f["verimlilik_weight"] * efficiency(car)[0] if car.finished else 0.0
    else:
        # Eski eğitimler (egitim1/egitim2): hız bonusu + bitirme süresi bonusu
        speed_norm = max(0.0, car.avg_speed() / car.p["max_speed"])
        parts["hiz"] = f.get("speed_weight", 0.0) * speed_norm * car.cps_passed
        parts["sure"] = 0.0
        if car.finished:
            parts["sure"] = f.get("finish_time_weight", 0.0) * max(0.0, f["max_seconds"] - car.frames / FPS)
    parts["carpma"] = -f["crash_penalty"] if car.crash_reason == "duvar" else 0.0
    return parts


def uses_efficiency(f):
    """Yeni fitness (verimlilik puanı) mı, eski (hız + süre bonusu) mu?"""
    return "verimlilik_weight" in f


def efficiency(car):
    """Verimlilik = (orta çizgi uzunluğu x tamamlanan tur) / (geçen süre x max hız).
    1 = bütün yolu hiç yavaşlamadan max hızla, tam orta çizgiden gitmiş gibi. Viraj içini kesen
    araba orta çizgiden kısa yol gittiği için ham değer 1'i biraz aşabilir; puan için 0-1'e sınırlanır.
    Dönüş: (sınırlı, ham)."""
    raw = car.track.lap_length * car.laps / (max(1, car.frames) * car.p["max_speed"])
    return max(0.0, min(1.0, raw)), raw


def compute_fitness(car, f):
    """fitness = checkpoint + yaklaşma + tur bonusu + hız bonusu + bitirme süresi bonusu
    (- çarpma cezası)."""
    return sum(fitness_breakdown(car, f).values())


def breakdown_summary(car, f):
    """En iyi arabanın fitness dökümünü tek satırda, formülleriyle birlikte yazar."""
    p = fitness_breakdown(car, f)
    s = (f"Fitness dokumu: checkpoint {p['checkpoint']:.1f} ({car.cps_passed}x{f['checkpoint_weight']:g})"
         f" + tur {p['tur']:.1f} ({car.laps}x{f['lap_weight']:g})"
         f" + yaklasma {p['yaklasma']:.1f}")
    if uses_efficiency(f):
        if car.finished:
            eff, raw = efficiency(car)
            s += (f" + verimlilik {p['verimlilik']:.1f} ({f['verimlilik_weight']:g}x{eff:.3f}; "
                  f"{car.track.lap_length:.0f}px x {car.laps} tur / ({car.frames / FPS:.2f} sn x "
                  f"{car.p['max_speed']:g} px/kare x {FPS})" + (f", ham {raw:.3f} -> 1" if raw > 1 else "") + ")")
        else:
            s += " + verimlilik 0 (bitirmedi)"
        if p["carpma"]:
            s += f" {p['carpma']:.1f} carpma"
        return s + f" = {sum(p.values()):.1f}"
    s += f" + hiz {p['hiz']:.1f}"
    if car.finished:
        t = car.frames / FPS
        s += (f" + sure {p['sure']:.1f} ({f.get('finish_time_weight', 0):g}x"
              f"({f['max_seconds']:g}-{t:.2f}))")
    else:
        s += " + sure 0 (bitirmedi)"
    if p["carpma"]:
        s += f" {p['carpma']:.1f} carpma"
    return s + f" = {sum(p.values()):.1f}"


def lap_summary(car):
    """En iyi arabanın tur sürelerini okunur bir satıra çevirir."""
    if not car.lap_frames:
        return f"En iyi araba: tur tamamlayamadi ({car.cps_passed} checkpoint, {car.crash_reason})"
    laps = [n / FPS for n in car.lap_frames]
    text = "En iyi araba turlari: " + ", ".join(f"{t:.2f}" for t in laps) + " sn"
    text += f"  | en hizli tur: {min(laps):.2f} sn"
    if car.finished:
        text += f"  | toplam (bitirme): {car.frames / FPS:.2f} sn"
    return text


def robustness_kwargs(f):
    """fitness_config'teki sağlamlık ayarlarını Car parametrelerine çevirir (kapalıysa sıfır)."""
    jitter = (0.0, 0.0)
    if f.get("start_jitter_enabled", False):
        jitter = (float(f.get("start_jitter_px", 0)), float(f.get("start_jitter_deg", 0)))
    noise = float(f.get("sensor_noise", 0.0)) if f.get("sensor_noise_enabled", False) else 0.0
    return {"start_jitter": jitter, "sensor_noise": noise}


def trial_plan(f, run_id, generation):
    """Çoklu deneme planı: (deneme sayısı, birleştirme, seed listesi).
    fitness_config'te "deneme_sayisi" yoksa eski davranış: 1 deneme, her araba kendi rastgele
    başlangıcıyla (seed=None). Varsa: seed'ler eğitim kimliği + jenerasyondan türetilir; aynı
    jenerasyondaki bütün genomlar aynı seed setiyle sınanır, set her jenerasyonda değişir."""
    if "deneme_sayisi" not in f:
        return 1, "ortalama", [None]
    n = max(1, int(f["deneme_sayisi"]))
    how = f.get("deneme_birlestirme", "ortalama")
    if how not in ("ortalama", "en_kotu"):
        raise ValueError(f"deneme_birlestirme 'ortalama' veya 'en_kotu' olmali, '{how}' verildi")
    seeds = [zlib.crc32(f"{run_id}|{generation}|{t}".encode()) for t in range(n)]
    return n, how, seeds


def combine_scores(scores, how):
    return min(scores) if how == "en_kotu" else sum(scores) / len(scores)


def step_car(car, net, f, scale=1.0):
    """Bir arabayı bir kare ilerletir ve eleme kurallarını uygular. scale: pist uzunluğu süre ölçeği."""
    if not car.alive:
        return
    throttle, steer = net_controls(net, car)
    car.update(throttle, steer)
    if not car.alive:
        return
    if car.laps >= f["max_laps"]:
        car.alive, car.finished, car.crash_reason = False, True, "bitirdi"
    elif car.idle_frames > f.get("idle_seconds", 1.5) * FPS:
        car.alive, car.crash_reason = False, "hareketsiz"
    elif car.frames_since_cp > f["timeout_seconds"] * scale * FPS:
        car.alive, car.crash_reason = False, "zaman asimi"
    elif f.get("ters_yon_saniye") and (car.crossed_back or
                                       car.reversing(f["ters_yon_saniye"], f.get("ters_yon_px", 30), FPS)):
        # Ters gitme: önceki checkpoint'i ters geçti ya da son 1.5 sn'de pist boyunca net geri gitti
        car.alive, car.crash_reason = False, "ters yon"


def time_scale(f, track):
    """Çok pistli eğitimde süre sınırları pist uzunluğuyla ölçeklenir (en az %60). Tek pistte 1."""
    if "egitim_pistleri" not in f:
        return 1.0
    return max(0.6, track.lap_length / float(f.get("sure_referans_px", 5616)))


def expand_tracks(patterns, key="egitim_pistleri"):
    """Pist desenlerini adlara açar ('generated/*' → generated/g001, ...)."""
    from track import TRACKS_DIR
    names = []
    for pat in patterns:
        if any(ch in pat for ch in "*?["):
            found = glob.glob(os.path.join(TRACKS_DIR, pat, "track.json"))
            if not found:
                raise ValueError(f"{key}: '{pat}' desenine uyan pist yok")
            names += sorted(os.path.relpath(os.path.dirname(p), TRACKS_DIR).replace(os.sep, "/") for p in found)
        elif os.path.isfile(os.path.join(TRACKS_DIR, pat, "track.json")):
            names.append(pat)
        else:
            raise ValueError(f"{key}: '{pat}' pisti bulunamadi (tracks/{pat}/track.json yok)")
    return list(dict.fromkeys(names))


def training_pool(f):
    """egitim_pistleri desenlerini pist adlarına açar ('generated/*' → generated/g001...).
    Test pistleri havuzda bulunursa HATA verir: test pisti eğitime asla giremez."""
    names = expand_tracks(f["egitim_pistleri"])
    tests = set(f.get("test_pistleri", []))
    leaked = [n for n in names if n in tests or n.split("/")[-1] in tests]
    if leaked:
        raise ValueError(f"Test pisti egitim havuzunda: {leaked}. Test pistleri egitime giremez; "
                         f"egitim_pistleri'nden cikar.")
    if len(names) < int(f.get("deneme_sayisi", 1)):
        raise ValueError(f"Egitim havuzunda {len(names)} pist var, deneme_sayisi {f.get('deneme_sayisi')} kadar farkli pist gerek.")
    return names


def generation_tracks(pool, n, run_id, generation):
    """Bu jenerasyonun pistleri: havuzdan n FARKLI pist. Eğitim kimliği + jenerasyondan türetilir;
    bütün genomlar aynı pistlerle sınanır, devam edince de aynı pistler gelir."""
    return random.Random(zlib.crc32(f"{run_id}|pist|{generation}".encode())).sample(pool, n)


# ---------------------------------------------------------------- tek deneme (paralel işçiler de kullanır)
def simulate_trial(net, track, car_cfg, f, seed, sprite=None):
    """Bir genomun bir pistteki tek denemesi, baştan sona (çizimsiz). Dönüş: (araba, kare sayısı).
    Arabalar birbirini etkilemediği ve her arabanın rastgeleliği kendi seed'inden geldiği için
    bu, bütün arabaları birlikte süren eski döngüyle birebir aynı sonucu verir."""
    car = Car(track, sprite=sprite, config=car_cfg, seed=seed, **robustness_kwargs(f))
    scale = time_scale(f, track)
    max_frames = int(f["max_seconds"] * scale * FPS)
    frame = 0
    while frame < max_frames and car.alive:
        step_car(car, net, f, scale)
        frame += 1
    return car, frame


def trial_summary(car, f, frames=None):
    """Ana sürecin özet/CSV/kayıt için ihtiyaç duyduğu her şey (Car nesnesi süreçler arasında taşınmaz)."""
    eff = efficiency(car) if car.finished else None
    return {"fitness": compute_fitness(car, f), "finished": car.finished, "laps": car.laps,
            "lap_frames": list(car.lap_frames), "frames": car.frames, "cps": car.cps_passed,
            "reason": car.crash_reason, "eff": eff, "sim_frames": frames if frames is not None else car.frames,
            "lap_summary": lap_summary(car), "breakdown": breakdown_summary(car, f)}


_WORKER = {}            # her işçi sürecin kendi durumu (ayarlar + pist önbelleği)
WORKER_TRACK_CACHE = 8  # işçi başına bellekte tutulan pist sayısı (her jenerasyon 3 pist kullanır)


def _worker_init(fit, car_cfg, neat_path):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from collections import OrderedDict
    _WORKER.update(fit=fit, car_cfg=car_cfg, config=load_neat_config(neat_path, car_cfg), tracks=OrderedDict())


def _worker_track(name):
    from track import Track
    cache = _WORKER["tracks"]
    if name in cache:
        cache.move_to_end(name)
    else:
        cache[name] = Track(name)
        while len(cache) > WORKER_TRACK_CACHE:
            cache.popitem(last=False)
    return cache[name]


def _eval_trial(genome, track_name, seed):
    """İşçi süreçte çalışır: bir genom, bir pist, bir seed → deneme özeti."""
    f = _WORKER["fit"]
    net = neat.nn.FeedForwardNetwork.create(genome, _WORKER["config"])
    car, frames = simulate_trial(net, _worker_track(track_name), _WORKER["car_cfg"], f, seed)
    return trial_summary(car, f, frames)


def _eval_check(genome, track_name, laps, jitter, noise, seed):
    """İşçi süreçte: değerlendirme modunun kurallarıyla tek deneme (doğrulama / track2 testi için)."""
    import evaluate
    net = neat.nn.FeedForwardNetwork.create(genome, _WORKER["config"])
    r = evaluate.run_trial(net, _worker_track(track_name), _WORKER["car_cfg"], laps, jitter, noise, seed)
    return {"success": r["success"], "cps": r["cps"], "reason": r["reason"]}


def worker_count(f):
    """fitness_config'teki cekirdek_sayisi: "otomatik" (bütün çekirdekler) veya sayı. 1 = paralel yok."""
    v = f.get("cekirdek_sayisi", "otomatik")
    n = os.cpu_count() or 1
    if isinstance(v, str):
        return n
    return max(1, min(int(v), n))


class TrainingEvaluator(neat.ParallelEvaluator):
    """neat.ParallelEvaluator'ın süreç havuzu (işçiler ayarları ve pistleri bir kez yükler).
    Fitness'tan fazlasını (tur süreleri, verimlilik, döküm) geri almak ve bekleme sırasında pencereyi
    canlı tutmak için işler (genom x deneme) tek tek ve asenkron gönderilir."""

    def __init__(self, num_workers, fit, car_cfg, neat_path):
        super().__init__(num_workers, _eval_trial, initializer=_worker_init, initargs=(fit, car_cfg, neat_path))

    def submit(self, genomes, track_names, seeds):
        """Dönüş: jobs[deneme][genom] (AsyncResult)."""
        return [[self.pool.apply_async(_eval_trial, (g, tn, sd)) for _, g in genomes]
                for tn, sd in zip(track_names, seeds)]

    def submit_checks(self, genome, track_names, seeds, laps, jitter, noise):
        """Doğrulama/test denemeleri. Dönüş: [(pist adı, seed, AsyncResult)]."""
        return [(tn, sd, self.pool.apply_async(_eval_check, (genome, tn, laps, jitter, noise, sd)))
                for tn in track_names for sd in seeds]

    def terminate(self):
        if self.pool is not None and not self._closed:
            self._closed = True
            self.pool.terminate()
            self.pool.join()
            self.pool = None


# ---------------------------------------------------------------- checkpoint
class TrainingCheckpointer(neat.Checkpointer):
    """neat.Checkpointer'ın Türkçe mesajlı hali.
    neat-checkpoint-N dosyası: N jenerasyon TAMAMLANDI, içinde (N+1). jenerasyonun
    henüz yarışmamış popülasyonu var. Devam edince (N+1). jenerasyondan sürer."""

    def save_checkpoint(self, config, population, species_set, generation):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):       # kütüphanenin İngilizce mesajını sustur
            super().save_checkpoint(config, population, species_set, generation)
        print(f"    Checkpoint: {generation} jenerasyon tamamlandi -> "
              f"{os.path.relpath(self.filename_prefix + str(generation), BASE_DIR)}")


CHECKPOINT_INTERVAL = 10
REPLAY_CARS = 5         # izleme modunda tekrar sürülen en iyi araba sayısı


def restore_node_indexer(path, pop, config):
    """neat-python 2.0'da restore_checkpoint'e yeni config verilince yeni nöron numarası sayacı
    kayboluyor; sonraki "nöron ekle" mutasyonu var olan bir numarayı yeniden üretip çöküyor.
    Sayacı checkpoint'teki değerden ve popülasyondaki en büyük nöron numarasından devam ettirir."""
    import gzip
    import pickle
    from itertools import count

    nxt = 0
    with gzip.open(path) as f:
        saved_config = pickle.load(f)[1]
    saved = getattr(saved_config.genome_config, "node_indexer", None)
    if saved is not None:
        nxt = next(saved)
    for g in pop.population.values():
        if g.nodes:
            nxt = max(nxt, max(g.nodes) + 1)
    config.genome_config.node_indexer = count(max(nxt, config.genome_config.num_outputs))


# ---------------------------------------------------------------- eğitim
class Trainer:
    def __init__(self, track, run_name, fitness_path=None, neat_path=None, resume=False,
                 headless=False, save_models=True, like=None, changes=None):
        """run_name: eğitimin adı (models/<run_name>/ klasörü).
        resume=False → yeni eğitim: fitness_config.json ve car_config.json'un anlık görüntüsü
        training.json'a yazılır. resume=True → o anlık görüntüler okunur; böylece devam eden
        eğitim aynı fizik ve aynı ödül ağırlıklarıyla sürer.
        like="egitim1" → yeni eğitim, fizik ve fitness ayarlarını o eğitimin training.json'undan alır;
        sadece çoklu deneme ayarları (deneme_sayisi, deneme_birlestirme) güncel fitness dosyasından gelir.
        changes="egitim6_degisiklik.json" (like ile) → kopya BİREBİR alınır (güncel dosyalardan hiçbir şey
        gelmez), sonra sadece bu dosyadaki "car_config" / "fitness_config" alanları değiştirilir."""
        self.track = track
        self.run_name = run_name
        self.resume = resume
        self.save_models = save_models    # False: diske hiçbir şey yazma (test için)
        if resume:
            meta = model_io.load_training_meta(run_name)
            self.fit = meta["fitness_config"]
            self.car_cfg = meta["car_config"]
            self.run_id = meta.get("run_id", run_name)
            self.pool = meta.get("pistler")             # eğitim başında kaydedilen havuz (aynı kalsın)
        else:
            if save_models and os.path.exists(model_io.training_dir(run_name)):
                raise ValueError(f"'{run_name}' adinda bir egitim zaten var. Baska isim sec ya da 'Devam et'i kullan.")
            self.changes = None
            if like:
                base = model_io.load_training_meta(like)
                self.fit = json.loads(json.dumps(base["fitness_config"]))     # derin kopya
                self.car_cfg = json.loads(json.dumps(base["car_config"]))
                if changes:
                    with open(changes, encoding="utf-8") as fh:
                        ch = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
                    for key, target in (("car_config", self.car_cfg), ("fitness_config", self.fit)):
                        for k, v in (ch.get(key) or {}).items():
                            if not k.startswith("_"):
                                target[k] = v
                    self.changes = ch
                else:
                    current = load_fitness_config(fitness_path)
                    for k in ("deneme_sayisi", "deneme_birlestirme"):
                        if k in current:
                            self.fit[k] = current[k]
            else:
                self.fit = load_fitness_config(fitness_path)
                self.car_cfg = load_car_config()
            self.run_id = time.strftime("%Y%m%d-%H%M%S")   # bu eğitimin kimliği (kayıtlara yazılır)
            self.pool = training_pool(self.fit) if "egitim_pistleri" in self.fit else None
            if save_models:
                model_io.save_training_meta(run_name, {
                    "name": run_name, "run_id": self.run_id,
                    "track": "cok-pist" if self.pool else track.name, "pistler": self.pool,
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "fitness_path": os.path.abspath(fitness_path or DEFAULT_FITNESS_CONFIG),
                    "fitness_config": self.fit, "car_config": self.car_cfg,
                    "based_on": like, "changes": self.changes,
                })
        self.multi = "egitim_pistleri" in self.fit
        if self.multi and not self.pool:
            self.pool = training_pool(self.fit)
        if self.multi:
            # Devamda kayıtlı havuz kullanılır; yine de test pisti kontrolü tekrar yapılır
            tests = set(self.fit.get("test_pistleri", []))
            if any(n in tests or n.split("/")[-1] in tests for n in self.pool):
                raise ValueError("Test pisti egitim havuzunda; egitim baslatilmadi.")
        if neat_path is None and self.fit.get("neat_config"):
            neat_path = os.path.join(BASE_DIR, self.fit["neat_config"])
        self.neat_path = neat_path or DEFAULT_NEAT_CONFIG
        self.neat_config = load_neat_config(neat_path, self.car_cfg)
        self.base_track = track
        self.track_cache = {track.name: track}
        self.test_track = None
        if self.fit.get("test_pistleri") and self.fit.get("test_araligi"):
            from track import Track
            self.test_track = Track(self.fit["test_pistleri"][0])
        self.cur_max_seconds = self.fit["max_seconds"]
        # Sabit doğrulama seti (eğitimi etkilemez, sadece ölçer). Eski eğitimlerin kayıtlı ayarında yoksa
        # güncel fitness_config.json'dakiler kullanılır: böylece devam eden eğitimler de grafiğe kavuşur.
        vf = self.fit if "dogrulama_pistleri" in self.fit else load_fitness_config()
        self.val_names = expand_tracks(vf["dogrulama_pistleri"], "dogrulama_pistleri") if vf.get("dogrulama_pistleri") else []
        self.val_every = int(vf.get("dogrulama_araligi") or 0) if self.val_names else 0
        self.val_trials = int(vf.get("dogrulama_deneme", 5))
        if self.multi and self.val_names:
            explicit = set(vf["dogrulama_pistleri"])
            leaked = [n for n in self.val_names if n in self.pool and n not in explicit]
            if leaked:
                raise ValueError(f"Dogrulama pistleri egitim havuzunda: {leaked}")
        # Kayıt seçimi: her secim_araligi jenerasyonda en iyi genom secim_pistleri'nde (eğitimde olmayan 10 pist
        # + track1) sınanır; en yüksek doğrulama skorlu olan best_validated.pkl. Test pisti skora GİRMEZ.
        self.sel_names = expand_tracks(vf["secim_pistleri"], "secim_pistleri") if vf.get("secim_pistleri") else []
        self.sel_every = int(vf.get("secim_araligi") or 0) if self.sel_names else 0
        tests = set(self.fit.get("test_pistleri", [])) | set(vf.get("test_pistleri", []))
        if any(n in tests or n.split("/")[-1] in tests for n in self.sel_names):
            raise ValueError("Test pisti secim setinde: secim skoru test pistini kullanamaz.")
        self.best_validated = None        # (skor, cp, jenerasyon)
        if resume and os.path.isfile(model_io.validated_path(run_name)):
            d = model_io.load_genome(model_io.validated_path(run_name))
            self.best_validated = (d.get("val_score", -1), d.get("val_cp", -1), d.get("generation"))
        self.pending_checks = []          # arka planda süren doğrulamalar
        self.val_csv = None
        self.last_val_line = ""
        self.val_surface = None           # eğitim ekranındaki doğrulama grafiği
        self.evaluator = None             # paralel işçi havuzu (run() içinde kurulur)
        self.live_mode = False            # True: eski usul yavaş canlı mod (tek çekirdek, herkes ekranda)
        self.watch = False                # True: her jenerasyondan sonra en iyi 5'i tekrar izlet
        self.pending_replay = None        # sırada bekleyen tekrar (en son biten jenerasyon)
        self.replay_state = None          # şu an oynayan tekrar
        self.last_seeds = None
        self.sprite = sprite_path(self.fit)
        self.headless = headless          # True: hiç pencere yok (test için)
        self.screen = None if headless else ui.open_window(track, f"Egitim - {run_name}")
        self.clock = pygame.time.Clock()
        self.show_sensors = False
        self.show_cps = False
        self.show_chart = True
        self.show_ahead = False           # O: ön görüş noktaları (tekrar/canlı ekranda)
        self.fast = headless
        self.quit_requested = False
        self.generation = 1               # 1'den başlar (kayıt takvimi de buna göre)
        self.csv_path = None
        self.trial_label = ""
        self.best_ever = None
        self.best_lap = None              # tüm eğitimdeki en hızlı tur (sn)
        self.history = []                 # [(jenerasyon, en iyi, ortalama)]
        self.chart_surface = None         # köşedeki canlı grafik (jenerasyon bitince yenilenir)

    # --- klavye ---
    def handle_events(self):
        """Ortak tuşlar. Dönüş: basılan tuşlar (tekrar ekranı Boşluk/F için kullanır)."""
        if self.headless:
            return []
        keys = []
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.quit_requested = True
                raise StopTraining
            if e.type == pygame.KEYDOWN:
                keys.append(e.key)
                if e.key == pygame.K_ESCAPE:
                    raise StopTraining
                if e.key == pygame.K_s:
                    self.show_sensors = not self.show_sensors
                if e.key == pygame.K_c:
                    self.show_cps = not self.show_cps
                if e.key == pygame.K_f:
                    self.fast = not self.fast
                if e.key == pygame.K_g:
                    self.show_chart = not self.show_chart
                if e.key == pygame.K_o:
                    self.show_ahead = not self.show_ahead
                if e.key == pygame.K_w:
                    self.watch = not self.watch
                    print(f"    Izleme modu {'ACIK: her jenerasyondan sonra en iyi 5 araba tekrar surulur' if self.watch else 'KAPALI'}")
                if e.key == pygame.K_l and self.evaluator is not None:
                    self.live_mode = not self.live_mode
                    print("    " + ("Yavas canli mod: sonraki jenerasyondan itibaren tek cekirdek, butun arabalar ekranda"
                                     if self.live_mode else "Hizli mod: sonraki jenerasyondan itibaren paralel, cizimsiz"))
        return keys

    def draw_status(self, done, total):
        """Hızlı (paralel) modda bekleme ekranı: ilerleme + büyük fitness grafiği."""
        if self.screen is None:
            return
        self.screen.fill((18, 20, 24))
        W, H = self.screen.get_size()
        nw = self.evaluator.num_workers if self.evaluator else 1
        ui.text(self.screen, f"HIZLI MOD - paralel, {nw} cekirdek, cizim yok", (24, 18), 22, (255, 220, 0), True)
        ui.text(self.screen, f"Egitim: {self.run_name}   Jenerasyon {self.generation}: {done}/{total} deneme bitti",
                (24, 52), 16, (230, 230, 230))
        bar = pygame.Rect(24, 80, W - 48, 14)
        pygame.draw.rect(self.screen, (50, 54, 62), bar, border_radius=4)
        pygame.draw.rect(self.screen, (46, 160, 90), (bar.x, bar.y, int(bar.w * done / max(1, total)), bar.h),
                         border_radius=4)
        if self.history:
            g, b, a = self.history[-1]
            ui.text(self.screen, f"Son jenerasyon ({g}): en iyi {b:.1f}, ortalama {a:.1f}   |   rekor {self.best_ever:.1f}",
                    (24, 104), 15, (200, 200, 200))
        if self.last_val_line:
            ui.text(self.screen, self.last_val_line[:110], (24, H - 82), 13, (150, 200, 255))
        if self.show_chart:
            if self.chart_surface is None:
                self.chart_surface = ui.fitness_chart(self.history)
            top, bottom = 130, H - 92
            boxes = [(self.chart_surface, top, bottom)]
            if self.val_surface is not None:        # üstte fitness, altta doğrulama grafiği
                h1 = int((bottom - top) * 0.36)
                boxes = [(self.chart_surface, top, top + h1), (self.val_surface, top + h1 + 8, bottom)]
            for surf, y0, y1 in boxes:
                sc = min((W - 48) / surf.get_width(), (y1 - y0) / surf.get_height())
                img = pygame.transform.smoothscale(surf, (int(surf.get_width() * sc), int(surf.get_height() * sc)))
                self.screen.blit(img, img.get_rect(midtop=(W // 2, y0)))
        elif self.val_every:
            ui.text(self.screen, "G: grafikler", (24, 134), 14, (170, 170, 170))
        auto = int(self.fit.get("izleme_araligi") or 0)
        ui.text(self.screen, f"W: izleme (her jenerasyonun en iyi 5'i) [{'ACIK' if self.watch else 'kapali'}]"
                             + (f" - otomatik her {auto} jenerasyonda" if auto else ""), (24, H - 58), 14,
                (120, 220, 120) if self.watch else (170, 170, 170))
        ui.text(self.screen, "L: yavas canli mod (tek cekirdek)   G: grafik   ESC: bitir", (24, H - 34), 14,
                (170, 170, 170))
        pygame.display.flip()

    def start_replay(self, rp):
        """Bir jenerasyonun en iyi 5 arabasını aynı pist ve aynı seed'le yeniden sürmeye başlar
        (sonuç eğitimdekiyle birebir aynıdır). Kareler step_replay ile, eğitim beklerken ilerler."""
        f = self.fit
        tr = rp["track"]
        nets = [neat.nn.FeedForwardNetwork.create(g, rp["config"]) for g, _ in rp["genomes"]]
        cars = [Car(tr, sprite=self.sprite, config=self.car_cfg, seed=rp["seed"], **robustness_kwargs(f))
                for _ in nets]
        scale = time_scale(f, tr)
        self.replay_state = {"rp": rp, "track": tr, "nets": nets, "cars": cars, "scale": scale, "frame": 0,
                             "max_frames": int(f["max_seconds"] * scale * FPS), "speed": 1}

    def step_replay(self, done, total):
        """Tekrarın bir karesi (Boşluk: atla, F: 4x, W: izlemeyi kapat)."""
        st = self.replay_state
        keys = self.handle_events()
        if pygame.K_SPACE in keys or (pygame.K_w in keys and not self.watch):
            self.replay_state = None
            if not self.watch:
                self.pending_replay = None
            return
        if pygame.K_f in keys:
            st["speed"] = 1 if st["speed"] > 1 else 4
        for _ in range(st["speed"]):
            for car, net in zip(st["cars"], st["nets"]):
                step_car(car, net, self.fit, st["scale"])
            st["frame"] += 1
        self.track = st["track"]
        self.cur_max_seconds = st["max_frames"] / FPS
        self.draw_replay(st["cars"], st["rp"], st["frame"], done, total, st["speed"])
        self.clock.tick(FPS)
        if st["frame"] >= st["max_frames"] or not any(c.alive for c in st["cars"]):
            self.replay_state = None

    def draw_replay(self, cars, rp, frame, done, total, speed):
        self.track.draw(self.screen, show_checkpoints=self.show_cps,
                        next_cp=max(cars, key=lambda c: c.cps_passed).next_cp)
        for c in cars[1:]:
            c.draw(self.screen, show_sensors=self.show_sensors)
        cars[0].draw(self.screen, show_sensors=self.show_sensors, highlight=True)
        if self.show_ahead and self.car_cfg.get("on_gorus_px"):
            cars[0].draw_lookahead(self.screen)
        fits = ", ".join(f"{fit:.0f}" for _, fit in rp["genomes"])
        lines = [f"IZLEME{' (otomatik)' if rp['auto'] else ''}: jenerasyon {rp['generation']}'in en iyi {len(cars)} arabasi",
                 f"Pist: {self.track.name}   (vurgulu = 1.)",
                 f"Jenerasyon fitness'lari: {fits}",
                 f"Hayatta: {sum(c.alive for c in cars)} / {len(cars)}   Sure: {frame / FPS:5.1f} / {self.cur_max_seconds:.0f} sn"
                 + ("   x4" if speed > 1 else ""),
                 f"Arka planda egitim suruyor - jenerasyon {self.generation}: {done}/{total} deneme",
                 "Bosluk: atla | F: x4 | W: izleme kapat | S/C/O | ESC: bitir"]
        ui.draw_hud(self.screen, lines)
        pygame.display.flip()

    # --- pistler ---
    def get_track(self, name):
        if name not in self.track_cache:
            from track import Track
            self.track_cache[name] = Track(name)
        return self.track_cache[name]

    def trial_tracks(self, n_trials):
        """Her denemenin pisti. Çok pistli eğitimde havuzdan n farklı pist, yoksa hep aynı pist."""
        if not self.multi:
            return [self.base_track] * n_trials
        return [self.get_track(nm) for nm in generation_tracks(self.pool, n_trials, self.run_id, self.generation)]

    # --- NEAT'in her jenerasyonda çağırdığı fonksiyon ---
    def eval_genomes(self, genomes, config):
        f = self.fit
        n_trials, how, seeds = trial_plan(f, self.run_id, self.generation)
        tracks = self.trial_tracks(n_trials)
        self.last_seeds = seeds
        for _, genome in genomes:
            genome.fitness = 0.0
        if self.evaluator is not None and not self.live_mode:
            results, total_frames = self.eval_parallel(genomes, tracks, seeds)
        else:
            results, total_frames = self.eval_live(genomes, config, tracks, seeds)
        self.report_generation(genomes, config, tracks, results, total_frames, how)

    def eval_parallel(self, genomes, tracks, seeds):
        """Bütün (genom x deneme) işleri işçi süreçlere dağıtır. Beklerken pencere canlı kalır;
        izleme açıksa önceki jenerasyonun en iyi 5 arabası bu sırada ekranda tekrar sürülür."""
        jobs = self.evaluator.submit(genomes, [tr.name for tr in tracks], seeds)
        total = len(genomes) * len(tracks)
        last = 0.0
        while not all(j.ready() for row in jobs for j in row):
            if self.pending_checks:
                self.collect_validations()
            if self.headless:
                time.sleep(0.01)
                continue
            if self.replay_state is None and self.pending_replay is not None:
                self.start_replay(self.pending_replay)
                self.pending_replay = None
            if self.replay_state is not None:
                # Tekrar eğitimi BEKLETMEZ: bu jenerasyon biter bitmez fonksiyondan dönülür, tekrar sonraki
                # jenerasyonun bekleme döngüsünde kaldığı yerden devam eder.
                self.step_replay(sum(j.ready() for row in jobs for j in row), total)
            elif time.perf_counter() - last > 0.2:
                self.handle_events()
                self.draw_status(sum(j.ready() for row in jobs for j in row), total)
                last = time.perf_counter()
            else:
                time.sleep(0.01)
        results = [[j.get() for j in row] for row in jobs]
        total_frames = sum(max(r["sim_frames"] for r in row) for row in results)
        return results, total_frames

    def eval_live(self, genomes, config, tracks, seeds):
        """Eski usul (yavaş canlı mod / tek çekirdek): her denemede bütün arabalar aynı anda ekranda."""
        f = self.fit
        nets = [neat.nn.FeedForwardNetwork.create(g, config) for _, g in genomes]
        results, total_frames = [], 0
        n_trials = len(seeds)
        for t, seed in enumerate(seeds):
            tr = tracks[t]
            self.track = tr                       # çizim bu pisti gösterir
            self.trial_label = (f"Deneme {t + 1}/{n_trials}" if n_trials > 1 else "") + \
                               (f" - {tr.name}" if self.multi else "")
            cars = [Car(tr, sprite=self.sprite, config=self.car_cfg, seed=seed, **robustness_kwargs(f))
                    for _ in genomes]
            total_frames += self.drive(cars, nets, time_scale(f, tr))
            results.append([trial_summary(c, f) for c in cars])
        return results, total_frames

    def report_generation(self, genomes, config, tracks, results, total_frames, how):
        """Fitness'ları yazar, özeti basar, CSV/kayıt/test/izleme işlerini yapar."""
        f = self.fit
        n_trials = len(results)
        trial_scores = [[results[t][i]["fitness"] for t in range(n_trials)] for i in range(len(genomes))]
        scores = []
        for (_, genome), ts in zip(genomes, trial_scores):
            genome.fitness = combine_scores(ts, how)
            scores.append(genome.fitness)

        best, avg = max(scores), sum(scores) / len(scores)
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        best_genome = genomes[best_i][1]
        self.history.append((self.generation, best, avg))
        self.chart_surface = None                    # grafik yeniden çizilsin
        n = len(genomes)
        finished = sum(all(results[t][i]["finished"] for t in range(n_trials)) for i in range(n))
        short = [tr.name.split("/")[-1] for tr in tracks]
        extra = {}
        if self.multi:
            per_trial = ", ".join(f"{nm} {sum(r['finished'] for r in row)}" for nm, row in zip(short, results))
            print(f"[Jenerasyon {self.generation}] pistler: {', '.join(tr.name for tr in tracks)}")
            print(f"    en iyi: {best:.1f}  ortalama: {avg:.1f}  tum denemeleri bitiren: {finished}/{n}  "
                  f"(pist basina bitiren: {per_trial})  sure: {total_frames / FPS:.1f} sn")
        elif n_trials > 1:
            per_trial = ", ".join(str(sum(r["finished"] for r in row)) for row in results)
            print(f"[Jenerasyon {self.generation}] en iyi: {best:.1f}  ortalama: {avg:.1f}  "
                  f"tum denemeleri bitiren: {finished}/{n}  (deneme basina bitiren: {per_trial})  "
                  f"sure: {total_frames / FPS:.1f} sn")
        else:
            print(f"[Jenerasyon {self.generation}] en iyi: {best:.1f}  ortalama: {avg:.1f}  "
                  f"bitiren: {finished}/{n}  sure: {total_frames / FPS:.1f} sn")
        from collections import Counter
        why = Counter(r["reason"] or "sure doldu" for row in results for r in row if not r["finished"])
        print("    Elenme (butun denemeler): " + (", ".join(f"{k} {v}" for k, v in why.most_common()) or "-"))
        ts = trial_scores[best_i]
        if n_trials > 1:
            print(f"    En iyi genomun denemeleri: "
                  + " | ".join(f"{nm} {x:.1f}" if self.multi else f"{x:.1f}" for nm, x in zip(short, ts))
                  + f"  -> {('ortalama' if how == 'ortalama' else 'en kotu')} {best:.1f}")
        if uses_efficiency(f):
            effs = [row[best_i]["eff"] for row in results]
            print("    En iyi genomun verimliligi: " + " | ".join(
                f"{nm} " + ("-" if e is None else f"{e[0]:.3f}" + (f" (ham {e[1]:.3f})" if e[1] > 1 else ""))
                for nm, e in zip(short, effs)))
        worst_t = min(range(n_trials), key=lambda t: ts[t])
        best_rec = results[worst_t][best_i]
        if n_trials > 1:
            print(f"    En kotu denemesi ({worst_t + 1}." + (f", {tracks[worst_t].name}" if self.multi else "")
                  + "): " + best_rec["lap_summary"])
        else:
            print("    " + best_rec["lap_summary"])
        print("    " + best_rec["breakdown"])
        fastest = None
        if self.multi:
            # Tur süreleri pistler arası kıyaslanmaz; jenerasyonun en verimli bitirişi yazılır
            done = [(r["eff"][0], nm) for nm, row in zip(short, results) for r in row if r["finished"]]
            if done:
                e, nm = max(done)
                extra["en_iyi_verimlilik"] = f"{e:.4f}"
                print(f"    Jenerasyonun en iyi verimliligi: {e:.3f} ({nm})")
            else:
                print("    Jenerasyonun en iyi verimliligi: - (bitiren yok)")
            extra["pistler"] = " ".join(tr.name for tr in tracks)
        else:
            all_laps = [x for row in results for r in row for x in r["lap_frames"]]
            if all_laps:
                fastest = min(all_laps) / FPS
                self.best_lap = fastest if self.best_lap is None else min(self.best_lap, fastest)
                print(f"    Jenerasyonun en hizli turu: {fastest:.2f} sn  | tum zamanlar: {self.best_lap:.2f} sn")
            else:
                print("    Jenerasyonun en hizli turu: - (tur tamamlayan yok)")

        # --- Kayıt: rekor kırıldıysa ve/veya takvimdeki jenerasyonsa ---
        # car_config ve sprite da saklanır: izleme modu arabayı eğitildiği fizikle sürer
        meta = {"generation": self.generation, "name": f["name"],
                "track": "cok-pist" if self.multi else self.base_track.name,
                "training": self.run_name, "run_id": self.run_id, "max_laps": f["max_laps"], "robustness": robustness_kwargs(f),
                "car_config": self.car_cfg, "car_sprite": f.get("car_sprite")}
        if self.multi:
            meta["tracks"] = [tr.name for tr in tracks]

        # --- Periyodik test (sadece izleme; sonuç seçilime GİRMEZ) ---
        every = int(f.get("test_araligi") or 0)
        if self.test_track and every and self.generation % every == 0:
            extra.update(self.run_test(best_genome, config, meta))

        self.write_csv_row(best, avg, finished, fastest, extra)
        do_val = bool(self.val_every) and self.generation % self.val_every == 0
        do_sel = bool(self.sel_every) and self.generation % self.sel_every == 0
        if do_val or do_sel:
            self.start_validation(best_genome, config, select=do_sel, meta=dict(meta))
        if self.best_ever is None or best > self.best_ever:
            self.best_ever = best
            if self.save_models:
                path = model_io.best_path(self.run_name)
                model_io.save_genome(path, best_genome, reason="rekor", **meta)
                print(f"    Yeni rekor {best:.1f} -> {os.path.relpath(path, BASE_DIR)}")
        if self.save_models and model_io.is_scheduled_generation(self.generation):
            path = model_io.generation_path(self.run_name, self.generation)
            model_io.save_genome(path, best_genome, reason="takvim", **meta)
            print(f"    Takvim kaydi -> {os.path.relpath(path, BASE_DIR)}")

        # --- İzleme: bu jenerasyonun en iyi 5'i, SONRAKİ jenerasyon hesaplanırken tekrar sürülür ---
        auto = int(f.get("izleme_araligi") or 0)
        if self.live_mode:
            self.replay_state = self.pending_replay = None
        elif not self.headless and (self.watch or (auto and self.generation % auto == 0)):
            # Oynayan tekrar varsa bitince bu (en son) jenerasyon gösterilir; aradakiler atlanır
            t = self.generation % n_trials                      # pistler sırayla gösterilsin
            order = sorted(range(n), key=lambda i: -scores[i])[:REPLAY_CARS]
            self.pending_replay = {"generation": self.generation, "track": tracks[t], "seed": self.last_seeds[t],
                                   "genomes": [(genomes[i][1], scores[i]) for i in order], "config": config,
                                   "auto": not self.watch}
        self.generation += 1

    def run_test(self, genome, config, meta):
        """Jenerasyonun en iyi genomunu test pistinde (eğitimde hiç görmediği) N denemeyle sürer.
        Değerlendirme modunun ilk N tohumu kullanılır (aynı başlangıç sapmaları + gürültü), böylece
        sonuçlar değerlendirme moduyla kıyaslanabilir. NEAT'in rastgele sayı durumu korunur."""
        import numpy as np

        import evaluate
        f = self.fit
        n = int(f.get("test_deneme", 20))
        jitter = (float(f.get("start_jitter_px", 10)), float(f.get("start_jitter_deg", 5)))
        noise = float(f.get("sensor_noise", 0.02))
        seeds = [evaluate.BASE_SEED + i for i in range(n)]
        if self.evaluator is not None:      # paralel: 20 deneme işçilere dağılır (sonuç aynı)
            jobs = self.evaluator.submit_checks(genome, [self.test_track.name], seeds, evaluate.LAPS, jitter, noise)
            runs = [j.get() for _, _, j in jobs]
        else:
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            r_state, np_state = random.getstate(), np.random.get_state()
            try:
                runs = [evaluate.run_trial(net, self.test_track, self.car_cfg, evaluate.LAPS, jitter, noise, sd)
                        for sd in seeds]
            finally:
                random.setstate(r_state)
                np.random.set_state(np_state)
        k = sum(r["success"] for r in runs)
        lo, hi = evaluate.wilson_ci(k, n)
        cps = sum(r["cps"] for r in runs) / n
        total = evaluate.LAPS * len(self.test_track.checkpoints)   # test, değerlendirme gibi 3 tur
        from collections import Counter
        reasons = Counter(r["reason"] for r in runs if not r["success"])
        name = self.test_track.name
        print(f"    TEST {name} (gen {self.generation}, egitimde hic gormedi): {k}/{n} basarili = %{100 * k / n:.0f} "
              f"(%95 GA {lo:.0f}-{hi:.0f}), ort. {cps:.1f}/{total} CP, elenme: "
              + (", ".join(f"{a} {b}" for a, b in reasons.most_common()) or "-"))
        if self.save_models:
            path = os.path.join(model_io.training_dir(self.run_name), f"test_gen{self.generation:03d}.pkl")
            model_io.save_genome(path, genome, reason=f"test {name}", test_success=100 * k / n, **meta)
        return {"test_pisti": name, "test_basari_yuzde": f"{100 * k / n:.1f}", "test_ort_cp": f"{cps:.2f}"}

    # --- sabit doğrulama seti ---
    def start_validation(self, genome, config, select=False, meta=None):
        """En iyi genomu doğrulama pistlerinin her birinde N denemeyle sınar (değerlendirme modu kuralları,
        3 tur, ilk N tohum → her seferinde aynı koşullar, jenerasyonlar arası kıyaslanabilir).
        Paralel havuz varsa işler arka plana verilir; eğitim beklemeden sürer, sonuç hazır olunca yazılır."""
        import evaluate
        f = self.fit
        jitter = (float(f.get("start_jitter_px", 10)), float(f.get("start_jitter_deg", 5)))
        noise = float(f.get("sensor_noise", 0.02))
        seeds = [evaluate.BASE_SEED + i for i in range(self.val_trials)]
        names = list(dict.fromkeys(self.val_names + (self.sel_names if select else [])))
        if self.save_models:            # ölçülen genom saklansın (ör. track2'de iyi çıkarsa kaybolmasın)
            path = os.path.join(model_io.training_dir(self.run_name), f"dogrulama_gen{self.generation:03d}.pkl")
            model_io.save_genome(path, genome, reason="dogrulama", **(meta or {}))
        if self.evaluator is not None:
            jobs = self.evaluator.submit_checks(genome, names, seeds, evaluate.LAPS, jitter, noise)
        else:                                # tek çekirdek: hemen, sırayla
            import numpy as np
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            r_state, np_state = random.getstate(), np.random.get_state()
            try:
                jobs = [(tn, sd, evaluate.run_trial(net, self.get_track(tn), self.car_cfg, evaluate.LAPS,
                                                    jitter, noise, sd))
                        for tn in names for sd in seeds]
            finally:
                random.setstate(r_state)
                np.random.set_state(np_state)
        self.pending_checks.append({"generation": self.generation, "jobs": jobs, "t0": time.perf_counter(),
                                    "select": select, "genome": genome if select else None, "meta": meta})
        if self.evaluator is None:
            self.collect_validations()

    def collect_validations(self, block=False):
        """Biten doğrulamaları yazar (terminal + CSV + grafik). block=True: hepsini bekle (eğitim sonu)."""
        import evaluate
        still = []
        for chk in self.pending_checks:
            jobs = chk["jobs"]
            ready = all(not hasattr(j, "ready") or j.ready() for _, _, j in jobs)
            if not ready and not block:
                still.append(chk)
                continue
            runs = [(tn, j.get() if hasattr(j, "ready") else j) for tn, _, j in jobs]   # AsyncResult ya da sonuç
            rows = self.report_validation(chk["generation"], runs, evaluate.LAPS, time.perf_counter() - chk["t0"])
            if chk["select"]:
                self.report_selection(chk, rows)
        self.pending_checks = still

    def report_validation(self, generation, runs, laps, seconds):
        per = {}
        for tn, r in runs:
            per.setdefault(tn, []).append(r)
        rows = []
        for tn, rs in per.items():
            total_cp = laps * len(self.get_track(tn).checkpoints)
            k = sum(r["success"] for r in rs)
            rows.append([generation, tn, len(rs), k, 100.0 * k / len(rs),
                         100.0 * min(1.0, sum(r["cps"] for r in rs) / len(rs) / total_cp)])
        test_name = self.test_track.name if self.test_track else "track2"
        others = [r for r in rows if r[1] != test_name]
        t2 = next((r for r in rows if r[1] == test_name), None)
        avg_s = sum(r[4] for r in others) / len(others) if others else 0.0
        avg_c = sum(r[5] for r in others) / len(others) if others else 0.0
        line = (f"DOGRULAMA (gen {generation}, en iyi genom, {len(rows)} pist x {self.val_trials} deneme, {laps} tur): "
                f"{len(others)} pist ort. basari %{avg_s:.0f}, ort. CP %{avg_c:.0f}"
                + (f" | {test_name} basari %{t2[4]:.0f}, CP %{t2[5]:.0f}" if t2 else ""))
        print("    " + line + f"  ({seconds:.1f} sn arka planda)")
        print("      pist pist (basarili/deneme): " + "  ".join(f"{r[1].split('/')[-1]} {r[3]}/{r[2]}" for r in rows))
        self.last_val_line = line
        if not self.save_models:
            return rows
        path = plot.validation_path(self.run_name)
        new = not os.path.isfile(path)
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(plot.VALIDATION_HEADER)
            for r in rows:
                w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.1f}", f"{r[5]:.1f}"])
        try:
            png = plot.plot_validation(path, title=f"Dogrulama: {self.run_name}", test_track=test_name)
            if png and not self.headless:
                self.val_surface = pygame.image.load(png).convert()
        except Exception as e:                       # grafik hatası eğitimi durdurmasın
            print(f"    (dogrulama grafigi cizilemedi: {e})")
        return rows

    def report_selection(self, chk, rows):
        """Seçim skoru = seçim pistlerinde ortalama başarı (%), eşitlikte ortalama CP (%).
        Daha iyiyse genom best_validated.pkl olarak kaydedilir."""
        sel = [r for r in rows if r[1] in self.sel_names]
        score = sum(r[4] for r in sel) / len(sel)
        cp = sum(r[5] for r in sel) / len(sel)
        g = chk["generation"]
        prev = self.best_validated
        better = prev is None or (score, cp) > (prev[0], prev[1])
        msg = (f"SECIM (gen {g}): {len(sel)} pistte ({', '.join(n.split('/')[-1] for n in self.sel_names)}) "
               f"basari %{score:.1f}, CP %{cp:.1f}")
        if better:
            self.best_validated = (score, cp, g)
            if self.save_models:
                path = model_io.validated_path(self.run_name)
                model_io.save_genome(path, chk["genome"], reason="dogrulama secimi", val_score=score, val_cp=cp,
                                     val_tracks=self.sel_names, **(chk["meta"] or {}))
                msg += f" -> YENI EN IYI, {os.path.relpath(path, BASE_DIR)}"
            else:
                msg += " -> yeni en iyi"
        else:
            msg += f"  (en iyi hala gen {prev[2]}: %{prev[0]:.1f}, CP %{prev[1]:.1f})"
        print("    " + msg)

    def resume_validation_csv(self, done_generations):
        """Devam: doğrulama CSV'sinden checkpoint'ten sonraki jenerasyonları at."""
        path = plot.validation_path(self.run_name)
        if not self.save_models or not os.path.isfile(path):
            return
        with open(path, newline="", encoding="utf-8") as fh:
            raw = list(csv.reader(fh))
        if not raw:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(raw[0])
            w.writerows(r for r in raw[1:] if r and int(r[0]) <= done_generations)

    def drive(self, cars, nets, scale=1.0):
        """Arabaları (aynı anda) sürer; hepsi durunca ya da süre dolunca biter. Dönüş: kare sayısı.
        scale: pist uzunluğuna göre süre ölçeği (max_seconds ve timeout_seconds ile çarpılır)."""
        f = self.fit
        self.cur_max_seconds = f["max_seconds"] * scale
        max_frames = int(self.cur_max_seconds * FPS)
        frame = 0
        last_draw = 0.0
        while frame < max_frames and any(c.alive for c in cars):
            self.handle_events()
            for car, net in zip(cars, nets):
                step_car(car, net, f, scale)
            frame += 1
            if not self.headless:
                now = time.perf_counter()
                if not self.fast:
                    self.draw(cars, frame)
                    self.clock.tick(FPS)
                elif now - last_draw > 0.25:       # hızlı modda saniyede ~4 kez çiz
                    self.draw(cars, frame)
                    last_draw = now
        return frame

    # --- CSV ---
    def csv_header(self):
        return plot.CSV_HEADER + (plot.MULTI_COLUMNS if self.multi else [])

    def start_csv(self):
        """Yeni eğitim: logs/<egitim_adi>_stats.csv dosyasını baştan oluşturur."""
        if not self.save_models:
            return
        os.makedirs(plot.LOGS_DIR, exist_ok=True)
        self.csv_path = plot.stats_path(self.run_name)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(self.csv_header())
        for ext in ("csv", "png"):         # aynı adlı eski eğitimin doğrulama dosyaları karışmasın
            old = plot.validation_path(self.run_name, ext)
            if os.path.isfile(old):
                os.remove(old)

    def resume_csv(self, done_generations):
        """Devam: CSV'den checkpoint'ten SONRAKİ satırları atar (o jenerasyonlar yeniden
        oynanacak, iki kez yazılmasın), geçmişi, rekoru ve en hızlı turu geri yükler.
        Satırlar olduğu gibi korunur (ek sütunlar dahil)."""
        if not self.save_models:
            return
        self.csv_path = plot.stats_path(self.run_name)
        header, body = self.csv_header(), []
        if os.path.isfile(self.csv_path):
            with open(self.csv_path, newline="", encoding="utf-8") as fh:
                raw = list(csv.reader(fh))
            if raw:
                header, body = raw[0], [r for r in raw[1:] if r]
        kept_raw = [r for r in body if int(r[0]) <= done_generations]
        dropped = len(body) - len(kept_raw)
        os.makedirs(plot.LOGS_DIR, exist_ok=True)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(kept_raw)
        kept = plot.read_stats(self.csv_path)
        self.history = [(r["gen"], r["best"], r["avg"]) for r in kept]
        if kept:
            self.best_ever = max(r["best"] for r in kept)
            laps = [r["lap"] for r in kept if r["lap"] is not None]
            self.best_lap = min(laps) if laps else None
        if dropped:
            print(f"    CSV: checkpoint'ten sonraki {dropped} satir silindi (o jenerasyonlar yeniden oynanacak).")
        return kept

    def write_csv_row(self, best, avg, finished, fastest, extra=None):
        if not getattr(self, "csv_path", None):
            return
        row = [self.generation, f"{best:.3f}", f"{avg:.3f}", finished,
               f"{fastest:.3f}" if fastest is not None else ""]
        if self.multi:
            row += [(extra or {}).get(k, "") for k in plot.MULTI_COLUMNS]
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(row)

    # --- çizim ---
    def draw(self, cars, frame):
        f = self.fit
        live = [compute_fitness(c, f) for c in cars]
        best_i = max(range(len(cars)), key=lambda i: live[i])
        best_car = cars[best_i]

        self.track.draw(self.screen, show_checkpoints=self.show_cps, next_cp=best_car.next_cp)
        for i, c in enumerate(cars):
            if c.alive and i != best_i:
                c.draw(self.screen, show_sensors=self.show_sensors)
        best_car.draw(self.screen, show_sensors=self.show_sensors, highlight=True)
        if self.show_ahead and self.car_cfg.get("on_gorus_px"):
            best_car.draw_lookahead(self.screen)

        alive = sum(c.alive for c in cars)
        lines = [
            f"Kisilik: {f['name']}",
            f"Jenerasyon: {self.generation}" + (f"   {self.trial_label}" if self.trial_label else ""),
            f"Hayatta: {alive} / {len(cars)}",
            f"En iyi fitness ({'bu deneme' if self.trial_label else 'bu jen.'}): {live[best_i]:.1f}",
            f"En iyi fitness (tum):     {max(self.best_ever or 0, live[best_i]):.1f}",
            f"Sure: {frame / FPS:5.1f} / {self.cur_max_seconds:.0f} sn",
            "YAVAS CANLI MOD (tek cekirdek)" + (" - seyrek cizim" if self.fast else ""),
            "S: sensor | C: checkpoint | G: grafik | F: seyrek cizim | L: hizli moda don | ESC: bitir",
        ]
        ui.draw_hud(self.screen, [s for s in lines if s])

        # Sağ alt köşede canlı grafik (sadece jenerasyon bitince yeniden oluşturulur)
        if self.show_chart:
            if self.chart_surface is None:
                self.chart_surface = ui.fitness_chart(self.history)
            sw, sh = self.screen.get_size()
            cw, ch = self.chart_surface.get_size()
            self.screen.blit(self.chart_surface, (sw - cw - 10, sh - ch - 10))
        pygame.display.flip()

    # --- ana döngü ---
    def run(self, generations=1000):
        """generations: bu oturumda en fazla kaç jenerasyon oynanacak."""
        if self.resume:
            done, path = model_io.latest_checkpoint(self.run_name)
            if path is None:
                raise ValueError(f"'{self.run_name}' egitiminde checkpoint yok, devam edilemez.")
            pop = TrainingCheckpointer.restore_checkpoint(path, self.neat_config)
            restore_node_indexer(path, pop, self.neat_config)
            self.generation = done + 1
            kept = self.resume_csv(done)
            self.resume_validation_csv(done)
            vpng = plot.validation_path(self.run_name, "png")
            if not self.headless and os.path.isfile(vpng):
                self.val_surface = pygame.image.load(vpng).convert()
            print(f"{self.generation}. jenerasyondan devam ediliyor "
                  f"(checkpoint: {os.path.relpath(path, BASE_DIR)})")
            if kept:
                last = kept[-1]
                print(f"    Kaydedilen son jenerasyon ({last['gen']}): en iyi fitness {last['best']:.1f}, "
                      f"ortalama {last['avg']:.1f}. Ilk jenerasyonun en iyisi buna yakin olmali "
                      f"(elitler degismeden gecti).")
        else:
            pop = neat.Population(self.neat_config)
            self.start_csv()
        checkpointer = None
        if self.save_models:
            os.makedirs(model_io.checkpoints_dir(self.run_name), exist_ok=True)
            checkpointer = TrainingCheckpointer(
                CHECKPOINT_INTERVAL,
                filename_prefix=os.path.join(model_io.checkpoints_dir(self.run_name), model_io.CHECKPOINT_PREFIX))
            # 10'un katlarında kaydetsin (10, 20, 30...), devamda da hizası bozulmasın
            checkpointer.last_generation_checkpoint = (pop.generation // CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL
            pop.add_reporter(checkpointer)
        if self.multi:
            from collections import Counter
            groups = Counter(n.split("/")[0] if "/" in n else n for n in self.pool)
            tests = self.fit.get("test_pistleri", [])
            print(f"Cok pistli egitim: havuzda {len(self.pool)} pist ("
                  + ", ".join(f"{k} {v}" if v > 1 else k for k, v in groups.items())
                  + f"; {', '.join(tests)} havuzda YOK), her jenerasyonda "
                  f"{self.fit.get('deneme_sayisi', 1)} farkli pist | NEAT: {os.path.basename(self.neat_path)} "
                  f"(populasyon {self.neat_config.pop_size})")
        if self.test_track:
            print(f"Test pisti: {self.test_track.name} (egitim havuzunda YOK, kontrol edildi) | her "
                  f"{self.fit.get('test_araligi')} jenerasyonda en iyi genom {self.fit.get('test_deneme', 20)} denemeyle")
        if self.sel_every:
            bv = (f" | su anki en iyi: gen {self.best_validated[2]} (%{self.best_validated[0]:.1f})"
                  if self.best_validated else "")
            print(f"Kayit secimi: her {self.sel_every} jenerasyonda en iyi genom {len(self.sel_names)} pistte "
                  f"(test pisti haric) -> en yuksek skor models/{self.run_name}/best_validated.pkl{bv}")
        if self.val_every:
            print(f"Dogrulama seti: {len(self.val_names)} sabit pist ({', '.join(n.split('/')[-1] for n in self.val_names)}), "
                  f"her {self.val_every} jenerasyonda en iyi genom pist basina {self.val_trials} deneme, 3 tur "
                  f"(arka planda) -> logs/{self.run_name}_dogrulama.png")
        if uses_efficiency(self.fit):
            print(f"Fitness: checkpoint x{self.fit['checkpoint_weight']:g} + yaklasma x{self.fit['approach_weight']:g} + "
                  f"tur x{self.fit['lap_weight']:g} + verimlilik x{self.fit['verimlilik_weight']:g} (sadece bitirenler)")
        ahead = self.car_cfg.get("on_gorus_px") or []
        print(f"Ag girisi: {input_count(self.car_cfg)} ({len(self.car_cfg['sensor_angles_deg'])} sensor + hiz"
              + (" + yon sin/cos" if self.car_cfg.get("yon_girdisi") else "")
              + (f" + on gorus {'/'.join(str(d) for d in ahead)} px" if ahead else "") + f") | NEAT num_inputs "
              f"{self.neat_config.genome_config.num_inputs} | ters yon kontrolu: "
              + (f"ACIK ({self.fit['ters_yon_saniye']:g} sn'de {self.fit.get('ters_yon_px', 30):g} px geri "
                 f"veya onceki checkpoint'i ters gecmek -> deneme biter)" if self.fit.get("ters_yon_saniye")
                 else "kapali"))
        rk = robustness_kwargs(self.fit)
        print(f"Egitim: {self.run_name} | kisilik {self.fit['name']} | max tur {self.fit['max_laps']} | "
              f"baslangic sapmasi: {'±%gpx ±%gderece' % rk['start_jitter'] if any(rk['start_jitter']) else 'kapali'} | "
              f"sensor gurultusu: {'%g' % rk['sensor_noise'] if rk['sensor_noise'] else 'kapali'}")
        n_trials, how, _ = trial_plan(self.fit, self.run_id, self.generation)
        print(f"Coklu deneme: {n_trials} deneme/genom, birlestirme: {how}"
              + ("" if "deneme_sayisi" in self.fit else " (eski davranis: her araba kendi rastgele baslangici)"))
        nw = worker_count(self.fit)
        if nw > 1:
            os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"        # işçiler pygame karşılamasını basmasın
            self.evaluator = TrainingEvaluator(nw, self.fit, self.car_cfg, self.neat_path)
        auto = int(self.fit.get("izleme_araligi") or 0)
        print(f"Hiz: {'paralel, ' + str(nw) + ' cekirdek' if nw > 1 else 'tek cekirdek'} | egitim turu {self.fit['max_laps']}"
              + (f" | otomatik izleme her {auto} jenerasyonda" if auto and not self.headless else "")
              + ("" if self.headless else " | W: izleme, L: yavas canli mod"))
        try:
            pop.run(self.eval_genomes, generations)
        except StopTraining:
            print("Egitim kullanici tarafindan durduruldu.")
            if self.evaluator:
                self.evaluator.terminate()
        finally:
            if self.evaluator:
                if self.pending_checks and not self.evaluator._closed:
                    print("    Bekleyen dogrulama tamamlaniyor...")
                    self.collect_validations(block=True)
                self.pending_checks = []
                self.evaluator.close()
                self.evaluator = None
        # Nasıl biterse bitsin, kaldığı yeri kaydet: bir sonraki "Devam et" buradan sürer.
        # pop.generation = henüz yarışmamış jenerasyon (0'dan sayılır) = tamamlanan jenerasyon sayısı.
        if checkpointer and pop.generation > 0:
            checkpointer.save_checkpoint(self.neat_config, pop.population, pop.species, pop.generation)
        # Eğitim nasıl biterse bitsin (sınır, ESC, pencere kapatma) grafiği çiz
        if self.csv_path and self.history:
            png = plot.plot_stats(self.csv_path, title=f"Egitim: {self.run_name} "
                                                         f"({self.fit['name']}, "
                                                         f"{'cok pist' if self.multi else self.base_track.name})")
            print(f"Istatistikler: {os.path.relpath(self.csv_path, BASE_DIR)}  |  "
                  f"Grafik: {os.path.relpath(png, BASE_DIR)}")
        return pop.best_genome


def run_training(track, run_name, fitness_path=None, generations=1000, resume=False, like=None, fast=False,
                 changes=None):
    """Eğitim menüsünden çağrılır. Dönüş: 'menu' veya 'quit'."""
    trainer = Trainer(track, run_name, fitness_path, resume=resume, like=like, changes=changes)
    trainer.fast = trainer.fast or fast
    trainer.run(generations)
    return "quit" if trainer.quit_requested else "menu"


if __name__ == "__main__":
    import argparse
    from track import Track

    ap = argparse.ArgumentParser(description="NEAT egitimi")
    ap.add_argument("--track", default="track1")
    ap.add_argument("--fitness", default=None, help="fitness ayar dosyasi (varsayilan fitness_config.json)")
    ap.add_argument("--generations", type=int, default=1000, help="bu oturumda en fazla jenerasyon")
    ap.add_argument("--name", default=None, help="yeni egitimin adi (models/<ad>/)")
    ap.add_argument("--resume", default=None, help="devam edilecek egitimin adi")
    ap.add_argument("--like", default=None, help="yeni egitim: fizik/fitness ayarlarini bu egitimden kopyala")
    ap.add_argument("--headless", action="store_true", help="pencere acmadan calis (test)")
    a = ap.parse_args()
    if not (a.name or a.resume):
        ap.error("--name <yeni_egitim> veya --resume <egitim_adi> ver")
    if a.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    t = Track(a.track)
    if a.headless:
        pygame.display.set_mode((1, 1))
    Trainer(t, a.resume or a.name, a.fitness, resume=bool(a.resume), headless=a.headless,
            like=a.like).run(a.generations)
    pygame.quit()
