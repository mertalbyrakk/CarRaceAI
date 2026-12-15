"""Rastgele pist üretici.

Her pist:
  1. 8-14 kontrol noktası: merkez etrafında açıya göre sıralı, merkeze uzaklıkları rastgele.
     Birkaç nokta içeri çekilir → içe kıvrılan, yani ters yöne dönen virajlar oluşur.
  2. Noktalardan kapalı Catmull-Rom spline → eşit aralıklı (6 px) orta çizgi.
  3. Zorluk sınıfı (TIERS): %30 yumuşak, %40 orta, %30 zor (track2 kadar). Sınıf; genişlik aralığını,
     en dar viraj yarıçapı aralığını, uzunluk aralığını ve görsel boyutunu belirler. Hiçbir pist arabanın
     fizikten hesaplanan en dar dönüş yarıçapının (car_min_turn_radius, ~34 px) + 4 px altına inmez.
  4. Onarım: en dar viraj sınıfın alt sınırından darsa SADECE o bölge adım adım düzleştirilir
     (yerel Gauss). Böylece sivri köşeli adaylar çöpe gitmez, pistin geri kalanı ve uzunluğu korunur.
  5. Kontroller (biri tutmazsa aday reddedilir, sebebi terminale yazılır):
       kenar        : pist görselin dışına taşmasın
       uzunluk      : çok kısa / çok uzun olmasın
       keskin viraj : viraj yarıçapı >= genişlik/2 + pay (iç kenar katlanmasın, araba dönebilsin)
       kesisme      : orta çizgi kendini kesmesin
       yol temasi   : pistin iki ayrı parçası arasında en az WALL_GAP px duvar olsun
                      (OpenCV distanceTransform ile: her yol kenarının WALL_GAP/2 dışındaki
                      noktadan en yakın yola uzaklık WALL_GAP/2 olmalı; daha azsa başka yol çok yakın)
       tek yonlu    : hem sağa hem sola belirgin viraj olsun
       surus testi  : orta çizgiyi takip eden kural tabanlı otopilot (yapay zeka değil) 1 tur atabilsin
  6. Bir pist için 200 aday tutmazsa kurallar bir kademe gevşetilir (terminale yazılır).
  7. Çıktı (track1 ile aynı format): collision_mask.png, track.json, track_bg.png

Kullanım:
    python trackgen.py --count 1                    # tek pist (süre ölçümü)
    python trackgen.py --count 50 --seed 1          # tracks/generated/g001..g050 + onizleme.png
"""
import json
import math
import os
import shutil
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GEN_DIR = os.path.join(BASE_DIR, "tracks", "generated")
CANVAS = 1254                 # temel görsel boyutu (track1/track2 ile aynı).
# Uzun pistler daha büyük görsele çizilir (sınıfın "canvas" çarpanı). Fizik ve sensörler piksel cinsinden
# çalıştığı için bu arabayı değiştirmez: yol genişliği, viraj yarıçapı, sensör menzili aynı px kalır;
# pencere zaten her pisti ~900 px'e ölçekleyerek çizer.
STEP = 6.0                    # orta çizgi örnekleme aralığı (px)
N_CHECKPOINTS = 15
BORDER = 30                   # yol kenarı ile görsel kenarı arası en az
TURN_SAFETY = 4               # her pistin en dar virajı >= arabanın min dönüş yarıçapı + bu (px)
TRIES_PER_LEVEL = 200         # bir pist için bu kadar aday tutmazsa kurallar gevşer

# Zorluk sınıfları (track2 ölçüleri: uzunluk 4307 px, en dar viraj 41 px, 9 viraj, genişlik 85).
#   radius: en dar viraj yarıçapı bu aralıkta olmalı. Alt sınır None → genişlik/2 + 25 (iç kenar düzgün).
#           Hiçbir pist arabanın min dönüş yarıçapı + TURN_SAFETY'nin altına inmez.
#   pulls : içeri çekilen kontrol noktası oranı ve ne kadar çekildiği (daha çok/derin → daha çok ters viraj, daha uzun)
TIERS = {
    "yumusak": {"share": 0.30, "width": (80, 150), "points": (8, 12), "radii": (300, 570),
                "pulls": (0.25, (0.40, 0.70)), "radius": (None, None), "length": (2200, 3800), "canvas": (1.0, 1.15)},
    "orta":    {"share": 0.40, "width": (80, 130), "points": (9, 13), "radii": (350, 560),
                "pulls": (0.35, (0.30, 0.60)), "radius": (58, 95), "length": (2600, 4500), "canvas": (1.0, 1.3)},
    "zor":     {"share": 0.30, "width": (80, 110), "points": (10, 14), "radii": (400, 560),
                "pulls": (0.40, (0.15, 0.50)), "radius": (0, 50), "length": (3300, 6000), "canvas": (1.15, 1.45)},
    # Geniş yol ama çok keskin V / firkete virajlar (iç kenar sivri köşe olur). Varsayılan dağılımda yok
    # (share 0); "python trackgen.py --keskin" ile tracks/keskin/ altına üretilir.
    "genis_keskin": {"share": 0.0, "width": (120, 150), "points": (10, 14), "radii": (420, 570),
                     "pulls": (0.50, (0.12, 0.45)), "radius": (0, 50), "length": (3200, 6500),
                     "canvas": (1.25, 1.5), "min_sharp": 3},
}

# Gevşetme kademeleri: 200 denemede pist çıkmazsa bir sonrakine geçilir.
RULE_LEVELS = [
    {"wall_gap": 40, "length_scale": 1.00, "radius_slack": 0},
    {"wall_gap": 30, "length_scale": 0.92, "radius_slack": 5},
    {"wall_gap": 24, "length_scale": 0.85, "radius_slack": 10},
    {"wall_gap": 18, "length_scale": 0.78, "radius_slack": 15},
]
SOFT_MARGIN = 25              # yumuşak pist: en dar viraj >= genişlik/2 + bu


# ---------------------------------------------------------------- geometri
def catmull_rom_closed(pts, per_seg=40):
    """Kapalı Catmull-Rom eğrisi: kontrol noktalarının hepsinden geçen yumuşak çizgi (vektörel)."""
    t = np.linspace(0, 1, per_seg, endpoint=False)[None, :, None]
    p0, p1, p2, p3 = (np.roll(pts, k, axis=0)[:, None, :] for k in (1, 0, -1, -2))
    out = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
    return out.reshape(-1, 2)


def resample_closed(pts, step=STEP):
    """Kapalı çizgiyi eşit aralıklı noktalara böler. Dönüş: (noktalar, toplam uzunluk)."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    s = np.linspace(0, total, max(3, round(total / step)), endpoint=False)   # son nokta ilkini tekrarlamasın
    return np.stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])], axis=1), total


def smooth_closed(pts, sigma=6):
    """Kapalı çizgiye Gauss düzleştirme (sigma nokta cinsinden)."""
    k = np.arange(-3 * sigma, 3 * sigma + 1)
    g = np.exp(-k ** 2 / (2 * sigma * sigma))
    g /= g.sum()
    pad = 3 * sigma
    return np.stack([np.convolve(np.concatenate([pts[-pad:, i], pts[:, i], pts[:pad, i]]), g, "valid")
                     for i in (0, 1)], axis=1)


def signed_radius(pts, k=5):
    """Her noktada eğrilik yarıçapı (işaretli: + saat yönü, - tersi), i-k, i, i+k noktalarından."""
    a, b, c = np.roll(pts, k, axis=0), pts, np.roll(pts, -k, axis=0)
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])
    with np.errstate(divide="ignore"):
        r = ab * bc * ca / (2 * np.abs(cross))
    return np.sign(cross) * np.minimum(r, 1e6)


def normals(pts):
    d = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d, np.stack([-d[:, 1], d[:, 0]], axis=1)


def self_intersects(pts, every=3):
    """Orta çizgi kendini kesiyor mu? (seyreltilmiş parçalarla, vektörel segment kesişimi)"""
    p = pts[::every]
    a, b = p, np.roll(p, -1, axis=0)
    n = len(p)

    def orient(p1, p2, q):
        return (p2[..., 0] - p1[..., 0]) * (q[..., 1] - p1[..., 1]) - (p2[..., 1] - p1[..., 1]) * (q[..., 0] - p1[..., 0])

    A, B = a[:, None, :], b[:, None, :]
    C, D = a[None, :, :], b[None, :, :]
    hit = (orient(A, B, C) * orient(A, B, D) < 0) & (orient(C, D, A) * orient(C, D, B) < 0)
    idx = np.arange(n)
    near = np.abs(idx[:, None] - idx[None, :])
    hit &= np.minimum(near, n - near) > 1                  # komşu parçalar sayılmaz
    return bool(hit.any())


def car_min_turn_radius(car_cfg=None):
    """Arabanın fizikten hesaplanan en dar dönüş yarıçapı (px).
    Her karede açı turn_rate x grip kadar döner, grip = min(1, hız / full_turn_speed).
    Yarıçap = hız / açısal hız. hız <= full_turn_speed iken: full_turn_speed / turn_rate(radyan) (sabit);
    daha hızlıyken hız / turn_rate(radyan) (büyür). En küçüğü ilk durum."""
    from car import load_car_config
    p = car_cfg or load_car_config()
    return p["full_turn_speed"] / math.radians(p["turn_rate"])


CORNER_RADIUS = 250           # viraj sayarken: yarıçapı bundan küçük kesintisiz bölüm...
CORNER_MIN_TURN = 30          # ...en az bu kadar derece dönüyorsa bir viraj
SHARP_TURN = 120              # bu kadar derece ve üstü dönen viraj = keskin (V / firkete)


def track_stats(centerline, width=None):
    """Pist istatistikleri (şekil değil): uzunluk, en küçük viraj yarıçapı, viraj sayısı (sağ/sol)."""
    pts, length = resample_closed(np.asarray(centerline, float))
    pts = smooth_closed(pts, 2)                              # elle çizilmiş orta çizgideki pikselli titremeyi al
    r = signed_radius(pts)
    tan, _ = normals(pts)
    heading = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    dturn = np.degrees(np.diff(np.concatenate([heading, heading[:1] + (heading[-1] - heading[0] + np.diff(heading).mean())])))
    tight = np.where(np.abs(r) < CORNER_RADIUS, np.sign(r), 0)
    # Kesintisiz aynı işaretli bölümleri bul (kapalı çizgi: başlangıcı virajsız bir yere kaydır)
    if (tight != 0).all():
        start = 0
    else:
        start = int(np.argmax(tight == 0))
    tight, dturn = np.roll(tight, -start), np.roll(dturn, -start)
    corners = {"sag": 0, "sol": 0}
    sharp = 0
    i, n = 0, len(tight)
    while i < n:
        if tight[i] == 0:
            i += 1
            continue
        j = i
        while j < n and tight[j] == tight[i]:
            j += 1
        if abs(dturn[i:j].sum()) >= CORNER_MIN_TURN:
            corners["sag" if tight[i] > 0 else "sol"] += 1
        if abs(dturn[i:j].sum()) >= SHARP_TURN:
            sharp += 1
        i = j
    return {"length": float(length), "min_radius": float(np.abs(r).min()), "corners": corners["sag"] + corners["sol"],
            "right": corners["sag"], "left": corners["sol"], "sharp": sharp, "width": width}


# ---------------------------------------------------------------- çizim (OpenCV)
def ipts(pts):
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def render_mask(pts, width, size):
    """Beyaz = yol. cv2.polylines kalın çizgi (yuvarlak birleşimli) ile tek çağrıda."""
    img = np.zeros((size, size), np.uint8)
    cv2.polylines(img, [ipts(pts)], True, 255, thickness=int(round(width)), lineType=cv2.LINE_8)
    return img


def road_contact(mask, pts, width, wall_gap):
    size = mask.shape[0]
    """Yol teması (distanceTransform): duvar pikselleri için en yakın yola uzaklık hesaplanır.
    Her orta çizgi noktasının iki yanında, yol kenarından wall_gap/2 dışarıdaki nokta yokladığında
    en yakın yol wall_gap/2 uzakta olmalı (kendi kenarı). Daha yakınsa orada pistin BAŞKA bir parçası
    var demektir → iki yol arasında wall_gap'ten az duvar kalmış.
    İstisna: dar virajın İÇ tarafındaki yoklama noktası kendi yolumuzun üstüne düşer (iç kenar sivrilir);
    yarıçapı yoklama mesafesinden küçük virajların iç tarafı (ve çevresi) yoklanmaz."""
    dt = cv2.distanceTransform(np.where(mask > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    _, nrm = normals(pts)                                    # nrm = yolun sağ tarafı (y aşağı)
    off = width / 2 + wall_gap / 2
    r = signed_radius(pts)                                   # + = sağa dönüş (iç taraf = sağ)
    w = int(off * 1.6 / STEP) + 1
    kernel = np.ones(2 * w + 1)

    def near_tight(side_mask):
        hits = np.convolve(np.concatenate([side_mask[-w:], side_mask, side_mask[:w]]).astype(float), kernel, "valid")
        return hits > 0

    tight = np.abs(r) < off + 5
    skip_right = near_tight(tight & (r > 0))
    skip_left = near_tight(tight & (r < 0))
    probes = np.concatenate([(pts + nrm * off)[~skip_right], (pts - nrm * off)[~skip_left]])
    if len(probes) == 0:
        return False
    xi = np.clip(np.round(probes[:, 0]).astype(int), 0, size - 1)
    yi = np.clip(np.round(probes[:, 1]).astype(int), 0, size - 1)
    return float(dt[yi, xi].min()) < wall_gap / 2 - 2.5


def render_background(pts, width, start_cp, rng, size):
    """Basit arka plan: dokulu çim, kenar bandı, asfalt, kesik orta çizgi, damalı start."""
    noise = rng.integers(-10, 11, (size // 6 + 1, size // 6 + 1, 1))
    small = np.clip(np.concatenate([30 + noise, 70 + 2 * noise, 28 + noise], axis=2), 0, 255).astype(np.uint8)
    img = cv2.resize(small, (size, size), interpolation=cv2.INTER_NEAREST)   # BGR
    p = ipts(pts)
    cv2.polylines(img, [p], True, (40, 95, 120), int(width + 12), cv2.LINE_AA)       # kenar bandı
    cv2.polylines(img, [p], True, (58, 54, 52), int(width), cv2.LINE_AA)             # asfalt
    dashes = [p[i:i + 5] for i in range(0, len(p) - 5, 9)]
    cv2.polylines(img, dashes, False, (200, 200, 200), 2, cv2.LINE_AA)               # orta çizgi
    (ax, ay), (bx, by) = start_cp
    for k in range(12):
        t0, t1 = k / 12, (k + 1) / 12
        cv2.line(img, (int(ax + (bx - ax) * t0), int(ay + (by - ay) * t0)),
                 (int(ax + (bx - ax) * t1), int(ay + (by - ay) * t1)),
                 (240, 240, 240) if k % 2 else (20, 20, 20), 8)
    return img


def save_background(path, img, max_side=1000):
    """Arka plan sadece görüntüdür (pencere pisti ~900 px'e ölçekler): en fazla 1000 px JPG olarak saklanır.
    Çarpışma maskesi tam boyut PNG kalır; fizik bundan etkilenmez."""
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise IOError(f"JPG yazilamadi: {path}")
    buf.tofile(path)


def save_png(path, img):
    """cv2.imwrite Windows'ta Türkçe karakterli yollarda sorun çıkarabildiği için encode + tofile."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"PNG yazilamadi: {path}")
    buf.tofile(path)


# ---------------------------------------------------------------- aday üretimi
def radius_window(tier, width, rules, floor):
    """Bu sınıf ve genişlik için en dar virajın izinli aralığı (alt, üst)."""
    lo, hi = TIERS[tier]["radius"]
    lo = width / 2 + SOFT_MARGIN if lo is None else lo
    lo = max(lo - rules["radius_slack"], floor)
    hi = None if hi is None else hi + rules["radius_slack"]
    return lo, hi


def local_repair(pts, need, iters=60):
    """Sadece fazla keskin yerleri (ve çevresini) düzleştirir; pistin geri kalanı ve uzunluğu korunur."""
    w = 8
    for _ in range(iters):
        bad = np.abs(signed_radius(pts)) < need
        if not bad.any():
            break
        near = np.convolve(np.concatenate([bad[-w:], bad, bad[:w]]).astype(float), np.ones(2 * w + 1), "valid") > 0
        pts, _ = resample_closed(np.where(near[:, None], smooth_closed(pts, 3), pts))
    return resample_closed(pts)


def random_centerline(rng, tier, width, rules, floor):
    """Dönüş: (noktalar, uzunluk, kontrol noktası sayısı, görsel boyutu)."""
    T = TIERS[tier]
    scale = rng.uniform(*T["canvas"])
    size = int(round(CANVAS * scale))
    n = int(rng.integers(T["points"][0], T["points"][1] + 1))
    base = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ang = base + rng.uniform(-0.3, 0.3, n) * (2 * math.pi / n)
    rad = rng.uniform(*T["radii"], n) * scale
    share, depth = T["pulls"]
    for i in rng.choice(n, size=max(1, round(n * share)), replace=False):   # içeri çekilen → ters virajlar
        rad[i] *= rng.uniform(*depth)
    center = size / 2 + rng.uniform(-20, 20, 2)
    ctrl = np.stack([center[0] + rad * np.cos(ang), center[1] + rad * np.sin(ang)], axis=1)
    pts, _ = resample_closed(catmull_rom_closed(ctrl))
    # Onarım: sadece en dar virajlar, sınıfın alt sınırına gelene kadar yerel olarak düzleştirilir.
    # Durduğu anda en dar viraj alt sınırın hemen üstündedir → zor pistler track2'ye yakın yarıçapta kalır.
    pts, length = local_repair(pts, radius_window(tier, width, rules, floor)[0])
    return pts, length, n, size


def check(pts, length, width, tier, rules, floor, size):
    """Dönüş: (None, maske) geçerliyse, yoksa (ret sebebi, None)."""
    half = width / 2
    if pts.min() < half + BORDER or pts.max() > size - half - BORDER:
        return "kenar", None
    lmin, lmax = TIERS[tier]["length"]
    lmin *= rules["length_scale"]
    if not lmin <= length <= lmax:
        return f"uzunluk ({length:.0f} px, izin {lmin:.0f}-{lmax})", None
    r = signed_radius(pts)
    lo, hi = radius_window(tier, width, rules, floor)
    rmin = float(np.abs(r).min())
    if rmin < lo:
        return f"keskin viraj (yaricap {rmin:.0f} < {lo:.0f} px)", None
    if hi is not None and rmin > hi:
        return f"sinifa gore fazla yumusak (en dar {rmin:.0f} > {hi:.0f} px)", None
    if self_intersects(pts):
        return "kesisme", None
    mask = render_mask(pts, width, size)
    if road_contact(mask, pts, width, rules["wall_gap"]):
        return "yol temasi", None
    st = track_stats(pts)                                  # özetteki viraj sayımıyla aynı tanım
    if st["right"] < 1 or st["left"] < 1:
        return f"tek yonlu ({st['right']} sag/{st['left']} sol viraj)", None
    need_sharp = TIERS[tier].get("min_sharp", 0)
    if st["sharp"] < need_sharp:
        return f"az keskin viraj ({st['sharp']} < {need_sharp} tane >= {SHARP_TURN} derece)", None
    return None, mask


def choose_start(pts):
    """En düz yer: eğriliği en düşük 30 noktalık pencerenin ortası."""
    inv = 1 / np.abs(signed_radius(pts))
    win = 30
    score = np.convolve(np.concatenate([inv, inv[:win]]), np.ones(win), "valid")[:len(pts)]
    return (int(np.argmin(score)) + win // 2) % len(pts)


def build_track(pts, width):
    """Başlangıç + 15 eşit aralıklı checkpoint. Dönüş: (kaydırılmış noktalar, json parçası)."""
    pts = np.roll(pts, -choose_start(pts), axis=0)          # indeks 0 = start/finish
    tan, nrm = normals(pts)
    n = len(pts)
    half = width / 2 + 12                                    # checkpoint çizgisi duvara biraz taşsın
    cps = []
    for j in range(N_CHECKPOINTS):
        i = round(j * n / N_CHECKPOINTS) % n
        a, b = pts[i] + nrm[i] * half, pts[i] - nrm[i] * half
        cps.append([[round(float(a[0]), 1), round(float(a[1]), 1)], [round(float(b[0]), 1), round(float(b[1]), 1)]])
    ang = math.degrees(math.atan2(tan[0, 1], tan[0, 0]))
    every = max(1, round(16 / STEP))                         # centerline'ı ~16 px aralıkla sakla
    return pts, {
        "start": {"x": round(float(pts[0, 0]), 1), "y": round(float(pts[0, 1]), 1), "angle_deg": round(ang, 1)},
        "checkpoints": cps,
        "centerline": [[round(float(x), 1), round(float(y), 1)] for x, y in pts[::every]],
    }


# ---------------------------------------------------------------- sürüş testi
def autopilot_lap(track_name, speed_cap=8.0):
    """Orta çizgiyi takip eden kural tabanlı sürücü 1 tur atabiliyor mu? Dönüş: (başarılı, açıklama)."""
    from car import Car, load_car_config
    from track import Track

    t = Track(track_name)
    car = Car(t, config=load_car_config())
    cl = np.array(t.centerline)
    rad = np.abs(signed_radius(cl, k=2))
    n = len(cl)
    for _ in range(60 * 90):
        i = int(np.argmin(np.hypot(cl[:, 0] - car.x, cl[:, 1] - car.y)))
        tx, ty = cl[(i + 3 + int(car.speed * 0.8)) % n]
        err = (math.degrees(math.atan2(ty - car.y, tx - car.x)) - car.angle + 180) % 360 - 180
        ahead = rad[(i + np.arange(12)) % n].min()
        target = min(speed_cap, max(2.5, ahead / 25))
        car.update(1.0 if car.speed < target else -0.6, max(-1.0, min(1.0, err / 12)))
        if not car.alive:
            return False, f"otopilot carpti ({car.cps_passed}. checkpoint)"
        if car.laps >= 1:
            return True, f"otopilot turu {car.frames / 60:.1f} sn"
    return False, "otopilot tur bitiremedi"


# ---------------------------------------------------------------- ana akış
def make_one(rng, folder, name, tier="orta", verbose=True):
    """Verilen zorlukta tek pist üretir ve klasöre yazar. Dönüş: bilgi sözlüğü."""
    t0 = time.perf_counter()
    floor = car_min_turn_radius() + TURN_SAFETY             # hiçbir viraj bundan dar olamaz
    tries, level = 0, 0
    while True:
        tries += 1
        if tries > TRIES_PER_LEVEL * (level + 1) and level < len(RULE_LEVELS) - 1:
            level += 1
            if verbose:
                print(f"  {name}: {TRIES_PER_LEVEL * level} denemede bulunamadi -> kurallar gevsetiliyor "
                      f"(kademe {level}: {RULE_LEVELS[level]})")
        rules = RULE_LEVELS[level]
        wmin, wmax = TIERS[tier]["width"]
        width = float(rng.integers(wmin, wmax + 1))
        pts, length, n_ctrl, size = random_centerline(rng, tier, width, rules, floor)
        if rng.random() < 0.5:
            pts = pts[::-1].copy()                           # yarış yönü de rastgele
        why, mask = check(pts, length, width, tier, rules, floor, size)
        if why is None:
            pts, data = build_track(pts, width)
            os.makedirs(folder, exist_ok=True)
            st = track_stats(pts, width)
            info = {"zorluk": tier, "canvas": size, "tries": tries, "rule_level": level, "control_points": n_ctrl,
                    "length_px": round(length, 1), "min_radius_px": round(float(np.abs(signed_radius(pts)).min()), 1),
                    "corners": st["corners"], "right": st["right"], "left": st["left"], "sharp": st["sharp"]}
            with open(os.path.join(folder, "track.json"), "w", encoding="utf-8") as fh:
                json.dump({"image": "track_bg.jpg", "image_size": [size, size],
                           "collision_mask": "collision_mask.png", "mask_rule": "white = road (drivable), black = wall",
                           "track_width": width, **data, "generated": info}, fh, indent=1)
            save_png(os.path.join(folder, "collision_mask.png"), mask)
            save_background(os.path.join(folder, "track_bg.jpg"), render_background(pts, width, data["checkpoints"][0], rng, size))
            ok, msg = autopilot_lap(os.path.relpath(folder, os.path.join(BASE_DIR, "tracks")))
            if ok:
                info.update(width=width, msg=msg, seconds=time.perf_counter() - t0)
                if verbose:
                    print(f"  {name} [{tier}]: TAMAM deneme {tries}, genislik {width:.0f} px, uzunluk {length:.0f} px, "
                          f"en dar viraj {info['min_radius_px']:.0f} px, {info['corners']} viraj "
                          f"({info['right']} sag/{info['left']} sol, {info['sharp']} keskin), {msg}, {info['seconds']:.2f} sn")
                return info
            why = f"surus testi ({msg})"
        if verbose:
            print(f"  {name} [{tier}] deneme {tries}: reddedildi - {why}")


def generate(count=50, seed=1, out_dir=GEN_DIR, verbose=True, prefix="g", only_tier=None):
    import pygame
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()                                            # sürüş testi Track/Car (pygame) kullanır
    rng = np.random.default_rng(seed)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    # Zorluk dağılımı (%30 yumuşak, %40 orta, %30 zor), sırası karıştırılır
    tiers = []
    for t, T in TIERS.items():
        tiers += [t] * round(T["share"] * count)
    tiers = (tiers + ["orta"] * count)[:count]
    if only_tier:
        tiers = [only_tier] * count
    rng.shuffle(tiers)
    t0 = time.perf_counter()
    made = []
    for k in range(count):
        name = f"{prefix}{k + 1:03d}"
        made.append((name, make_one(rng, os.path.join(out_dir, name), name, tiers[k], verbose)))
    if verbose:
        total = time.perf_counter() - t0
        print(f"{count} pist {total:.1f} sn'de uretildi (pist basina ort. {total / count:.2f} sn, "
              f"toplam {sum(i['tries'] for _, i in made)} aday).")
    return made


def contact_sheet(out_dir=GEN_DIR, cols=10, thumb=180):
    """Bütün üretilmiş pistlerin küçük resimleri tek görselde (başlangıç yönü pembe ok)."""
    names = sorted(d for d in os.listdir(out_dir) if os.path.isfile(os.path.join(out_dir, d, "track.json")))
    rows = math.ceil(len(names) / cols)
    sheet = np.full((rows * (thumb + 18), cols * thumb, 3), 18, np.uint8)
    for k, name in enumerate(names):
        with open(os.path.join(out_dir, name, "track.json"), encoding="utf-8") as fh:
            d = json.load(fh)
        s = (thumb - 4) / d.get("image_size", [CANVAS])[0]
        img = cv2.imdecode(np.fromfile(os.path.join(out_dir, name, d.get("image", "track_bg.jpg")), np.uint8),
                           cv2.IMREAD_COLOR)
        x, y = (k % cols) * thumb, (k // cols) * (thumb + 18)
        sheet[y + 2:y + thumb - 2, x + 2:x + thumb - 2] = cv2.resize(img, (thumb - 4, thumb - 4),
                                                                     interpolation=cv2.INTER_AREA)
        sx, sy = x + 2 + d["start"]["x"] * s, y + 2 + d["start"]["y"] * s
        a = math.radians(d["start"]["angle_deg"])
        cv2.arrowedLine(sheet, (int(sx), int(sy)), (int(sx + 18 * math.cos(a)), int(sy + 18 * math.sin(a))),
                        (220, 0, 255), 2, cv2.LINE_AA, tipLength=0.4)
        g = d["generated"]
        label = f"{name} {g.get('zorluk', '')[:3]} w{d['track_width']:.0f} r{g['min_radius_px']:.0f} L{g['length_px'] / 1000:.1f}k"
        color = {"yumusak": (120, 220, 120), "orta": (80, 200, 255), "zor": (110, 110, 255),
                 "genis_keskin": (255, 120, 255)}.get(g.get("zorluk"),
                                                                                             (230, 230, 230))
        cv2.putText(sheet, label, (x + 4, y + thumb + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)
    path = os.path.join(out_dir, "onizleme.jpg")
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    buf.tofile(path)
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Rastgele pist uretici")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keskin", action="store_true",
                    help="genis yol + cok keskin V/firkete viraj: tracks/keskin/k001..")
    ap.add_argument("--dogrulama", action="store_true",
                    help="dogrulama seti: tracks/validation/v001.. (egitim havuzuna girmez)")
    a = ap.parse_args()
    if a.keskin:
        out = os.path.join(BASE_DIR, "tracks", "keskin")
        generate(a.count, a.seed, out_dir=out, prefix="k", only_tier="genis_keskin")
        print("Onizleme:", os.path.relpath(contact_sheet(out, cols=5), BASE_DIR))
    elif a.dogrulama:
        out = os.path.join(BASE_DIR, "tracks", "validation")
        generate(a.count, a.seed, out_dir=out, prefix="v")
        print("Onizleme:", os.path.relpath(contact_sheet(out, cols=5), BASE_DIR))
    else:
        generate(a.count, a.seed)
        print("Onizleme:", os.path.relpath(contact_sheet(), BASE_DIR))
