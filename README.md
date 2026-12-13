# CarRaceAI

Arabaların bir pistte kendi kendine sürmeyi **NEAT** (sinir ağlarını evrimle geliştiren yöntem) ile öğrendiği proje.
Python + pygame-ce + neat-python.

## Kurulum (Windows, PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
```

## Çalıştırma

| Ne | Komut |
|---|---|
| Menü | `.\venv\Scripts\python main.py` |
| Klavyeyle sür | `.\venv\Scripts\python main.py --mode drive` |
| Eğitim | `.\venv\Scripts\python main.py --mode train` |
| Farklı kişilikle eğitim | `.\venv\Scripts\python main.py --mode train --fitness dipgaz.json` |
| İzle (listeden seç) | `.\venv\Scripts\python main.py --mode watch` |
| Belirli modeli izle | `.\venv\Scripts\python main.py --mode watch --model models/normal_best.pkl` |
| Kayıtları karşılaştır | `.\venv\Scripts\python main.py --mode compare` |
| Grafiği yeniden çiz | `.\venv\Scripts\python plot.py --name normal --show` |
| Farklı pist | herhangi bir komuta `--track <isim>` ekle |

Eğitimde jenerasyon sınırı varsayılan 1000'dir (`--generations` ile değişir).

## Tuşlar

| Tuş | Klavye modu | Eğitim | İzleme | Karşılaştırma |
|---|---|---|---|---|
| Oklar | sür | – | – | listede gez; ←/→ tur sayısı |
| `S` | sensör ışınları | sensör ışınları | sensör ışınları | – |
| `C` | checkpoint'ler | checkpoint'ler | checkpoint'ler | checkpoint'ler |
| `R` | baştan başla | – | baştan başla | sonuç ekranında tekrar yarış |
| `F` | – | hızlı mod (çizimi atlar) | – | hızlı (x4) |
| `G` | – | köşedeki canlı grafik | – | – |
| `N` | – | – | sinir ağı paneli | – |
| `Boşluk` | – | – | duraklat | seçimde: seç/bırak; yarışta: duraklat |
| `Enter` | – | – | – | yarışı başlat |
| `ESC` | menü | eğitimi bitir | model listesi / menü | yarışı bitir / menü |

## Dosyalar

| Dosya | Görevi |
|---|---|
| `main.py` | Menü ve klavye modu |
| `track.py` | Pist yükleme, çarpışma maskesi, sensör ışınları, checkpoint kontrolü, çizim |
| `car.py` | Araba fiziği, sensörler, çarpışma, checkpoint/tur takibi |
| `train.py` | NEAT eğitimi, fitness hesabı, kayıt, CSV |
| `replay.py` | İzleme modu |
| `nnviz.py` | İzleme modundaki canlı sinir ağı paneli |
| `compare.py` | Kayıtlı 2-8 arabayı hayalet modda yarıştırma |
| `plot.py` | CSV → matplotlib grafiği |
| `model_io.py` | Model kaydetme/yükleme, kayıt takvimi |
| `ui.py` | Bilgi kutusu ve canlı grafik çizimi |
| `car_config.json` | Araba fiziği ve sensör ayarları |
| `fitness_config.json` | Ödül ağırlıkları ("kişilik") |
| `config-neat.txt` | NEAT ayarları (her satır açıklamalı) |

## Ayar dosyaları

**`car_config.json`**: en yüksek hız, ivme, fren, sürtünme, dönüş hızı, sensör uzunluğu/açıları.
Sensör sayısını değiştirirsen `config-neat.txt` içindeki `num_inputs` = sensör sayısı + 1 olmalı.

**`fitness_config.json`**: her "kişilik" için bir kopya oluştur (ör. `dipgaz.json`, `temkinli.json`) ve `name` alanını değiştir.

```
fitness = checkpoint_weight  × geçilen checkpoint
        + approach_weight    × sıradaki checkpoint'e yakınlık (0..1)
        + lap_weight         × tur
        + speed_weight       × (ortalama hız / max hız) × geçilen checkpoint
        + finish_time_weight × (max_seconds − bitirme süresi)   ← sadece max_laps turu bitirenler
        − crash_penalty                                         ← duvara çarptıysa
```

Eleme kuralları: duvara çarpma, `timeout_seconds` boyunca yeni checkpoint geçememe,
`idle_seconds` boyunca durma, `max_laps` turu tamamlama (bitirdi), `max_seconds` süre dolması.

Sağlamlık ayarları (sadece eğitimde, `fitness_config.json`):
`start_jitter_enabled` + `start_jitter_px` / `start_jitter_deg` → her araba start'ta konumu ±piksel, açısı ±derece
rastgele kayarak başlar; `sensor_noise_enabled` + `sensor_noise` → sensör okumalarına bağıl gürültü (0.02 ≈ %2).
Amaç arabanın tek bir yörüngeyi ezberlemesini zorlaştırmak. İzleme ve karşılaştırmada kapalıdır.

İzleme modunda tur sınırı yoktur; araba duvara çarpana, 10 sn yeni checkpoint geçemeyene (zaman aşımı) veya
3 sn durana kadar sürer, sebep ekranın ortasında yazar.

## Çıktılar

- `models/<isim>_best.pkl`: rekor kırıldıkça üzerine yazılır.
- `models/<isim>_genNNN.pkl`: 1, 5, 10, 20, sonra her 15 jenerasyonda bir (35, 50, 65…).
- `logs/<isim>_stats.csv`: her jenerasyonun en iyi/ortalama fitness'ı, bitiren sayısı, en hızlı turu.
- `logs/<isim>_stats.png`: eğitim bitince (veya ESC ile durdurulunca) çizilen grafik.
- `logs/compare_<tarih>_<saat>.csv`: karşılaştırma sonuçları (sıra, bitirme süresi ya da elendiği checkpoint).

## Karşılaştırma ve sinir ağı paneli

**Karşılaştır**: listeden 2-8 kayıt seç. Arabalar aynı anda start çizgisinden çıkar ve birbirinin içinden geçer (hayalet mod).
Her araba kendi kaydındaki fizikle sürer. Listedeki **Eğitim** sütunu kaydın hangi eğitimden geldiğini (eğitimin başlama
zamanı), **Max hız** sütunu da fizik ayarını gösterir. `eski` + `?` olan kayıtlarda fizik saklanmamıştır, bunlar
şimdiki `car_config.json` ile sürülür. Elenen araba olduğu yerde soluk kalır. Araba 3 sn durursa veya 10 sn yeni
checkpoint geçemezse de elenir.

**Sinir ağı paneli** (izleme modunda `N`): solda girişler (7 sensör + hız), sağda çıkışlar (gaz/fren, direksiyon),
ortada gizli nöronlar. Yeşil = pozitif ağırlık, kırmızı = negatif, kalınlık = ağırlığın büyüklüğü. Nöronların
parlaklığı o anki değerlerini gösterir. Her sensör ışınının ucu, paneldeki giriş nöronuyla aynı renktedir.

Her yeni eğitim aynı isimli `_best.pkl` ve CSV dosyasının üzerine yazar; saklamak istediklerini kopyala.
Kayıtlar arabanın fizik ayarlarını da içerir, izleme modu arabayı eğitildiği fizikle sürer.

## Yeni pist ekleme

`tracks/<isim>/` klasörü aç, içine `track_bg.png`, `collision_mask.png` (beyaz = yol, siyah = duvar) ve
`track.json` koy (`start`, `checkpoints`, `centerline`, `track_width`). Sonra `--track <isim>` ile çalıştır.
