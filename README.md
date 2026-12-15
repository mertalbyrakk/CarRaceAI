# CarRaceAI

Arabaların yukarıdan görünen 2D pistlerde kendi kendine sürmeyi **NEAT** (sinir ağlarını evrimle geliştiren yöntem)
ile öğrendiği proje. Python + pygame-ce + neat-python + OpenCV.

![egitim6 track1'de: sensör ışınları ve ön görüş noktaları](docs/img/surus.gif)

> **English summary.** Cars learn to drive on top-down 2D tracks with NEAT (neuroevolution). Each car sees 7 ray
> sensors, its speed, its heading relative to the race direction and three look-ahead points on the centerline; a small
> evolved network outputs throttle and steering. The project went through six training runs: from a car that
> memorised one track (100% on its own track, 0% on an unseen one) to a generalist trained on 66 procedurally
> generated tracks that finishes 3 laps on both the training track and a never-seen test track in 100/100 trials.
> Key lessons: the "winner's curse" of single lucky evaluations, multi-trial fitness, multi-track training with a
> fixed validation set for model selection, a direction input plus wrong-way detection, and look-ahead inputs for
> hairpins. Training runs in parallel on all CPU cores; ray sensors use distance-transform ray marching.
> Everything is in Turkish; the commands below work as-is (Windows/PowerShell, Python 3.15).

## İçindekiler
- [Ne yapıyor?](#ne-yapıyor)
- [Kurulum](#kurulum)
- [Çalıştırma](#çalıştırma)
- [Yolculuk: egitim1 → egitim6](#yolculuk-egitim1--egitim6)
- [Sonuç tablosu](#sonuç-tablosu)
- [Grafikler](#grafikler)
- [Proje yapısı](#proje-yapısı)
- [Ayrıntılar](docs/AYRINTILAR.md) (bütün ayarlar, çıktılar, araçlar)

## Ne yapıyor?

- **Pist:** `tracks/<ad>/` içinde bir arka plan görseli, bir çarpışma maskesi (beyaz = yol, siyah = duvar) ve
  `track.json` (başlangıç, sıralı 15 checkpoint, orta çizgi). Fizik ve sensörler **sadece maskeden** okunur.
- **Araba:** basit fizik (gaz, fren, sürtünme, hızla değişen dönüş). Ağın girdileri:
  7 mesafe sensörü (-90°…+90°), hız, yarış yönüne göre açı (sin, cos) ve 75/150/300 px ilerideki yolun yönü
  = **13 giriş**. Çıktılar: gaz/fren ve direksiyon.
- **Eğitim:** her jenerasyonda 80 ağ, havuzdaki 66 pistten seçilen 3 farklı pistte sürülür; fitness =
  geçilen checkpoint + tamamlanan tur + verimlilik (pist uzunluğuna göre hız). Ters giden, duran, duvara çarpan elenir.
- **Ölçme:** eğitimde hiç kullanılmayan **track2** test pistidir. Her 10 jenerasyonda sabit bir doğrulama setinde
  (eğitimde olmayan 10 pist + track1 + track2) ölçüm yapılır; kayıt seçimi bu sete göre yapılır (`best_validated.pkl`).
- **Araçlar:** canlı izleme (sinir ağı paneliyle), hayalet yarış, 100 denemelik değerlendirme (%95 güven aralığı),
  iki kaydın düellosu (yörünge, hız, duvar mesafesi), rastgele pist üretici.

## Kurulum

Python 3.15 ile denendi (Windows, PowerShell).

```powershell
git clone https://github.com/mertalbyrakk/CarRaceAI.git
cd CarRaceAI
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
```

## Çalıştırma

En kolayı menü: `.\venv\Scripts\python main.py` (Klavyeyle sür / Eğitim / İzle / Karşılaştır / Değerlendir).

| Ne | Komut |
|---|---|
| **Eğitim** (menü: Yeni eğitim / Devam et) | `.\venv\Scripts\python main.py --mode train` |
| Yeni eğitim, menüsüz | `.\venv\Scripts\python main.py --mode train --name deneme1` |
| Eğitime devam | `.\venv\Scripts\python main.py --mode train --resume deneme1` |
| Bir eğitimin ayarlarını kopyalayıp sadece bazılarını değiştirerek | `.\venv\Scripts\python main.py --mode train --name egitim6 --like egitim5coksensor --degisiklik egitim6_degisiklik.json` |
| **İzleme** (model listesi; `T` ile pist seç) | `.\venv\Scripts\python main.py --mode watch` |
| Belirli bir kaydı izle | `.\venv\Scripts\python replay.py --model models/egitim6/best_validated.pkl --track track2` |
| **Değerlendirme** (menü) | `.\venv\Scripts\python main.py --mode evaluate` |
| Değerlendirme, track1 + track2, 100 deneme | `.\venv\Scripts\python evaluate.py --track track1 track2 --models models/egitim5coksensor/best_validated.pkl models/egitim6/best_validated.pkl` |
| **Karşılaştırma** (hayalet yarış, 2-8 araba) | `.\venv\Scripts\python main.py --mode compare` |
| İki kaydın düellosu (yörünge görseli) | `.\venv\Scripts\python duel.py --track track1 --model-a models/egitim5coksensor/best_validated.pkl --model-b models/egitim6/best_validated.pkl` |
| Kayıtları doğrulama setine göre puanla | `.\venv\Scripts\python secim.py --training egitim6` |
| Pist üret | `.\venv\Scripts\python trackgen.py --count 50 --seed 1` (`--keskin`, `--dogrulama`) |
| Klavyeyle sür | `.\venv\Scripts\python main.py --mode drive` |

**Eğitim ekranı:** varsayılan hızlı mod (bütün çekirdekler, çizim yok; ekranda fitness ve doğrulama grafikleri).
`W` her jenerasyonun en iyi 5 arabasını eğitimi bekletmeden tekrar izletir, `L` eski usul yavaş canlı mod,
`G` grafikler, `ESC` bitirir (kaldığı yer kaydedilir). **İzleme:** `S` sensörler, `C` checkpoint'ler,
`N` sinir ağı paneli, `O` ön görüş noktaları, `T` pist seç, `R` baştan, `Boşluk` duraklat.
Bütün tuşlar ve ayarlar: [docs/AYRINTILAR.md](docs/AYRINTILAR.md).

## Yolculuk: egitim1 → egitim6

Bütün sonuçlar aynı koşullarda ölçüldü: kayıt başına **100 deneme**, **3 tur**, rastgele başlangıç (±10 px, ±5°) ve
%2 sensör gürültüsü; her kayıt aynı 100 başlangıçla sınanır. Başarı = 3 turu kazasız bitirmek; parantez içi %95
güven aralığı. **track2 hiçbir eğitimde kullanılmadı.** Tur süreleri hız ayarı farklı adımlar arasında (15 / 12 px/kare)
doğrudan kıyaslanmaz. Ham sonuçlar: [docs/sonuclar.csv](docs/sonuclar.csv).

### 1. egitim1: tek pist, tek deneme (track1)

40 ağ, 8 giriş (7 sensör + hız), her genom track1'de bir kez sürülür.

- **Fitness tavanı:** egitim1'den önceki ilk denemelerde en iyi fitness 400 jenerasyon boyunca 368'de kaldı. Sebep
  fizikseldi: araba zamanın %89'unda zaten en yüksek hızdaydı, hız bonusu daha fazla ödül veremiyordu. Bitirme
  süresine bağlı bir bonus eklendi; egitim1 bununla başladı. Aşağıdaki grafikte fitness ~70. jenerasyonda ~890'a,
  en hızlı tur ~6.2 sn'ye oturuyor; sonraki 650 jenerasyon neredeyse düz: tek pistte öğrenilecek şey bitmişti.
- **Şampiyonun laneti:** `best.pkl` (fitness rekoru) tek bir şanslı denemenin ürünüydü. Rastgele başlangıçla
  100 kez sürülünce sadece %18 bitirdi; takvime göre kaydedilen gen500 ise %100. Tek deneme rekoru ölçmez, şansı ölçer.

| Kayıt | track1 | track2 |
|---|---|---|
| egitim1 `best.pkl` (gen334, rekor) | %18 (12-27) | %0 (0-4) |
| egitim1 gen500 | **%100** (96-100), tur 6.65 sn | %0 (0-4) |

![egitim1 fitness](docs/img/egitim1_fitness.png)

### 2. egitim2: çoklu deneme

Her genom her jenerasyonda 3 kez, 3 farklı rastgele başlangıç ve gürültüyle sürülür; fitness = ortalama. Aynı
jenerasyondaki bütün genomlar aynı 3 koşulla sınanır (adil kıyas).

- Rekor kaydı daha anlamlı oldu (%18 → %50) ama hâlâ şansa açık; sağlam kayıtlar yine takvimden geldi.
- **Asıl ders:** track1'de %100 olan araba, ilk kez gördüğü track2'de **%0**. Ortalama 3 checkpoint geçip ilk S
  virajında duvara çarpıyor. Araba sürmeyi değil track1'i ezberlemişti.

| Kayıt | track1 | track2 |
|---|---|---|
| egitim2 `best.pkl` (gen266) | %50 (40-60) | %0 (0-4) |
| egitim2 gen305 | **%100** (96-100), tur 6.62 sn | %0 (0-4), ort. 3 CP |

### 3. egitim3 ve egitim4: çok pist

Kapalı, kendini kesmeyen rastgele spline pistler üretildi (yumuşak / orta / zor; zorların en dar virajı track2
kadar). Her jenerasyonda havuzdan (50 üretilmiş + track1) 3 farklı pist seçilir. Pistler arası kıyaslanabilsin diye
hız ve süre bonusu yerine **verimlilik** puanı: (orta çizgi uzunluğu × tur) / (süre × max hız). Popülasyon 80.

- **Grafik dalgalı, `best.pkl` güvenilmez:** kolay pistler denk gelen jenerasyon rekor kırar. Çözüm: sabit bir
  **doğrulama seti** (eğitimde olmayan 10 pist + track1) ve kayıt seçiminin buna göre yapılması (`best_validated.pkl`).
- **Aynı ayarlar, farklı şans:** egitim3'ün doğrulamaya göre seçilen kaydı track2'de %99. Aynı ayarlarla yeniden
  koşan egitim4'te ise track2 doğrulama ölçümlerinin 14'ünden 13'ü %0. Çok pist tek başına genellemeyi mümkün
  kılıyor ama garanti etmiyor.
- Gözlem: arabalar track1'in firketesinde dönüp **ters yöne** gidebiliyordu; ağ "ileri"nin hangi yön olduğunu bilmiyordu.

| Kayıt | track1 | track2 |
|---|---|---|
| egitim3 `best_validated` (gen185) | **%100** (96-100), tur 8.00 sn | **%99** (95-100), tur 7.73 sn |
| egitim4 `best_validated` (gen35) | %100 (96-100), tur 13.09 sn (çok yavaş) | %0 (0-4), ort. 4 CP |

### 4. egitim5 (egitim5coksensor): yön girdisi + ters gitme kontrolü

- **Yön girdisi:** arabanın burnu ile orta çizginin o noktadaki yarış yönü arasındaki açının sin ve cos'u (10 giriş).
  Her pist için önceden hesaplanan "en yakın orta çizgi noktası" haritası (OpenCV `distanceTransformWithLabels`).
- **Ters gitme:** 1.5 sn'de pist boyunca net geri gitmek veya önceki checkpoint'i ters geçmek denemeyi bitirir.
- Eğitim 2 tura indi, 32 çekirdekte paralel çalıştı (jenerasyon ~10 sn → ~2 sn, sonuçlar birebir aynı).

Sonuç: track2'ye genelleme artık sık (doğrulama ölçümlerinin 27'sinden 14'ünde track2 %100). Ama yeni bir zayıflık
ortaya çıktı: **gen230 track1'de %0.** Her denemede 9. checkpoint'ten sonraki firketede düz gidip duvara çarpıyor;
15 px/kare hızda sensörler duvarı dönmek için çok geç görüyor.

| Kayıt | track1 | track2 |
|---|---|---|
| egitim5 `best_validated` (gen100) | %83 (74-89), tur 8.27 sn | %91 (84-95), tur 8.14 sn |
| egitim5 gen230 | **%0** (0-4), ort. 9 CP | %100 (96-100), tur 7.44 sn |

### 5. egitim6: ön görüş + keskin pistler

- **Ön görüş:** en yakın orta çizgi noktasından 75, 150 ve 300 px ilerideki yolun yönü ile arabanın yönü arasındaki
  fark (-1…1, + = sağa). 13 giriş.
- **Havuza 15 pist eklendi:** geniş yol (120-150 px) ama çok keskin V ve firkete virajlar (havuz 66 pist).
- Geri kalan her şey egitim5'in kayıtlı ayarlarının birebir kopyası.

Sonuç: firkete sorunu çözüldü. Aynı jenerasyonda (230) egitim5 track1'de %0 iken egitim6 %100; track2'de ikisi de
%100. egitim6'nın doğrulama sonrası seçilen, 230. ve 290. jenerasyon kayıtlarının hepsi iki pistte de 100/100.

| Kayıt | track1 | track2 |
|---|---|---|
| egitim6 `best_validated` (gen50) | **%100** (96-100), tur 7.39 sn | **%100** (96-100), tur 8.46 sn |
| egitim6 gen230 | **%100** (96-100), tur 7.24 sn | **%100** (96-100), tur 7.37 sn |
| egitim6 gen290 | **%100** (96-100), tur 7.26 sn | **%100** (96-100), tur 7.34 sn |

![Aynı başlangıç, gen230: egitim5 (mavi) firketede duvara çarpıyor, egitim6 (turuncu) dönüyor](docs/img/yorunge_egitim5_egitim6.jpg)

**Hâlâ açık olan:** jenerasyonun en iyisi tek başına hâlâ dalgalı. egitim6'nın 35 doğrulama ölçümünün 13'ünde
track2 %0. Bu yüzden kayıt seçimi doğrulama setiyle yapılıyor ve iyi kayıtlar (`dogrulama_genNNN.pkl`) saklanıyor.

## Sonuç tablosu

100 deneme, 3 tur, rastgele başlangıç + sensör gürültüsü. Tur süresi = tamamlanan bütün turların ortalaması.

| Eğitim | Kayıt | Giriş | track1 başarı | track1 tur | track2 başarı (hiç görmedi) | track2 tur |
|---|---|---|---|---|---|---|
| egitim2 | gen305 | 8 | %100 (96-100) | 6.62 sn | %0 (0-4) | – |
| egitim5 | best_validated (gen100) | 10 | %83 (74-89) | 8.27 sn | %91 (84-95) | 8.14 sn |
| egitim6 | best_validated (gen50) | 13 | **%100** (96-100) | 7.39 sn | **%100** (96-100) | 8.46 sn |

egitim2 track1'de daha hızlı: yalnızca o pisti ezberlemiş bir uzman. egitim6 ikisinde de bitiren bir genelci.

## Grafikler

**Adımların temsilcileri, track1 ve track2 yan yana** (çizgi = %95 güven aralığı; altta 3 turda geçilen
checkpoint yüzdesi):

![Değerlendirme: adımlar](docs/img/degerlendirme_adimlar.png)

**Aynı jenerasyon (230): egitim5 ve egitim6**

![egitim5 ve egitim6, gen230](docs/img/egitim5_egitim6_gen230.png)

**Doğrulama eğrileri** (mavi = eğitimde olmayan 11 pistin ortalaması, kırmızı = track2):

| egitim5 | egitim6 |
|---|---|
| ![egitim5 doğrulama](docs/img/dogrulama_egitim5.png) | ![egitim6 doğrulama](docs/img/dogrulama_egitim6.png) |

**Sinir ağı paneli** (izleme modu, `N` ve `O`): egitim6, track1'in firketesinde. Sağda 13 giriş, gizli
nöronlar ve iki çıkış; yeşil = pozitif, kırmızı = negatif ağırlık.

![Sinir ağı paneli](docs/img/sinir_agi_paneli.jpg)

**Pistler:** 50 üretilmiş eğitim pisti, 15 geniş-keskin pist, 10 doğrulama pisti.

![Üretilen pistler](docs/img/pistler_uretilen.jpg)

| Keskin pistler | Doğrulama pistleri (eğitimde yok) |
|---|---|
| ![Keskin](docs/img/pistler_keskin.jpg) | ![Doğrulama](docs/img/pistler_dogrulama.jpg) |

## Proje yapısı

| Dosya / klasör | Görevi |
|---|---|
| `main.py` | Menü ve klavye modu |
| `train.py`, `train_menu.py` | NEAT eğitimi (paralel), fitness, doğrulama, kayıt seçimi, checkpoint/devam |
| `car.py`, `track.py` | Araba fiziği, sensörler (ray marching), yön/ön görüş girdileri; pist, maske, checkpoint |
| `replay.py`, `nnviz.py` | İzleme modu ve canlı sinir ağı paneli |
| `evaluate.py`, `compare.py`, `duel.py`, `secim.py` | Değerlendirme, hayalet yarış, düello, geriye dönük kayıt seçimi |
| `trackgen.py` | Rastgele pist üretici |
| `plot.py`, `ui.py`, `model_io.py` | Grafikler, ekran yardımcıları, kayıt dosyaları |
| `car_config.json`, `fitness_config.json`, `config-neat*.txt` | Fizik, ödül ve NEAT ayarları (her alan açıklamalı) |
| `tracks/` | track1 (eğitim), track2 (test), `generated/` (50), `keskin/` (15), `validation/` (10) |
| `models/<egitim>/` | Her eğitimin ayar anlık görüntüsü (`training.json`) ve seçilmiş kayıtlar |
| `docs/` | README görselleri, ham sonuçlar, [ayrıntılı belge](docs/AYRINTILAR.md) |

Repoda her eğitimin yalnızca küçük, önemli kayıtları var (`best_validated.pkl`, gerekirse birkaç jenerasyon).
NEAT checkpoint'leri ve loglar eğitim sırasında yerelde oluşur ve repoya girmez.

## Lisans

MIT, bkz. [LICENSE](LICENSE).
