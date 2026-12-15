# CarRaceAI: ayrıntılı belge

Bu belge bütün komutları, tuşları, ayar dosyalarını ve araçları tek tek anlatır. Genel bakış, kurulum ve
eğitimlerin hikâyesi için [README](../README.md).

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
| Eğitim (menü: Yeni eğitim / Devam et) | `.\venv\Scripts\python main.py --mode train` |
| Yeni eğitim (menüsüz) | `.\venv\Scripts\python main.py --mode train --name normal_v2` |
| Eğitime devam (menüsüz) | `.\venv\Scripts\python main.py --mode train --resume normal_v2` |
| Farklı kişilikle eğitim | `.\venv\Scripts\python main.py --mode train --name dipgaz1 --fitness dipgaz.json` |
| İzle (listeden seç) | `.\venv\Scripts\python main.py --mode watch` |
| Belirli modeli izle | `.\venv\Scripts\python main.py --mode watch --model models/egitim6/best_validated.pkl` |
| Kayıtları karşılaştır | `.\venv\Scripts\python main.py --mode compare` |
| Değerlendir (menüden seç) | `.\venv\Scripts\python main.py --mode evaluate` |
| Değerlendir (pencere açmadan) | `.\venv\Scripts\python evaluate.py --training egitim1 --gens 100 300 500 600 710` |
| Başka pistte genelleme testi | `.\venv\Scripts\python evaluate.py --track track1 track2 --training egitim2 --gens 100 335 --best` |
| İki kaydı detaylı karşılaştır | `.\venv\Scripts\python duel.py --training egitim1 --a 365 --b 545` |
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
| `F` | – | yavaş canlı modda seyrek çizim; tekrarda x4 | – | hızlı (x4) |
| `W` | – | izleme: her jenerasyonun en iyi 5'i tekrar sürülür | – | – |
| `L` | – | yavaş canlı mod (tek çekirdek, herkes ekranda) aç/kapa | – | – |
| `G` | – | köşedeki canlı grafik | – | – |
| `N` | – | – | sinir ağı paneli | – |
| `Boşluk` | – | tekrarı atla | duraklat | seçimde: seç/bırak; yarışta: duraklat |
| `Enter` | – | – | – | yarışı başlat |
| `ESC` | menü | eğitimi bitir | model listesi / menü | yarışı bitir / menü |

## Dosyalar

| Dosya | Görevi |
|---|---|
| `main.py` | Menü ve klavye modu |
| `track.py` | Pist yükleme, çarpışma maskesi, sensör ışınları, checkpoint kontrolü, çizim |
| `car.py` | Araba fiziği, sensörler, çarpışma, checkpoint/tur takibi |
| `train.py` | NEAT eğitimi, fitness hesabı, kayıt, CSV, checkpoint ve devam etme |
| `train_menu.py` | Eğitim menüsü: Yeni eğitim (isim) / Devam et (liste) |
| `replay.py` | İzleme modu |
| `nnviz.py` | İzleme modundaki canlı sinir ağı paneli |
| `compare.py` | Kayıtlı 2-8 arabayı hayalet modda yarıştırma |
| `duel.py` | İki kaydın aynı seed ile detaylı karşılaştırması (yörünge, CP hızı, duvar mesafesi, ağ) |
| `evaluate.py` | Kayıtları rastgele başlangıç + gürültüyle N kez deneyip sağlamlık ölçme |
| `trackgen.py` | Rastgele pist üretici (zorluk sınıfları, OpenCV ile maske ve yol teması kontrolü) |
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

Çoklu deneme (`fitness_config.json`): `deneme_sayisi` (varsayılan 3) her genomun bir jenerasyonda kaç kez
sürüleceği, `deneme_birlestirme` (`ortalama` veya `en_kotu`) fitness'ın nasıl birleştirileceği. Her deneme farklı
rastgele başlangıç ve gürültüyle yapılır; aynı jenerasyondaki bütün genomlar aynı seed setiyle sınanır, set her
jenerasyonda değişir. Terminalde "tum denemeleri bitiren" sayısı yazar. Eğitim süresi deneme sayısıyla katlanır.
Bu ayarlar olmadan başlatılmış eğitimler (ör. egitim1) devam ettirilince eski davranışla (tek deneme) sürer.
`--like egitim1` ile yeni bir eğitim, fizik ve fitness ayarlarını egitim1'den kopyalar; sadece çoklu deneme
ayarları güncel `fitness_config.json`'dan gelir:
`.\venv\Scripts\python main.py --mode train --name egitim2 --like egitim1 --fast`

İzleme modunda tur sınırı yoktur; araba duvara çarpana, 10 sn yeni checkpoint geçemeyene (zaman aşımı) veya
3 sn durana kadar sürer, sebep ekranın ortasında yazar.

## Çıktılar

Her eğitimin kendi klasörü vardır (`<egitim>` = Yeni eğitim'de verdiğin isim):

- `models/<egitim>/training.json`: eğitimin ayarları (o anki `fitness_config.json` ve `car_config.json` kopyası).
- `models/<egitim>/best.pkl`: rekor kırıldıkça üzerine yazılır.
- `models/<egitim>/genNNN.pkl`: 1, 5, 10, 20, sonra her 15 jenerasyonda bir (35, 50, 65…).
- `models/<egitim>/checkpoints/neat-checkpoint-N`: N jenerasyon tamamlandığındaki NEAT popülasyonu.
- `logs/<egitim>_stats.csv`: her jenerasyonun en iyi/ortalama fitness'ı, bitiren sayısı, en hızlı turu.
- `logs/<egitim>_stats.png`: eğitim bitince (veya ESC ile durdurulunca) çizilen grafik.
- `logs/compare_<tarih>_<saat>.csv`: karşılaştırma sonuçları (sıra, bitirme süresi ya da elendiği checkpoint).
- `logs/evaluate_<tarih>_<saat>.csv` / `.png`: değerlendirme tablosu ve çubuk grafiği.

`models/` altındaki düz `.pkl` dosyaları klasör sisteminden önceki eğitimlerdendir.

## Eğitime devam etme (checkpoint)

Menüde **Eğitim** → **Yeni eğitim** bir isim sorar ve rastgele popülasyonla sıfırdan başlar.
Checkpoint her 10 jenerasyonda bir (10, 20, 30…) ve eğitim nasıl biterse bitsin (sınır, ESC, pencereyi
kapatma) son durumda kaydedilir.

**Devam et** eğitimleri listeler; seçilenin en son checkpoint'i yüklenir, eğitim (N+1). jenerasyondan sürer
ve terminale "N+1. jenerasyondan devam ediliyor" yazar. Devam eden eğitim kendi `training.json`'undaki fizik
ve fitness ayarlarını kullanır; ayar dosyalarını sonradan değiştirsen de o eğitim karışmaz. NEAT ayarları
(`config-neat.txt`) ise her zaman güncel dosyadan okunur. CSV ve grafik kaldığı yerden devam eder;
checkpoint'ten sonra yazılmış satırlar (ör. çökme sonrası) silinip o jenerasyonlar yeniden oynanır.
Eski düz `.pkl` kayıtlarının checkpoint'i olmadığı için devam ettirilemez.

## Değerlendirme (sağlamlık testi)

Menüde **Degerlendir**: 1-16 kayıt seç (←/→ hedef tur, varsayılan 3). Her kayıt, rastgele başlangıç
(`start_jitter_px` / `start_jitter_deg`) ve sensör gürültüsü (`sensor_noise`) **açık** halde, çizim yapılmadan
100 kez sürülür (`--trials` ile değişir). Deneme i bütün kayıtlar için aynı rastgele tohumla başlar, yani hepsi aynı 100 koşulda sınanır.
Sonuç: başarı oranı (hedef turu kazasız bitirme yüzdesi), ortalama tur (tamamlanan bütün turlar), en iyi tur,
ortalama bitirme süresi ve elenme sebepleri; terminale tablo, `logs/`a CSV ve çubuk grafik.
Başarı oranının yanında %95 güven aralığı (Wilson) verilir: 100 denemede %95 başarı gerçekte yaklaşık
%89-%98 arasında olabilir demektir; iki kaydın aralıkları büyük ölçüde örtüşüyorsa farkları şans eseri olabilir.
Birden fazla eğitim seçilirse her eğitim tabloda ve grafikte kendi rengiyle gösterilir ve eğitim bazında toplam
başarı da yazılır. Komut satırında `--gens` ile verilen jenerasyonun kaydı yoksa en yakın takvim kaydı kullanılır
(100 → gen095); `--training egitim1 egitim2 --gens 100 300 500` iki eğitimin aynı jenerasyonlarını karşılaştırır.

**Pist seçimi / genelleme testi:** Değerlendirmenin ilk ekranında pist(ler) seçilir (Boşluk: seç/bırak, A: hepsi).
Birden fazla pist seçilirse her kayıt her pistte aynı 100 tohumla sürülür (hiç eğitim yapılmaz) ve sonuçlar
pist pist **yan yana** gösterilir: tablo, `logs/evaluate_pistler_<zaman>.csv` ve `.png`. "Eğitildiği" sütunu
kaydın hangi pistte eğitildiğini gösterir. Tur süreleri pist uzunluğu farklı olduğu için pistler arasında
doğrudan kıyaslanmaz; asıl ölçü başarı oranıdır. Komut satırında:
`.\venv\Scripts\python evaluate.py --track track1 track2 --training egitim2 --gens 100 335 --best`.
Pist klasöründe `track.json`'daki arka plan görseli yoksa klasördeki başka bir görsel kullanılır (sadece görüntü).

## Düello (iki kaydın detaylı karşılaştırması)

`duel.py` iki kaydı aynı seed ile (aynı başlangıç sapması ve aynı gürültü dizisi) ayrı ayrı sürer.
`logs/duel_<A>_vs_<B>_<zaman>/` klasörüne yazar: `yorunge.png` (iki iz, kaza ve duvara en yakın an),
`cp_hiz.png` (her checkpoint geçişindeki hız), `duvar_mesafesi.png` (merkezden 36 yönde gürültüsüz ölçülen en
yakın duvar; 11 px = arabanın yan kenarı), `tek_seed.csv`, `coklu_seed.csv` ve terminal çıktısının kopyası
`ozet.txt` (sinir ağı tablosu ve `--seeds` kadar tohumla ortalama farklar dahil).

## Karşılaştırma ve sinir ağı paneli

**Karşılaştır**: listeden 2-8 kayıt seç. Arabalar aynı anda start çizgisinden çıkar ve birbirinin içinden geçer (hayalet mod).
Her araba kendi kaydındaki fizikle sürer. Listedeki **Eğitim** sütunu kaydın hangi eğitimden geldiğini (eğitimin başlama
zamanı), **Max hız** sütunu da fizik ayarını gösterir. `eski` + `?` olan kayıtlarda fizik saklanmamıştır, bunlar
şimdiki `car_config.json` ile sürülür. Elenen araba olduğu yerde soluk kalır. Araba 3 sn durursa veya 10 sn yeni
checkpoint geçemezse de elenir.

**Sinir ağı paneli** (izleme modunda `N`): solda girişler (7 sensör + hız), sağda çıkışlar (gaz/fren, direksiyon),
ortada gizli nöronlar. Yeşil = pozitif ağırlık, kırmızı = negatif, kalınlık = ağırlığın büyüklüğü. Nöronların
parlaklığı o anki değerlerini gösterir. Her sensör ışınının ucu, paneldeki giriş nöronuyla aynı renktedir.

Her eğitim kendi klasörüne yazdığı için eğitimler birbirinin kayıtlarının üzerine yazmaz.
Kayıtlar arabanın fizik ayarlarını da içerir, izleme modu arabayı eğitildiği fizikle sürer.

## Yeni pist ekleme

`tracks/<isim>/` klasörü aç, içine `track_bg.png`, `collision_mask.png` (beyaz = yol, siyah = duvar) ve
`track.json` koy (`start`, `checkpoints`, `centerline`, `track_width`). Sonra `--track <isim>` ile çalıştır.

## Rastgele pist üretici

`.\venv\Scripts\python trackgen.py --count 50 --seed 1` → `tracks/generated/g001` … `g050` (track1 ile aynı format)
ve hepsinin küçük resimleri `tracks/generated/onizleme.png`. Aynı tohum aynı pistleri üretir; komut klasörü baştan yazar.
Zorluk dağılımı: %30 yumuşak, %40 orta, %30 zor (en dar viraj track2'ninki kadar, ~40 px). Hiçbir viraj
arabanın fizikten hesaplanan en dar dönüş yarıçapının (`full_turn_speed / turn_rate` ≈ 34 px) + 4 px altına inmez.
Kesişen, yolları birbirine 40 px'ten yakın geçen (OpenCV `distanceTransform`), tek yöne dönen veya kural tabanlı
otopilotun 1 turda bitiremediği pistler reddedilir; sebep terminale yazılır. Bir pist 200 denemede çıkmazsa kurallar
bir kademe gevşer. Uzun pistler daha büyük görsele (en fazla ~1800 px) çizilir: fizik ve sensörler piksel cinsinden
çalıştığı için araba için hiçbir şey değişmez, pencere yine ~900 px'e ölçekler. Bu pistler değerlendirme
menüsündeki listede görünmez; komut satırında `--track generated/g007` ile kullanılabilir.

## Çok pistli eğitim (egitim3)

`fitness_config.json`'da `egitim_pistleri` varsa eğitim çok pistli olur: her jenerasyonda havuzdan
(`track1` + `tracks/generated/*`, 51 pist) `deneme_sayisi` kadar (3) **farklı** pist seçilir; genomun her
denemesi bir pistte yapılır, o jenerasyondaki bütün genomlar aynı pistleri görür. Havuz eğitim başında
`training.json`'a yazılır; devam edince aynı havuz kullanılır (pistleri yeniden üretirsen eski eğitime devam etme).
`test_pistleri` (track2) havuza **giremez**: havuzda bulunursa eğitim başlamaz.

Fitness (yeni eğitimler): checkpoint x10 + yaklaşma x5 + tur x100 + **verimlilik puanı** (`verimlilik_weight`, 150).
Verimlilik = (orta çizgi uzunluğu x tamamlanan tur) / (bitirme süresi x max hız), 0-1; sadece bütün turları
bitirenler alır. Pist uzunluğuna göre ölçüldüğü için pistler arası kıyaslanabilir. 150, egitim2'de eski hız + süre
bonuslarının toplam fitness'taki payına (~%16) denk gelir (egitim2 gen305 track1'de: verimlilik 0.945 → 141.7 / 891.7).
Eski eğitimler (egitim1, egitim2) kendi kayıtlı ayarlarıyla eski formülü kullanmaya devam eder.
`max_seconds` / `timeout_seconds` pist uzunluğuyla ölçeklenir (`sure_referans_px` = 5616 px'lik pist için).
Popülasyon 80: `config-neat-80.txt` (`neat_config` anahtarı).

Her `test_araligi` (25) jenerasyonda o jenerasyonun en iyi genomu track2'de `test_deneme` (20) denemeyle sürülür
(değerlendirme modunun ilk 20 tohumu). Sonuç terminale, CSV'ye (`test_basari_yuzde`, `test_ort_cp`) ve eğitim
grafiğinin alt paneline yazılır; genom `models/<egitim>/test_genNNN.pkl` olarak saklanır. Test sonucu seçilime girmez.

## Eğitim hızı (paralel + ray marching)

- **Paralel:** her (genom x pist) denemesi ayrı bir işçi süreçte koşar (`neat.ParallelEvaluator` havuzu).
  Çekirdek sayısı `fitness_config.json` → `cekirdek_sayisi` (`"otomatik"` = hepsi, `1` = eski tek çekirdek).
  Arabalar birbirini etkilemediği ve her arabanın rastgeleliği kendi seed'inden geldiği için sonuç, hepsini
  birlikte süren eski döngüyle **birebir aynıdır** (80 genomun fitness'ı bit bit karşılaştırıldı).
- **Sensörler (ray marching):** her pist için OpenCV `distanceTransform` ile "en yakın duvar" haritası bir kez
  hesaplanır; ışın her adımda (mesafe - 1.5 px) kadar atlar, duvara yaklaşınca eski 2 px adımlarla bitirir.
  Sonuç eski yöntemle (`Track.raycast_steps`) birebir aynıdır (105.000 ışın test edildi), ~1.8 kat hızlı.
- **Eğitim turu:** `max_laps` (yeni eğitimlerde 2). Değerlendirme modu ve periyodik track2 testi her zaman 3 tur.
- **İzleme:** varsayılan hızlı mod (çizim yok, ekranda ilerleme + grafik). `W` ile izleme açılınca, eğitim
  hiç beklemeden, son biten jenerasyonun en iyi 5 arabası aynı pist ve seed'le ekranda tekrar sürülür
  (tekrar ~20 sn, jenerasyon ~2 sn sürdüğü için her tekrar bitince en son jenerasyon gösterilir).
  `izleme_araligi` (10): her N jenerasyonda bir otomatik tekrar. `L`: eski usul yavaş canlı mod.

## Sabit doğrulama seti (gelişimi görmek için)

Eğitim grafiği, her jenerasyon farklı pistler kullandığı için dalgalıdır. Gelişimi görmek için her
`dogrulama_araligi` (10) jenerasyonda o jenerasyonun en iyi genomu **her seferinde aynı** 12 pistte sınanır:
`tracks/validation/v001`–`v010` (eğitim havuzunda **olmayan** 10 pist, karışık zorluk:
`.\venv\Scripts\python trackgen.py --dogrulama --count 10 --seed 2026`) + track1 + track2. Pist başına
`dogrulama_deneme` (5) deneme, değerlendirme modu kuralları (3 tur, ilk 5 tohum).
İşler paralel havuza arka planda verilir; eğitim beklemez (~0.8 sn, 10 jenerasyonda bir).
Sonuç: terminalde `DOGRULAMA (...)` satırı, `logs/<egitim>_dogrulama.csv` ve `logs/<egitim>_dogrulama.png`
(üstte başarı oranı, altta geçilen checkpoint yüzdesi; mavi = track2 hariç 11 pistin ortalaması,
kırmızı = track2, ince gri = tek tek pistler). Eski eğitimlere devam edilirken de güncel ayarlarla çalışır.
Doğrulama seçilime girmez, sadece ölçer. 25 jenerasyonda bir track2 testi de artık paralel çalışır.

## Kayıt seçimi: best_validated.pkl

Çok pistli eğitimde `best.pkl` güvenilmezdir: kolay pistler denk gelen bir jenerasyon rekor kırar. Bunun yerine
her `secim_araligi` (25) jenerasyonda o jenerasyonun en iyi genomu `secim_pistleri`'nde (eğitimde olmayan 10
doğrulama pisti + track1) pist başına 5 denemeyle (3 tur, değerlendirme modunun ilk 5 tohumu) sınanır.
Skor = ortalama başarı (%), eşitlikte ortalama CP (%). En yüksek skorlu genom `models/<egitim>/best_validated.pkl`
olarak kaydedilir (skor dosyada saklanır, devam edince oradan sürer). track2 skora **girmez**. Bu sınama da
paralel havuzda, eğitimi bekletmeden yapılır. Model listelerinde `best_validated.pkl` en üstte görünür.

Var olan bir eğitimin kayıtlarını geriye dönük puanlamak için: `.\venv\Scripts\python secim.py --training egitim4`
(genNNN, test_genNNN ve best.pkl'yi aynı skorla puanlar, en iyisini best_validated.pkl yapar; `--yazma` = sadece tablo).

## İzleme modunda pist seçimi

İzleme modunda model listesinde veya izlerken `T`: pist listesi (track1, track2, üretilen 50 pist, 10 doğrulama
pisti; zorluk/genişlik/uzunluk ve önizleme). Seçilen pistte aynı model baştan sürülür.
Komut satırından: `.\venv\Scripts\python replay.py --track generated/g034`.

## Yön girdisi ve ters gitme kontrolü

- **Yön girdisi** (`car_config.json` → `"yon_girdisi": true`): ağa 2 giriş daha verilir: arabanın burnu ile
  pistin o noktadaki yarış yönü arasındaki açının sin ve cos'u. cos = 1 doğru yöne, -1 tam ters bakıyor;
  sin > 0 yarış yönünün sağına bakıyor. Ağ 10 girişli olur (`config-neat-10.txt`, popülasyon 80).
  Yarış yönü, her pist için önceden hesaplanan "en yakın orta çizgi noktası" haritasından (OpenCV
  `distanceTransformWithLabels`) tek tablo okumasıyla bulunur. Eski 8 girişli kayıtlar izleme/değerlendirme/
  karşılaştırmada kendi ayarlarıyla çalışmaya devam eder.
- **Ters gitme kontrolü** (`fitness_config.json` → `ters_yon_saniye` 1.5, `ters_yon_px` 30): eğitimde araba
  son 1.5 sn'de pist boyunca net 30 px'ten fazla geri giderse veya bir önceki checkpoint'i ters yönde geçerse
  deneme biter (sebep `ters yon`). Her jenerasyonda terminale `Elenme (butun denemeler): ...` satırı yazılır.
  Değerlendirme modu ve testler eski kurallarla kalır (sonuçlar eskilerle kıyaslanabilsin).
- Eğitim ekranında (hızlı mod) üstte fitness, altta doğrulama grafiği görünür; doğrulanan genomlar
  `models/<egitim>/dogrulama_genNNN.pkl` olarak saklanır.

## Ön görüş girdisi ve keskin pistler (egitim6)

- **Ön görüş** (`car_config` → `"on_gorus_px": [75, 150, 300]`): en yakın orta çizgi noktasından yarış yönünde
  75/150/300 px ilerideki yolun yönü ile arabanın yönü arasındaki fark, -180..180 derece → -1..1
  (+ = yol orada arabaya göre sağa dönüyor). 3 giriş ekler: 7 sensör + hız + yön sin/cos + 3 = 13
  (`config-neat-13.txt`). İzleme modunda `O` noktaları ve oradaki yol yönünü çizer; sinir ağı panelinde
  "Ileri 75/150/300" olarak görünür.
- **Keskin pistler:** `.\venv\Scripts\python trackgen.py --keskin --count 15 --seed 606` → `tracks/keskin/k001–k015`
  (yol 120-150 px, en dar viraj 38-50 px, her pistte en az 3 tane >=120 derece dönen V/firkete viraj).
- **Ayar kopyalama:** `main.py --mode train --name egitim6 --like egitim5coksensor --degisiklik egitim6_degisiklik.json`
  → egitim5coksensor'un kayıtlı ayarları birebir kopyalanır, sadece değişiklik dosyasındaki alanlar değişir
  (training.json'da `changes` olarak saklanır).
