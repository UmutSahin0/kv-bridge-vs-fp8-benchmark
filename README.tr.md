# KV cache bridge vs KV quantize (tek GPU)

[English](README.md) · **Türkçe**

Soru: uzun bir dokümana soru sorarken bellek ve hız kazanmak için hangisi daha iyi?

- **KV quantize**: büyük model KV cache'i fp8 tutar (yarı bellek).
- **KV cache bridge** ([alesha-pro/vllm-cross-model-kv](https://github.com/alesha-pro/vllm-cross-model-kv), makale [arXiv:2608.03893](https://arxiv.org/abs/2608.03893)): küçük model dokümanı okur, KV'si bir mapper ile büyük modele çevrilir, büyük model sadece soruyu okur.

Her yöntemde modelden dokümana gizlenmiş dört haneli kodları bulması istenir. Yayımlanan 1.7B deneyleri dört dokümanda toplam 20 soru içerir (1K, 2K, 4K, 8K). 4B sonuçları ilk üç dokümanı ve 15 soruyu kapsar.

| Script | Yöntem |
|---|---|
| `test_baseline.py` | Büyük model her şeyi kendisi okur (referans) |
| `test_kv_quantize.py` | Aynısı, KV cache fp8 |
| `test_bridge_cold.py` | Her soruda küçük model okur, KV aktarılır |
| `test_bridge_warm.py` | Doküman küçük modelde bir kez okunur, sorular bu KV'yi kullanır |

## Beklentim neydi, deney ne gösterdi?

Doküman uzadıkça bridge’in daha avantajlı olmasını bekliyordum. Küçük model dokümanı bir kez okuyacak, büyük model aynı KV cache’i beş soruda kullanacaktı. Gerçekten de büyük modelin dokümanı işlemek için yaptığı hesap azaldı. Beklentim, bu kazancın daha uzun dokümanlarda yanıtı da hızlandırmasıydı.

**12 GB’lık laptop GPU’mda dört haneli kodları bulmak için FP8 KV’yi seçerim.** Qwen3-1.7B ile hem BF16 baseline hem FP8 20 sorunun tamamını bildi. İlk token’a kadar geçen medyan süre (TTFT) her uzunlukta baseline’a yakın kaldı. 8K’da istek başına tahmini KV boyutu **895 MiB’den 447 MiB’ye** düştü. Bunun için vLLM’de `--kv-cache-dtype fp8` ayarı yeterliydi. Mapper eğitmek gerekmedi.

| Qwen3-1.7B yöntemi | Doğru | 1K TTFT | 2K TTFT | 4K TTFT | 8K TTFT | 8K tahmini KV |
|---|---:|---:|---:|---:|---:|---:|
| BF16 baseline | 20/20 | 101 ms | 187 ms | 363 ms | 777 ms | 895 MiB |
| FP8 KV | 20/20 | 103 ms | 199 ms | 373 ms | 749 ms | 447 MiB |
| Cold bridge, hazır mapper | 11/20 | 317 ms | 450 ms | 1754 ms | 7517 ms | 2679 MiB |
| Warm bridge, hazır mapper | 15/20 | 156 ms | 231 ms | 301 ms | 1227 ms | 2672 MiB |

Her TTFT, aynı dokümana sorulan beş sorunun medyanıdır. Cold ölçümü her soruda cache hazırlama süresini içerir. Warm ölçümü dokümanın cache’i hazırken başlar. Arşivdeki `compare.txt` aritmetik ortalamaları verir. Ayrıca hazırlama süresini beş soruya paylaştırınca warm gecikmesinin ne olduğunu gösterir. Ham JSON dosyalarında her soru için prefill, decode ve toplam yanıt süreleri de var. [1.7B ölçümleri](results/1.7B)

### Bridge nerede işe yaradı, maliyeti ne oldu?

- **Aynı dokümana tekrar soru sormak hedef modelin işini azalttı.** 4K’da baseline soru başına ortalama 4222 token işlerken warm bridge’de hedef model yaklaşık 30 token işledi. İlk token medyanda %17 daha erken geldi. 8K’da hedef yine yalnızca yaklaşık 36 token işledi, fakat ilk token süresi 1227 ms’ye çıktı ve model beş sorudan ikisini bildi. Yavaşlamanın nedenini bu ölçümlerle belirleyemedim. Cache’i her soruda yeniden hazırlayan cold bridge ise dört uzunlukta da en yavaş yöntemdi.
- **Dönüştürülen cache, hedef modelin KV boyutunda kalıyor.** 8K warm ölçümündeki 2672 MiB tahmini, kaynak KV’yi, hedef KV’yi ve diskteki aktarım dosyasını kapsar. GPU kullanımını doğrudan ölçmedik. Kaynak KV ve dosya silinse bile bu BF16 hedef cache tek başına yaklaşık 895 MiB tutardı. İki model ve hazır mapper’ın ağırlıkları da baseline’daki 3.22 GiB yerine 5.22 GiB tuttu. FP8 ile bildirilen KV kapasitesi ise 28.480 tokendan 56.976 tokene çıktı.
- **Küçük mapper daha erken yanıt verdi ama rakamları karıştırdı.** Kendi mapper’ımı 160 metinle, hedef katman başına bir kaynak katman kullanarak eğittim. Hazır mapper’da bu sayılar 500 ve sekizdi. Anahtar/değer doğrulama R² skorları yakındı (0,73/0,57 ve 0,76/0,63). Buna rağmen warm doğruluğu sırasıyla 5/20 ve 15/20 oldu. 8K’da kendi mapper’ım ilk token’ı 392 ms’de verdi, ancak ikisi de yalnızca 2/5 bildi. Benimki bir soruda `4288` yerine `4289` üretti. Hazır mapper başka bir soruda `1631` yerine aynı dokümandaki başka bir kodu verdi (`1108`). Yeni model çiftinde mapper’ı asıl görevle sınamak gerekiyor. Bu deneyde eğitim verisi ve katman sayısı birlikte değişti. [Kendi mapper’ımın ölçümleri](results/1.7B-own)
- **Hedef modeli büyütmek tek başına doğruluğu geri getirmedi.** Denediğim 4B hedef ve onun için eğittiğim mapper ile iki bridge yöntemi de 0/15 aldı. Aynı 1K–4K dokümanlarda baseline ve FP8 15/15 yaptı. [4B ölçümleri](results/4B)

**Bridge’i ne zaman tekrar denerim?** Aynı dokümana çok soru geldiğinde, hedef modelin dokümanı okuması pahalı olduğunda ve cache’i ayrı bir GPU hazırlayabildiğinde. Hazırlama süresini gerçek soru sayısına bölüp doğruluğu o görevde ölçerim. Burada tek GPU’da yalnızca dört haneli kod bulmayı denedim. Özetleme, çoklu GPU ve aktarım dosyasını RAM’de tutmanın etkisi açık sorular. Ayrı bir 16K denemesinde bazı bridge istekleri dakikalar sürdü. Bu yüzden yayımlanan dört yöntemli karşılaştırma 8K’da bitiyor. [Deney notları](medium_yazi.md)

## Gereksinimler

- NVIDIA GPU (denendi: RTX 5070 Ti Laptop, 12 GB)
- Docker + NVIDIA container desteği (Windows'ta Docker Desktop / WSL2)
- Python 3.10+ (sadece standart kütüphane)
- git, ~15 GB boş disk

## Çalıştırma

```bash
python prepare.py          # connector reposunu klonlar, modelleri + mapper'ı indirir
python run_all.py deneme   # 4 testi sırayla koşar, karşılaştırmayı basar
```

`run_all.py` Docker profillerini kendisi açıp kapatır (tek GPU'da aynı anda tek profil). Bu komut sonuçları `results/deneme/` dizinine, tabloyu da `results/deneme/compare.txt` dosyasına yazar. Her koşuyu saklamak için yeni bir etiket kullan.

Tek tek koşmak için: `python test_baseline.py` ... `python compare.py`. Her script kendi sunucusunu açar ve hazır olmasını bekler. İlk istek 80–130 sn sürebilir; scriptler ölçmeden önce ısınma isteği atar.

### 1.7B ile, kendi mapper'ınla

Önce `python prepare.py` ile connector araçlarını indir. Ardından aynı model çifti için kendi mapper'ını eğit:

```bash
python fit_mapper.py --target Qwen3-1.7B --k 1   # ~20 dk, ~6 GB geçici disk
```

Sonra `.env`'de `MAPPER_NAME=ridge-qwen3-0.6b-to-1.7b-k1` yap ve `python run_all.py deneme-1.7B-own` çalıştır.

### 4B ile (mapper'ı kendin eğit)

0.6B → 4B için hazır mapper yok:

```bash
python fit_mapper.py --target Qwen3-4B-FP8 --k 1   # ~20 dk + model indirme, ~7 GB geçici disk
```

Sonra `.env`'de (B) bloğunu aç ve (A)'yı yoruma al. Yayımlanan 15 soruluk koşuyu tekrarlamak için `CONTEXTS=1K,2K,4K` ayarla ve şunu çalıştır:

```bash
python prepare.py
python run_all.py deneme-4B
```

## Ayarlar

Hepsi [`.env`](.env) içinde: hedef/kaynak model, mapper, KV quantize tipi (`fp8`, `fp8_e4m3`, `fp8_e5m2`), GPU bellek oranları. 12 GB'tan büyük GPU'da `*_UTIL` değerlerini artırabilirsin.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `prepare.py` | Kurulum: repo klonu, model ve mapper indirme |
| `make_questions.py` | `testdata/questions.json`'u üretir (repo'da hazır var) |
| `test_*.py` | Dört yöntemin testleri |
| `run_all.py` | Dördünü koşar, `results/<etiket>/`'e kaydeder |
| `compare.py` | `results/*.json`'ları yan yana basar |
| `fit_mapper.py` | Yeni model çifti için ridge mapper eğitir |
| `common.py` | Ortak kod: istek, ölçüm, Docker profil yönetimi |
| `docker-compose.yml` | vLLM 0.26 sunucuları (`baseline`, `quantize`, `bridge` profilleri) |

## Lisans

Bu benchmark [Apache Lisansı 2.0](LICENSE) ile yayımlanır. Kurulum sırasında indirilen connector, modeller ve mapper için kendi lisansları geçerlidir.
