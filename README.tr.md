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

Her soru için doğruluk, ilk token'a kadar geçen süre (TTFT), prefill ve decode süreleri ile toplam yanıt süresi kaydedilir. İstek başına KV boyutu, token sayısı ve vLLM'in bildirdiği kapasiteden tahmin edilir. Bridge tahmini kaynak KV, hedef KV ve aktarım dosyasını içerir. Model ağırlıkları ayrıca raporlanır.

Sonuçlar ve yorum: [`medium_yazi.md`](medium_yazi.md). Ham veriler: [`results/1.7B`](results/1.7B) (hazır mapper), [`results/1.7B-own`](results/1.7B-own) (kendi eğittiğim mapper), [`results/4B`](results/4B).

1.7B hedefte baseline ve FP8 yöntemleri 20 sorunun tamamını doğru yanıtladı. Warm bridge hazır mapper ile 15/20, yerelde eğitilen mapper ile 5/20 aldı. Yazıda sürelerin medyanı, `compare.txt` tablolarında aritmetik ortalaması kullanılır.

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
