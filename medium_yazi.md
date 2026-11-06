# Küçük model okusun, büyük model cevaplasın: KV cache bridge'i kendi laptopumda denedim

GitHub'da bir repo gördüm: [alesha-pro/vllm-cross-model-kv](https://github.com/alesha-pro/vllm-cross-model-kv). NVIDIA'nın bir makalesini ([arXiv:2608.03893](https://arxiv.org/abs/2608.03893)) vLLM üzerinde uygulamış.

Fikir şu: uzun bir dokümanı büyük modele okutmak pahalı. Onun yerine dokümanı küçük model okusun, okurken çıkardığı KV cache'i büyük modelin anlayacağı hale çevirelim, büyük model sadece soruyu okuyup cevap versin. Repo bunu "aynı aileden iki model arasında" yapıyor (Qwen3-0.6B → Qwen3-1.7B).

Benim merak ettiğim soru basitti:

> Bir projede bellek ve hız kazanmak istesem, bu bridge'i mi kullanmalıyım, yoksa herkesin bildiği yolu, KV cache'i quantize etmeyi mi (fp8)?

İkisini aynı sorularla kendi bilgisayarımda yan yana koştum. Sonuçlar aşağıda.

---

## Ne kullandım

- Laptop, **RTX 5070 Ti 12 GB**
- Docker Desktop + **vLLM 0.26**
- Modeller: **Qwen3-0.6B** (okuyan), **Qwen3-1.7B** (cevaplayan)

## Neyi karşılaştırdım

Dört yöntem:

| Yöntem | Ne yapıyor |
|---|---|
| **baseline** | Büyük model dokümanı + soruyu kendisi okuyor. Hiçbir optimizasyon yok. |
| **kv_quantize** | Aynısı, ama KV cache fp8 tutuluyor (yarı bellek). |
| **bridge_cold** | Her soruda küçük model dokümanı okuyor, KV'yi büyük modele aktarıyor. |
| **bridge_warm** | Doküman küçük modelde **bir kez** okunuyor, aynı dokümana gelen her soru bu hazır KV'yi kullanıyor. |

## Test

Uzun, sıkıcı bir metin ürettim ("2019'da Oslo ofisi 340 rapor inceledi..." gibi cümleler). İçine 5 tane gizli bilgi koydum:

```
The access code of the jade library is 4817.
```

Sonra modele sordum: *"What is the access code of the jade library?"* Doğru cevap 4817.

- 4 doküman: **~1K, ~2K, ~4K, ~8K token**
- Her dokümanda 5 soru → toplam **20 soru**
- Her soru için ölçtüğüm: doğru mu, ilk token ne zaman geldi (TTFT), toplam süre, istek başına KV belleği

Bu bilerek zor bir test: model metnin "genel havasını" değil, 4 haneli bir sayıyı birebir hatırlamak zorunda.

---

## Sonuç 1: Hazır mapper ile (0.6B → 1.7B)

Repo sahibinin Hugging Face'te paylaştığı hazır mapper'ı kullandım.

```
yöntem        doğru   TTFT 1K   TTFT 2K   TTFT 4K   TTFT 8K   istek KV (8K)
baseline      20/20    101 ms    187 ms    363 ms    777 ms      895 MiB
kv_quantize   20/20    103 ms    199 ms    373 ms    749 ms      447 MiB
bridge_cold   11/20    317 ms    450 ms   1754 ms   7517 ms     2679 MiB
bridge_warm   15/20    156 ms    231 ms    301 ms   1227 ms     2672 MiB
```
*(süreler medyan)*

Bellek tarafı:

```
yöntem        model ağırlıkları   KV / token   GPU'ya sığan token
baseline           3.22 GiB       112 KiB          28 480
kv_quantize        3.22 GiB        56 KiB          56 976
bridge             5.22 GiB       112 KiB          17 312   (2 model + mapper 0.88 GiB)
```

Ne gördüm:

- **kv_quantize** doğruluğu hiç bozmadı (20/20), hız aynı, KV belleği tam yarıya indi. Aynı GPU'ya 2 kat token sığıyor.
- **bridge_warm** 4K'da baseline'dan hızlı: **301 ms vs 363 ms**. 1K ve 2K'da daha yavaş. Buraya kadar "kazanç uzun dokümanda başlıyor" diyordum.
- Ama **8K'da tablo döndü**: bridge_warm hem yavaşladı (**1227 ms vs 777 ms**) hem de 5 sorunun sadece 2'sini bildi. 1K–4K'da 13/15'ti.
- Bridge **3 kat KV belleği** harcadı, çünkü KV aynı anda hem küçük modelde, hem büyük modelde, hem de aktarım dosyasında duruyor. Ağırlıklar da +2 GiB, çünkü iki model birden yüklü.
- **bridge_cold** her durumda kaybetti (11/20, en yavaş). Her soruda dokümanı baştan okutmak bu işin mantığına ters.

8K'da yanlış cevaplar şöyle: `1234` uyduruyor ya da dokümandaki başka bir kodu söylüyor (5 soruda iki kez `8243`). Mapper'lar 1024 token'lık metinlerle eğitilmiş. Benim tahminim, 8K'lık bir dokümanda çevirinin bozulduğu. 8K'daki yavaşlamanın nedenini ise çözemedim; 12 GB'ın sınırına yaklaşmak olabilir.

## Sonuç 2: Aynı çift, kendi eğittiğim mapper ile (0.6B → 1.7B)

Hazır mapper'ı indirip kullanmak kolaydı. Ama merak ettim: bunu ben de eğitebilir miyim, aynı sonucu alır mıyım? Aynı model çifti için kendi mapper'ımı eğittim ve aynı 20 sorudan geçirdim.

Eğitim aslında basit:

1. Düz metin aldım (FineWeb-Edu, 1024'er token). 160'ıyla eğittim, 40'ını teste ayırdım.
2. Aynı metni iki modele de okuttum, her 8 token'da bir ikisinin KV'sini kaydettim.
3. Büyük modelin her katmanı için ona en çok benzeyen küçük model katmanını seçtim.
4. "0.6B'nin KV'si × W ≈ 1.7B'nin KV'si" denklemindeki W'yu ridge regresyonla çözdüm. Sinir ağı eğitimi değil, tek seferlik bir matris hesabı.
5. Ayırdığım 40 metinde skorladım.

Hepsini repo'nun kendi araçlarıyla, tek GPU'da yaptım. KV kaydından mapper'ın çıkmasına kadar ~20 dakika sürdü. Bunun ~12 dakikası 3. adımdı (CPU'da).

Hazır mapper'la farkım:

```
                          benim     hazır
eğitim metni               160       500
k (katman başına kaynak)     1         8
mapper boyutu            110 MB    880 MB
R² K                      0.73      0.76
R² V                      0.57      0.63
```
*(R²: 1 = mükemmel çeviri. k: büyük modelin her katmanı küçük modelin kaç katmanından hesaplanıyor.)*

Repo'nun README'si aynı ayar için (k=1, ~200 metin) 0.724 / 0.575 veriyor. Benimki 0.727 / 0.573. Yani eğitimi doğru yapmışım, sadece daha küçük bir ayarla.

Skorlar birbirine çok yakın. Teste soktum:

```
mapper   yöntem        doğru   TTFT 1K   TTFT 2K   TTFT 4K   TTFT 8K
hazır    bridge_cold   11/20    317 ms    450 ms   1754 ms   7517 ms
hazır    bridge_warm   15/20    156 ms    231 ms    301 ms   1227 ms
benim    bridge_cold    4/20    263 ms    437 ms    360 ms   5925 ms
benim    bridge_warm    5/20    115 ms    155 ms    190 ms    392 ms
-        baseline      20/20    101 ms    187 ms    363 ms    777 ms
```
*(süreler medyan)*

1K–4K'da **13/15'ten 3/15'e düştü.** R²'de 0.03'lük fark, doğrulukta 10 soruluk fark. 8K'da ise iki mapper da 2/5'e indi, fark kapandı.

Asıl ilginç olan yanlış cevapların kendisi (bridge_warm, 1K–4K):

```
soru    beklenen   hazır mapper   benim mapper
1K/q1   4288       4288           4289
1K/q3   3573       3573           3572
2K/q0   7818       7818           7812
2K/q4   6009       6009           6000
4K/q0   3848       3848           3842
4K/q3   2933       2933           2934
2K/q1   1631       1108           1111
4K/q2   7844       3848           3842
```

İki mapper iki farklı şekilde yanılıyor:

- **Benim mapper** doğru yeri buluyor ama sayı bulanık geliyor. İlk 2–3 hane doğru, son hane kayıyor. Yaklaşık KV, yaklaşık sayı.
- **Hazır mapper** yanıldığında sayıyı bozmuyor, dokümandaki **başka bir kodu** söylüyor (1108 ve 3848 dokümanda var, ama başka soruların cevabı). Rakamlar net, karıştırdığı şey hangi kodun hangi soruya ait olduğu.

Hız tarafında benim mapper daha hızlı: 4K'da **190 ms** (hazır: 301 ms, baseline: 363 ms), 8K'da **392 ms** (hazır: 1227 ms, baseline: 777 ms). Çünkü 8 kat küçük, daha az hesap yapıyor. Ağırlıklar da 5.22 yerine 4.45 GiB. Ama yanlış cevapla gelen hızın bir değeri yok.

**Öğrendiğim:** bu görevde mapper kalitesinin bir eşiği var. R² 0.73'te cevaplar "yakın ama yanlış", 0.76'da çoğu doğru. Repo'nun kalite eşiğini (K 0.50 / V 0.30) geçmek, birebir sayı soran bir işte yetmiyor. Hazır mapper'ı farklı kılan şey daha fazla veri (500 metin) ve k=8.

---

## Benim cevabım

**12 GB'lık bir GPU'da, 8K token'a kadar dokümanlarla: KV quantize.**

- Aynı hız, aynı doğruluk, KV belleği yarı yarıya.
- Tek satır ayar: `--kv-cache-dtype fp8`. Eğitim yok, ikinci model yok.

Bridge ilginç, 4K'da gerçekten hızlandı (%17 daha düşük TTFT). Ama 8K'da hazır mapper'la baseline'dan yavaş kaldı. Ayrıca:

- daha fazla bellek istiyor (ikinci model + KV'nin üç kopyası),
- doğruluk düşüyor (hazır mapper'la 15/20, kendi mapper'ımla 5/20), doküman uzadıkça daha da düşüyor (8K'da ikisi de 2/5),
- her model çifti için ayrı mapper eğitmek gerekiyor, ve iyi bir mapper "eşiği geçen" mapper'dan fazlasını istiyor.

### Bridge bellek için değil, hesap için

Sonuçlara bakınca ilk aklıma gelen "küçük modelin KV'sini aktardıktan sonra silsek bellek düzelmez mi?" oldu. Düzelmiyor. Mapper KV'yi küçültmüyor, 0.6B'nin KV'sini **1.7B boyutunda** bir KV'ye çeviriyor. En iyi ihtimalle baseline kadar bellek harcarsınız:

```
                    istek KV (8K)
baseline             895 MiB
bridge (bugün)      2672 MiB   (target + source + aktarım dosyası)
bridge + silme      ~895 MiB   (sadece target, baseline ile aynı)
kv_quantize          447 MiB
```

Üstüne ikinci model ve mapper GPU'da +2 GiB yer tutuyor. Yani bellekte bridge, KV quantize'ı hiçbir kurulumda geçemez.

Bridge'in kazandırdığı şey **prefill hesabı**: uzun dokümanı büyük model yerine küçük model okuyor. Benim denememde cevaplayan model 1.7B, okuyan modelden sadece ~3 kat büyük. O yüzden kazanç küçük kaldı. Fikrin anlam kazandığı kurulum bence şu:

- cevaplayan model gerçekten büyük (8B, 32B, 70B), prefill'i pahalı,
- küçük model ayrı, ucuz bir GPU'da okuyor, büyük GPU'da sadece büyük modelin KV'si duruyor,
- aynı uzun dokümana tekrar tekrar soru soruluyor,
- görev sayı/isim gibi birebir bilgi değil, genel anlam istiyor.

Bunu 12 GB'lık bir laptopta test edemedim.

---

## Kendi donanımınızda deneyin

Bu yazının asıl faydalı kısmı bence bu: her şeyi tek komutla tekrar koşulabilir hale getirdim. Daha büyük bir GPU'nuz varsa, kendi model çiftinizle aynı karşılaştırmayı birkaç komutla yapabilirsiniz.

```bash
git clone https://github.com/UmutSahin0/cachebridgeVSkvcacheBenchmark
cd cachebridgeVSkvcacheBenchmark
python prepare.py          # connector, modeller ve hazır mapper
python run_all.py deneme   # 4 yöntem, 20 soru, karşılaştırma tablosu
```

Model, mapper, KV quantize tipi ve GPU bellek oranları `.env` içinde. Yeni bir model çifti için mapper eğitmek de tek komut:

```bash
python fit_mapper.py --target Qwen3-8B --k 1
```

Gereken: NVIDIA GPU, Docker, Python. Python tarafında ek paket yok, her şey vLLM'in Docker image'ında koşuyor.

---

## Kısıtlar (dürüst olayım)

- 20 soru az. Yüzdeleri kesin sonuç gibi okumayın.
- Tek tip görev denedim (gizli sayıyı bulma). Özet çıkarma gibi bir görevde bridge daha iyi sonuç verebilir.
- 8K'nın üstüne çıkamadım. 16K'yı denedim: baseline ve kv_quantize sorunsuz koştu (20/20, ~2 sn TTFT), ama bridge'in iki modeli 12 GB'a sığmadı. Windows taşan belleği sistem RAM'ine aktardı, soru başına süre dakikalara çıktı.
- Bridge'in aktarım dosyası bende diskte duruyordu. RAM'de (`/dev/shm`) tutulsa bridge_cold daha hızlı olabilir.
- Kendi mapper'ımı hazırınkiyle aynı ayarda (k=8, 500 metin) eğitmedim. Farkın tamamen bundan geldiğini söyleyen deney bu olurdu.

## İşinize yarayabilecek pratik notlar

- vLLM'de sunucunun **ilk isteği** 80–130 saniye sürdü (kernel derleme). Ölçmeden önce birkaç "ısınma" isteği atmazsanız ortalamanız çöp olur. İlk ölçümlerimde aynen bu oldu.
- Ortalama yerine **medyan** kullanın. Bridge'de her dokümanın ilk sorusu ~1.2 sn, sonrakiler ~0.2 sn sürdü; ortalama bunu saklıyor.
- Repo'nun connector'ı modeli yerel klasörden okuyor. `Qwen/Qwen3-0.6B` gibi Hugging Face adı verirseniz sunucu açılışta çöküyor; modeli önce diske indirin.

---

*Tüm scriptler ve ham sonuçlar: [github.com/UmutSahin0/cachebridgeVSkvcacheBenchmark](https://github.com/UmutSahin0/cachebridgeVSkvcacheBenchmark)*
