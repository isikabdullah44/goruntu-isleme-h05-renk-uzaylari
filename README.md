# Görüntü İşleme H5: Renk Uzayları

C++17 ve OpenCV 4. Haftalık ödev için CUDA.

## Ödev maddeleri

1. Renkli bir görüntüyü OpenCV ile okuyup her kanal için ayrı histogram çıkarmak.
2. `calcHist` fonksiyonunu kendimiz yazıp her kanalda ayrı ayrı çalıştırmak.
3. RGB görüntüyü hem OpenCV'nin hazır fonksiyonuyla hem kendi fonksiyonumuzla griye çevirmek, iki sonuç arasındaki mutlak farkların toplamını (SAD) hata değeri olarak raporlamak.
4. Bir renk uzayından diğerine dönüşüm fonksiyonlarını function pointer kullanarak yazmak, sonucu OpenCV'nin çıktısıyla sayısal olarak karşılaştırmak. Beklenen hata 0.
5. HUMS X-ray veri setindeki 5 görüntüyü griye çevirmek, güvenlik operatörlerinin rahat anlayacağı şekilde yeniden renklendirmek, paletin neden seçildiğini açıklamak ve orijinalle farkı yorumlamak.
6. Haftalık ödev: yukarıdaki görevlerin hepsini CUDA ile yeniden yapmak.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `renk.h` | Piksel başına dönüşümler (gri, HSV, HSI, YCrCb, YUV, Lab) ve X-ray paleti. CPU ve GPU aynı fonksiyonları kullanıyor. |
| `main.cpp` | 1–5. maddeler (CPU) |
| `renk_cuda.cu` | Haftalık ödev: 1–5. maddelerin CUDA kernelleri |
| `veri/` | HUMS X-ray veri setinin `ThreatsRGB` klasöründeki ilk 5 görüntü |
| `sonuclar/` | Programların ürettiği resimler |

## Derleme ve çalıştırma

```
g++ -O2 -std=c++17 main.cpp -o renk `pkg-config --cflags --libs opencv4`
./renk                      # 1-4. maddeler veri/image_0_129.jpg ile, 5. madde veri/ klasöründeki 5 resimle
./renk baska_resim.jpg      # 1-4. maddeler başka bir renkli resimle

nvcc -O2 -std=c++17 renk_cuda.cu -o renk_cuda `pkg-config --cflags --libs opencv4`
./renk_cuda                 # NVIDIA GPU gerekir, sonuçlar sonuclar/cuda/ altına
```

Bütün hata değerleri (SAD, farklı değer sayısı, en büyük fark) program çalışırken ekrana yazdırılır.

## 1–2. Kanal histogramları ve kendi calcHist

OpenCV görüntüyü BGR sırasıyla tutar, bu yüzden 0. kanal mavi, 2. kanal kırmızıdır. Her kanal için önce `cv::calcHist` (256 kutu, aralık `[0, 256)`) çalıştırılır, sonra kendi `kendiCalcHist` fonksiyonumuz. Kendi fonksiyonumuz her pikselde ilgili kanalın değerini okuyup `hist[deger]++` yapıyor.

İki histogramın her kutusu birebir aynı olmalı. Program her kanal için kutu farklarının toplamını ve histogramın toplamını yazdırır. Toplam, resimdeki piksel sayısına eşit olmalı.

Çizimde her kanal ayrı bir panelde (`m1_histogram_opencv.png`, `m2_histogram_kendi.png`). X-ray görüntülerinde boş alan beyaz olduğu için 255'teki kutu diğerlerinden çok büyük. Diğer kutular görünsün diye çubuk yüksekliği `log(1 + sayı)` ile ölçeklendi.

## 3. Gri dönüşüm ve SAD

Formül: `Gri = 0.299 R + 0.587 G + 0.114 B`. İnsan gözü yeşile en duyarlı, maviye en az duyarlı olduğu için katsayılar eşit değil. Katsayıların toplamı 1, böylece beyaz yine 255'e gider.

Kendi fonksiyonumuzun iki hali var. İkisi de function pointer ile `griyeCevir` fonksiyonuna veriliyor:

- `griOndalik`: formül double ile hesaplanıp en yakın tam sayıya yuvarlanır.
- `griTamSayi`: aynı formülün tam sayı hali. Katsayılar 2¹⁴ ile çarpılmış (4899, 9617, 1868, toplamları 16384). Sonuca 2¹³ eklenip 14 bit sağa kaydırılınca en yakın tam sayıya yuvarlanmış olur. OpenCV 8 bitlik görüntüde griyi bu şekilde hesaplıyor.

SAD = Σ |OpenCV(x, y) − kendi(x, y)|. Fark `uchar` yerine `int` ile alınıyor, yoksa negatif farklar 255'e sarmalanırdı. Tam sayı halinde SAD'ın 0 çıkması bekleniyor. Ondalıklı halde, değeri tam x.5'e çok yakın düşen birkaç pikselde 1 birimlik fark çıkabilir, çünkü 0.299 ile 4899 / 16384 tam olarak aynı sayı değil. İki formül olası 16.777.216 rengin 30.753'ünde (%0,18) 1 birim farklı sonuç veriyor, hiçbirinde fark 1'i geçmiyor. OpenCV Intel IPP ile derlendiyse gri dönüşümü IPP yapar. O durumda tam sayı halinde de birkaç pikselde 1 birimlik fark görülebilir.

## 4. Renk uzayı dönüşümleri (function pointer)

Bütün dönüşümler aynı imzayı taşıyor:

```cpp
typedef void (*DonusumFn)(const uchar* bgr, uchar* out);
```

`donusumler` tablosunda her satırda dönüşümün adı, fonksiyonun adresi ve OpenCV'deki karşılığı var. `renkUzayinaCevir(img, fn)` verilen fonksiyonu her piksele uygular. Sonra aynı resim `cvtColor` ile dönüştürülür ve iki sonuç arasında kanal kanal SAD, farklı değer sayısı ve en büyük fark yazdırılır.

| Dönüşüm | Formül | OpenCV ile hatayı 0 yapmak için |
|---|---|---|
| HSV | V = max, S = (max − min) / max, H = 60° · (…) | OpenCV 8 bitte H'yi 2'ye böler (0–179), S ve V 0–255. Bölmeler 12 bitlik sabit noktalı çarpanlarla yapılıyor (255 / V ve 30 / fark), aynı çarpanlar kullanıldı. |
| YCrCb | Y gri ile aynı, Cr = 128 + 0.713 (R − Y), Cb = 128 + 0.564 (B − Y) | Katsayılar 2¹⁴ ile çarpılmış tam sayılar (11682, 9241). Kanal sırası OpenCV'deki gibi Y, Cr, Cb. Hocanın tablosundaki `Cb = 128 − 0.168736R − 0.331264G + 0.5B` ifadesi 0.564 (B − Y) ile aynı. |
| YUV | U = 128 + 0.492 (B − Y), V = 128 + 0.877 (R − Y) | Katsayılar 8061 ve 14369 (2¹⁴ ile çarpılmış). |
| Lab | sRGB doğrusallaştırma → XYZ (D65) → L\*, a\*, b\* | Kayıt OpenCV'deki gibi L · 255 / 100, a + 128, b + 128. Katsayılar ve beyaz nokta OpenCV'nin değerleri. |
| HSI | I = (R + G + B) / 3, S = 1 − 3 · min / (R + G + B), H = arccos(…) | OpenCV'de karşılığı yok. H / 2 olarak kaydedildi, S ve I 0–255. |

HSV, YCrCb ve YUV'da OpenCV'nin kullandığı tam sayı aritmetiği aynen uygulandığı için hatanın 0 çıkması bekleniyor. Lab'da küçük bir fark kalabilir. OpenCV 8 bitlik Lab'ı formülle değil, önceden hesaplanmış tablolardan ara değer bularak (interpolasyon) hesaplıyor. Bizim fonksiyonumuz formülü double ile tam hesaplıyor. Bu yüzden bazı piksellerde 1–2 birimlik fark çıkabilir. Program bu farkı ayrıca yazdırır.

## 5. X-ray görüntülerini yeniden renklendirme

**Veri.** Ödev metninde klasörün adı "ThreadsRGB" geçiyor, veri setindeki adı `ThreatsRGB`. Bu klasördeki ilk 5 görüntü kullanıldı: `image_0_129`, `image_0_176`, `image_0_194`, `image_0_236`, `image_0_240`. Veri setinin etiketlerine göre beşinde de bıçak var.

**Orijinal renkler ne anlatıyor?** Bu görüntüler çift enerjili bir X-ray tarayıcıdan geliyor. Renk, cismin hangi malzemeden yapıldığını gösteriyor: turuncu organik madde (plastik, kumaş, yiyecek), yeşil karışık ya da hafif metal, mavi metal. Renk ne kadar koyuysa cisim ışını o kadar çok soğurmuş demek.

**Gri dönüşüm.** `griTamSayi` ile (3. maddedeki formül).

**Palet.** Gri değer (0 = en çok soğuran, 255 = boş alan) aşağıdaki noktalar arasında doğrusal geçişle renge çevrildi (`renk.h` → `paletTablosu`):

| Gri değer | Renk (R, G, B) | Anlamı |
|---|---|---|
| 255 | beyaz (255, 255, 255) | boş alan |
| 235 | açık sarı (255, 235, 180) | ince organik |
| 180 | turuncu (245, 170, 90) | organik |
| 120 | yeşil (110, 170, 60) | karışık / ince metal |
| 60 | mavi (40, 110, 230) | metal |
| 0 | lacivert (10, 20, 110) | çok kalın metal |

**Neden bu palet?**

- Güvenlik operatörleri tarayıcı ekranında turuncu–yeşil–mavi koduna alışkın. Aynı sırayı kullanmak, operatörün yeni bir renk anlamı öğrenmesine gerek bırakmıyor.
- Boş alan beyaz kalıyor. Ekranın büyük kısmını kaplayan boş alan renklenmediği için göz doğrudan çantanın içine gidiyor.
- Bıçak gibi en çok soğuran cisimler en koyu ve en doygun renge (mavi, lacivert) düşüyor ve arka plandan ayrılıyor.
- Renklerin parlaklığı griden renge geçerken hep aynı yönde azalıyor. Noktaların parlaklıkları sırasıyla yaklaşık 255, 235, 183, 140, 103, 27. Yani renkli görüntüde de "koyu = yoğun" kuralı bozulmuyor ve gri görüntüdeki bilgi kaybolmuyor.

Karşılaştırma için aynı gri görüntü OpenCV'nin hazır `COLORMAP_JET` paletiyle de renklendirildi (`m5_*_jet.png`). JET'te parlaklık tek yönde değişmiyor: ortadaki sarı ve camgöbeği parlak, iki uç koyu. Bu yüzden koyu–açık sırası bozuluyor. Ayrıca 255'teki boş alan koyu kırmızıya dönüyor ve ekranın çoğu kırmızı oluyor. Kırmızı tehlike rengi olduğu için operatörün dikkatini boş alana çekiyor.

**Orijinal ile fark.** Bizim görüntümüz orijinalle aynı olamaz. Orijinal renk iki farklı enerjideki ölçümden geliyor ve malzemeyi gösteriyor. Gri görüntüde ise yalnızca tek bir parlaklık kalıyor. Parlaklık da cismin malzemesini değil, ışını ne kadar soğurduğunu (kalınlık × yoğunluk) gösteriyor. Bu yüzden bizim palet malzemeyi değil soğurmayı renklendiriyor. Beklenen farklar şunlar:

- Kalın organik cisimler (kitap yığını, sıvı dolu şişe) ışını çok soğurduğu için koyu görünüyor. Bizim palette yeşile ya da maviye düşüp metal gibi görünebiliyor.
- İnce metal cisimler (tel, bıçağın ince kenarı) az soğurduğu için açık görünüyor. Bizim palette yeşile ya da turuncuya düşebiliyor.
- Gri dönüşümde farklı renkler aynı değere düşebiliyor. Örneğin mavi (40, 110, 230) pikselin grisi 103, koyu turuncu (170, 90, 40) pikselinki 108. Biri metal, diğeri organik olduğu halde gri görüntüde neredeyse ayırt edilemiyorlar.

Program bu farkı iki şekilde ölçer ve her görüntü için yazdırır. Birincisi orijinal ile renklendirilmiş görüntü arasındaki ortalama renk farkı (`m5_*_fark.png`, açık yerler farkın büyük olduğu yerler). İkincisi malzeme sınıfının (boş / organik / karışık / metal, HSV tonundan) iki görüntüde aynı çıktığı piksellerin oranı. Her görüntü için orijinal, gri, bizim palet ve JET yan yana `m5_*_panel.png` dosyasında.

## 6. Haftalık ödev: CUDA

`renk_cuda.cu` aynı işleri GPU'da yapıyor. Dönüşüm fonksiyonları `renk.h`'de `__host__ __device__` olarak tanımlı, yani CPU ve GPU aynı kodu çalıştırıyor.

| Madde | Kernel | Nasıl |
|---|---|---|
| 1–2 | `histogramKernel` | Her blok 3 × 256'lık kendi histogramını shared memory'de `atomicAdd` ile tutuyor, blok bitince global histograma ekliyor. Böylece global bellekteki atomik işlem sayısı azalıyor. |
| 3 | `griKernel` | Her thread bir piksel, `griTamSayi` |
| 4 | `donusumKernel` | Hangi dönüşümün yapılacağı kernele function pointer olarak veriliyor. GPU'daki fonksiyon adresleri `__device__` değişkenlerde duruyor (`d_hsv`, `d_lab`, …), host bunları `cudaMemcpyFromSymbol` ile okuyup kernele gönderiyor. |
| 5 | `griKernel` + `paletKernel` | Palet tablosu `__constant__` bellekte. Bütün threadler aynı küçük tabloyu okuduğu için sabit bellek uygun. |

Her GPU sonucu hem CPU'daki aynı fonksiyonla hem OpenCV ile karşılaştırılır. Tam sayı ile çalışan dönüşümlerde (gri, HSV, YCrCb, YUV, palet) GPU ile CPU'nun birebir aynı çıkması bekleniyor. HSI ve Lab'da `acos`, `pow`, `cbrt` kullanılıyor. GPU'nun matematik kütüphanesi bu fonksiyonların son basamağını CPU'dakinden farklı yuvarlayabildiği için tek tük piksellerde 1 birimlik fark çıkabilir.

Program sonunda 3840 × 2160'a büyütülmüş görüntüde gri ve HSV dönüşümlerinin CPU ve GPU sürelerini yazdırır. GPU için iki süre var: yalnızca kernel, bir de bellek kopyalama dahil. Küçük görüntülerde kopyalama süresi kernelin kendisinden uzun sürebildiği için ikisi ayrı ölçülüyor.
