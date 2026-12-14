// Goruntu Isleme - Hafta 5: Renk Uzaylari
//
// Piksel basina renk donusumleri. Ayni fonksiyonlar hem main.cpp (CPU) hem de
// renk_cuda.cu (GPU) tarafindan kullanilir, bu yuzden __host__ __device__ olarak tanimli.
// Butun fonksiyonlar OpenCV gibi BGR sirasiyla calisir: p[0] = B, p[1] = G, p[2] = R.

#pragma once
#include <math.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

typedef unsigned char uchar;

// renk uzayi donusumu icin ortak imza: bir BGR piksel alir, 3 kanalli sonucu yazar
typedef void (*DonusumFn)(const uchar* bgr, uchar* out);

HD inline int yuvarla(double x) { return (int)floor(x + 0.5); }
HD inline uchar doyur(int x) { return (uchar)(x < 0 ? 0 : (x > 255 ? 255 : x)); }

// ---------------------------------------------------------------- gri

// ders formulu: Y = 0.299R + 0.587G + 0.114B, en yakin tam sayiya yuvarlanir
HD inline uchar griOndalik(int b, int g, int r) { return doyur(yuvarla(0.299 * r + 0.587 * g + 0.114 * b)); }

// ayni formul, OpenCV'nin 8 bit icin kullandigi tam sayi hali:
// katsayilar 2^14 ile carpilmis (0.299*16384 = 4899, 0.587*16384 = 9617, 0.114*16384 = 1868),
// 2^13 eklenip 14 bit saga kaydirilinca en yakin tam sayiya yuvarlanmis olur
HD inline uchar griTamSayi(int b, int g, int r) { return (uchar)((b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14); }

// ---------------------------------------------------------------- HSV

// V = max, S = (max - min) / max, H = 60 * (...) derece. OpenCV 8 bit olcegi: H/2 (0-179), S ve V 0-255.
// OpenCV bolmeleri 12 bitlik sabit noktali carpanlarla yapiyor; ayni carpanlar burada da kullanildi.
HD inline void bgrToHsv(const uchar* p, uchar* o) {
    int b = p[0], g = p[1], r = p[2];
    int v = b > g ? b : g;
    v = v > r ? v : r;
    int mn = b < g ? b : g;
    mn = mn < r ? mn : r;
    int fark = v - mn;

    int sCarpan = v ? (int)((255 << 12) / (double)v + 0.5) : 0;             // 255 / V
    int hCarpan = fark ? (int)((180 << 12) / (6.0 * fark) + 0.5) : 0;       // 30 / fark  (60 derece / 2)
    int s = (fark * sCarpan + (1 << 11)) >> 12;

    int h;
    if (v == r)
        h = g - b;
    else if (v == g)
        h = b - r + 2 * fark;
    else
        h = r - g + 4 * fark;
    h = (h * hCarpan + (1 << 11)) >> 12;
    if (h < 0) h += 180;

    o[0] = doyur(h);
    o[1] = (uchar)s;
    o[2] = (uchar)v;
}

// ---------------------------------------------------------------- HSI (OpenCV'de yok)

// I = (R+G+B)/3, S = 1 - 3*min/(R+G+B), H = acos(...) (B > G ise 360 - H). Kayit: H/2, S*255, I*255
HD inline void bgrToHsi(const uchar* p, uchar* o) {
    double b = p[0] / 255.0, g = p[1] / 255.0, r = p[2] / 255.0;
    double toplam = r + g + b;
    double mn = b < g ? b : g;
    mn = mn < r ? mn : r;
    double I = toplam / 3;
    double S = toplam > 0 ? 1 - 3 * mn / toplam : 0;

    double H = 0;  // gri pikselde (R = G = B) ton tanimsiz, 0 alindi
    double pay = 0.5 * ((r - g) + (r - b));
    double payda = sqrt((r - g) * (r - g) + (r - b) * (g - b));
    if (payda > 1e-12) {
        double c = pay / payda;
        c = c > 1 ? 1 : (c < -1 ? -1 : c);
        H = acos(c) * 180.0 / 3.14159265358979323846;
        if (b > g) H = 360 - H;
    }
    o[0] = doyur(yuvarla(H / 2));
    o[1] = doyur(yuvarla(S * 255));
    o[2] = doyur(yuvarla(I * 255));
}

// ---------------------------------------------------------------- YCrCb ve YUV (BT.601)

// Y gri ile ayni. Cr = 128 + 0.713 (R - Y), Cb = 128 + 0.564 (B - Y).
// Hocanin tablosundaki Cb = 128 - 0.168736R - 0.331264G + 0.5B ifadesi 0.564 (B - Y) ile aynidir.
// Katsayilar yine 2^14 ile carpilmis: 0.713 -> 11682, 0.564 -> 9241. Kanal sirasi OpenCV gibi Y, Cr, Cb.
HD inline void bgrToYCrCb(const uchar* p, uchar* o) {
    int b = p[0], g = p[1], r = p[2];
    int y = (b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14;
    int cr = ((r - y) * 11682 + (128 << 14) + (1 << 13)) >> 14;
    int cb = ((b - y) * 9241 + (128 << 14) + (1 << 13)) >> 14;
    o[0] = (uchar)y;
    o[1] = doyur(cr);
    o[2] = doyur(cb);
}

// U = 128 + 0.492 (B - Y), V = 128 + 0.877 (R - Y). 0.492 -> 8061, 0.877 -> 14369. Kanal sirasi Y, U, V.
HD inline void bgrToYuv(const uchar* p, uchar* o) {
    int b = p[0], g = p[1], r = p[2];
    int y = (b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14;
    int u = ((b - y) * 8061 + (128 << 14) + (1 << 13)) >> 14;
    int v = ((r - y) * 14369 + (128 << 14) + (1 << 13)) >> 14;
    o[0] = (uchar)y;
    o[1] = doyur(u);
    o[2] = doyur(v);
}

// ---------------------------------------------------------------- CIE Lab

HD inline double srgbDogrusal(double c) { return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4); }

HD inline double labF(double t) {
    const double e = 6.0 / 29.0;
    return t > e * e * e ? cbrt(t) : t / (3 * e * e) + 4.0 / 29.0;
}

// sRGB -> dogrusal RGB -> XYZ (D65) -> Lab. Katsayilar ve beyaz nokta OpenCV'nin kullandigi degerler.
// 8 bit kayit: L * 255 / 100, a + 128, b + 128
HD inline void bgrToLab(const uchar* p, uchar* o) {
    double b = srgbDogrusal(p[0] / 255.0), g = srgbDogrusal(p[1] / 255.0), r = srgbDogrusal(p[2] / 255.0);
    double X = 0.412453 * r + 0.357580 * g + 0.180423 * b;
    double Y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    double Z = 0.019334 * r + 0.119193 * g + 0.950227 * b;
    double fx = labF(X / 0.950456), fy = labF(Y), fz = labF(Z / 1.088754);
    double L = 116 * fy - 16;
    double A = 500 * (fx - fy);
    double Bb = 200 * (fy - fz);
    o[0] = doyur(yuvarla(L * 255 / 100));
    o[1] = doyur(yuvarla(A + 128));
    o[2] = doyur(yuvarla(Bb + 128));
}

// ---------------------------------------------------------------- X-ray paleti (madde 5)

// gri seviye -> BGR renk tablosu. 0 = isini en cok soguran bolge, 255 = bos alan.
// Baglanti noktalari arasinda dogrusal gecis yapilir. Gerekcesi README'de.
inline void paletTablosu(uchar lut[256][3]) {
    // gri,  B,   G,   R
    const int nokta[6][4] = {
        {0, 110, 20, 10},      // lacivert: cok kalin / yogun metal
        {60, 230, 110, 40},    // mavi: metal
        {120, 60, 170, 110},   // yesil: karisik ya da ince metal
        {180, 90, 170, 245},   // turuncu: organik
        {235, 180, 235, 255},  // acik sari: ince organik
        {255, 255, 255, 255},  // beyaz: bos alan
    };
    for (int gri = 0; gri < 256; gri++) {
        int k = 0;
        while (k < 4 && gri > nokta[k + 1][0]) k++;
        double t = (double)(gri - nokta[k][0]) / (nokta[k + 1][0] - nokta[k][0]);
        for (int c = 0; c < 3; c++) lut[gri][c] = doyur(yuvarla(nokta[k][c + 1] + t * (nokta[k + 1][c + 1] - nokta[k][c + 1])));
    }
}
