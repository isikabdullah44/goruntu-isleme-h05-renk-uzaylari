// Goruntu Isleme - Hafta 5: Renk Uzaylari
//
// Derleme:
//   g++ -O2 -std=c++17 main.cpp -o renk `pkg-config --cflags --libs opencv4`
// Calistirma:
//   ./renk                    madde 1-4 veri/image_0_129.jpg ile, madde 5 veri/ klasorundeki 5 resimle
//   ./renk baska_resim.jpg    madde 1-4 baska bir renkli resimle
// Sonuc resimleri "sonuclar" klasorune kaydedilir, hata degerleri ekrana yazdirilir.

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "renk.h"

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// ---------------------------------------------------------------- yardimci fonksiyonlar

// iki resim arasindaki farki yazdirir: SAD (mutlak farklar toplami), kanal basina SAD, farkli deger sayisi, en buyuk fark
void farkRaporu(const string& baslik, const Mat& a, const Mat& b) {
    int kanal = a.channels();
    long long sadKanal[3] = {0, 0, 0}, toplam = 0;
    int farkli = 0, enBuyuk = 0;
    for (int y = 0; y < a.rows; y++) {
        const uchar* p = a.ptr<uchar>(y);
        const uchar* q = b.ptr<uchar>(y);
        for (int x = 0; x < a.cols * kanal; x++) {
            int d = abs((int)p[x] - (int)q[x]);  // uchar'da cikarma yapilsaydi negatifler sarmalanirdi
            sadKanal[x % kanal] += d;
            toplam += d;
            if (d) farkli++;
            enBuyuk = max(enBuyuk, d);
        }
    }
    printf("%s SAD = %lld", baslik.c_str(), toplam);
    if (kanal == 3) printf(" (kanal 0: %lld, kanal 1: %lld, kanal 2: %lld)", sadKanal[0], sadKanal[1], sadKanal[2]);
    printf(", farkli deger %d / %d, en buyuk fark %d\n", farkli, a.rows * a.cols * kanal, enBuyuk);
}

// ---------------------------------------------------------------- 1-2) kanal histogramlari

// kendi calcHist: tek kanal, 256 kutu, aralik [0, 256)
void kendiCalcHist(const Mat& img, int kanal, int hist[256]) {
    for (int i = 0; i < 256; i++) hist[i] = 0;
    int kanalSayisi = img.channels();
    for (int y = 0; y < img.rows; y++) {
        const uchar* p = img.ptr<uchar>(y);
        for (int x = 0; x < img.cols; x++) hist[p[x * kanalSayisi + kanal]]++;
    }
}

// her kanal ayri panelde. X-ray resimlerinde 255'teki beyaz zemin tepesi digerlerini ezmesin diye
// cubuk yuksekligi log(1 + sayi) ile olceklendi
Mat histogramlariCiz(const int hist[3][256]) {
    const char* ad[3] = {"B (mavi)", "G (yesil)", "R (kirmizi)"};
    Scalar renk[3] = {Scalar(200, 60, 0), Scalar(0, 150, 0), Scalar(0, 0, 210)};
    vector<Mat> paneller;
    for (int c = 0; c < 3; c++) {
        int W = 512, H = 160;
        Mat p(H, W, CV_8UC3, Scalar(255, 255, 255));
        int enBuyuk = 1;
        for (int i = 0; i < 256; i++) enBuyuk = max(enBuyuk, hist[c][i]);
        for (int i = 0; i < 256; i++) {
            if (hist[c][i] == 0) continue;
            int y = (int)(log(1.0 + hist[c][i]) / log(1.0 + enBuyuk) * (H - 25));
            rectangle(p, Point(i * 2, H - 1 - y), Point(i * 2 + 1, H - 1), renk[c], FILLED);
        }
        putText(p, ad[c], Point(8, 18), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1, LINE_AA);
        line(p, Point(0, H - 1), Point(W - 1, H - 1), Scalar(0, 0, 0));
        paneller.push_back(p);
    }
    Mat out;
    vconcat(paneller, out);
    return out;
}

void madde1_2(const Mat& img) {
    int cvHist[3][256], kendi[3][256];
    for (int c = 0; c < 3; c++) {
        // 1) OpenCV calcHist
        int kanallar[] = {c};
        int boyut[] = {256};
        float aralik[] = {0, 256};
        const float* araliklar[] = {aralik};
        Mat h;
        calcHist(&img, 1, kanallar, Mat(), h, 1, boyut, araliklar);
        for (int i = 0; i < 256; i++) cvHist[c][i] = cvRound(h.at<float>(i));

        // 2) kendi calcHist
        kendiCalcHist(img, c, kendi[c]);
    }
    imwrite("sonuclar/m1_histogram_opencv.png", histogramlariCiz(cvHist));
    imwrite("sonuclar/m2_histogram_kendi.png", histogramlariCiz(kendi));

    const char* ad[3] = {"B", "G", "R"};
    for (int c = 0; c < 3; c++) {
        long long fark = 0, toplam = 0;
        for (int i = 0; i < 256; i++) {
            fark += abs(cvHist[c][i] - kendi[c][i]);
            toplam += kendi[c][i];
        }
        printf("[1-2] %s kanali: OpenCV ile kendi calcHist arasindaki kutu farklari toplami %lld, "
               "kendi histogramin toplami %lld (resimde %d piksel)\n",
               ad[c], fark, toplam, img.rows * img.cols);
    }
}

// ---------------------------------------------------------------- 3) gri donusum ve SAD

Mat griyeCevir(const Mat& img, uchar (*fn)(int, int, int)) {
    Mat out(img.size(), CV_8U);
    for (int y = 0; y < img.rows; y++) {
        const uchar* p = img.ptr<uchar>(y);
        uchar* o = out.ptr<uchar>(y);
        for (int x = 0; x < img.cols; x++) o[x] = fn(p[3 * x], p[3 * x + 1], p[3 * x + 2]);
    }
    return out;
}

void madde3(const Mat& img) {
    Mat cvGri;
    cvtColor(img, cvGri, COLOR_BGR2GRAY);
    Mat ondalik = griyeCevir(img, griOndalik);
    Mat tamSayi = griyeCevir(img, griTamSayi);
    imwrite("sonuclar/m3_gri_opencv.png", cvGri);
    imwrite("sonuclar/m3_gri_kendi.png", tamSayi);

    farkRaporu("[3] gri, OpenCV - kendi (ondalikli formul) :", cvGri, ondalik);
    farkRaporu("[3] gri, OpenCV - kendi (tam sayi formul)  :", cvGri, tamSayi);
}

// ---------------------------------------------------------------- 4) renk uzayi donusumleri

struct Donusum {
    const char* ad;
    const char* dosya;
    DonusumFn fn;  // function pointer
    int cvKod;     // OpenCV karsiligi, yoksa -1
};

const Donusum donusumler[] = {
    {"HSV", "hsv", bgrToHsv, COLOR_BGR2HSV},
    {"HSI", "hsi", bgrToHsi, -1},
    {"YCrCb", "ycrcb", bgrToYCrCb, COLOR_BGR2YCrCb},
    {"YUV", "yuv", bgrToYuv, COLOR_BGR2YUV},
    {"Lab", "lab", bgrToLab, COLOR_BGR2Lab},
};

// verilen donusum fonksiyonunu her piksele uygular
Mat renkUzayinaCevir(const Mat& img, DonusumFn fn) {
    Mat out(img.size(), CV_8UC3);
    for (int y = 0; y < img.rows; y++) {
        const uchar* p = img.ptr<uchar>(y);
        uchar* o = out.ptr<uchar>(y);
        for (int x = 0; x < img.cols; x++) fn(p + 3 * x, o + 3 * x);
    }
    return out;
}

void madde4(const Mat& img) {
    for (const Donusum& d : donusumler) {
        Mat kendi = renkUzayinaCevir(img, d.fn);
        imwrite(string("sonuclar/m4_") + d.dosya + ".png", kendi);
        if (d.cvKod < 0) {
            printf("[4] %-5s : OpenCV'de karsiligi yok, sadece kendi fonksiyonumuz\n", d.ad);
            continue;
        }
        Mat cvSonuc;
        cvtColor(img, cvSonuc, d.cvKod);
        char baslik[64];
        snprintf(baslik, sizeof baslik, "[4] %-5s : OpenCV - kendi", d.ad);
        farkRaporu(baslik, cvSonuc, kendi);
    }
}

// ---------------------------------------------------------------- 5) X-ray resimlerini yeniden renklendirme

// cift enerjili X-ray renk koduna gore kaba malzeme sinifi (HSV tonundan):
// 0 bos, 1 organik (turuncu-sari), 2 karisik (yesil), 3 metal (mavi-lacivert)
int malzemeSinifi(const uchar* bgr) {
    uchar hsv[3];
    bgrToHsv(bgr, hsv);
    if (hsv[2] < 40) return 3;  // neredeyse siyah: isini hic gecirmeyen kalin metal
    if (hsv[1] < 50) return 0;  // doygunlugu dusuk, beyaza yakin: bos alan
    int h = hsv[0];
    if (h < 35 || h >= 140) return 1;
    if (h < 90) return 2;
    return 3;
}

Mat etiketle(const Mat& img, const string& yazi) {
    Mat out = img.clone();
    rectangle(out, Point(0, 0), Point(out.cols - 1, 26), Scalar(0, 0, 0), FILLED);
    putText(out, yazi, Point(6, 19), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 1, LINE_AA);
    return out;
}

void madde5(const string& klasor) {
    if (!fs::exists(klasor)) {
        printf("[5] klasor bulunamadi: %s\n", klasor.c_str());
        return;
    }
    vector<fs::path> dosyalar;
    for (auto& d : fs::directory_iterator(klasor)) {
        string uzanti = d.path().extension().string();
        if (uzanti == ".jpg" || uzanti == ".png") dosyalar.push_back(d.path());
    }
    sort(dosyalar.begin(), dosyalar.end());
    if (dosyalar.size() > 5) dosyalar.resize(5);

    uchar lut[256][3];
    paletTablosu(lut);

    for (auto& yol : dosyalar) {
        Mat img = imread(yol.string(), IMREAD_COLOR);
        if (img.empty()) continue;
        string ad = yol.stem().string();

        Mat gri = griyeCevir(img, griTamSayi);
        Mat renkli(img.size(), CV_8UC3);
        for (int y = 0; y < img.rows; y++) {
            const uchar* g = gri.ptr<uchar>(y);
            uchar* o = renkli.ptr<uchar>(y);
            for (int x = 0; x < img.cols; x++)
                for (int c = 0; c < 3; c++) o[3 * x + c] = lut[g[x]][c];
        }
        Mat jet;  // karsilastirma icin hazir bir palet
        applyColorMap(gri, jet, COLORMAP_JET);

        // orijinal ile bizim renklendirmemiz arasindaki fark
        Mat fark(img.size(), CV_8U);
        double toplamFark = 0;
        long long ayni = 0, dolu = 0, ayniDolu = 0;
        for (int y = 0; y < img.rows; y++) {
            const uchar* p = img.ptr<uchar>(y);
            const uchar* q = renkli.ptr<uchar>(y);
            uchar* f = fark.ptr<uchar>(y);
            for (int x = 0; x < img.cols; x++) {
                int d = (abs(p[3 * x] - q[3 * x]) + abs(p[3 * x + 1] - q[3 * x + 1]) + abs(p[3 * x + 2] - q[3 * x + 2])) / 3;
                f[x] = (uchar)d;
                toplamFark += d;
                int s1 = malzemeSinifi(p + 3 * x), s2 = malzemeSinifi(q + 3 * x);
                if (s1 == s2) ayni++;
                if (s1 != 0) {
                    dolu++;
                    if (s1 == s2) ayniDolu++;
                }
            }
        }
        int n = img.rows * img.cols;

        imwrite("sonuclar/m5_" + ad + "_gri.png", gri);
        imwrite("sonuclar/m5_" + ad + "_renkli.png", renkli);
        imwrite("sonuclar/m5_" + ad + "_jet.png", jet);
        imwrite("sonuclar/m5_" + ad + "_fark.png", fark);

        Mat gri3;
        cvtColor(gri, gri3, COLOR_GRAY2BGR);
        Mat panel;
        hconcat(vector<Mat>{etiketle(img, "orijinal"), etiketle(gri3, "gri"), etiketle(renkli, "bizim palet"),
                            etiketle(jet, "JET")},
                panel);
        imwrite("sonuclar/m5_" + ad + "_panel.png", panel);

        printf("[5] %s: orijinal ile renklendirilmis arasindaki ortalama fark %.1f (0-255), "
               "malzeme sinifi ayni olan piksel %%%.1f (orijinalde bos olmayan piksellerde %%%.1f)\n",
               ad.c_str(), toplamFark / n, 100.0 * ayni / n, dolu ? 100.0 * ayniDolu / dolu : 0.0);
    }
}

// ----------------------------------------------------------------

int main(int argc, char** argv) {
    fs::create_directories("sonuclar");
    string yol = argc > 1 ? argv[1] : "veri/image_0_129.jpg";
    Mat img = imread(yol, IMREAD_COLOR);
    if (img.empty()) {
        printf("resim acilamadi: %s\n", yol.c_str());
        return 1;
    }
    printf("resim: %s (%dx%d)\n", yol.c_str(), img.cols, img.rows);

    madde1_2(img);
    madde3(img);
    madde4(img);
    madde5("veri");
    return 0;
}
