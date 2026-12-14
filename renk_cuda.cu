// Goruntu Isleme - Hafta 5, haftalik odev: butun gorevlerin CUDA ile yeniden gerceklenmesi
//
// Derleme (NVIDIA GPU ve CUDA Toolkit gerekir):
//   nvcc -O2 -std=c++17 renk_cuda.cu -o renk_cuda `pkg-config --cflags --libs opencv4`
// Calistirma:
//   ./renk_cuda                  madde 1-4 veri/image_0_129.jpg ile, madde 5 veri/ klasorundeki 5 resimle
//   ./renk_cuda baska_resim.jpg
// Sonuc resimleri "sonuclar/cuda" klasorune kaydedilir. Her GPU sonucu hem CPU'daki kendi
// fonksiyonumuzla hem de OpenCV ile karsilastirilir.

#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "renk.h"

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

#define CUDA_KONTROL(x)                                                                         \
    do {                                                                                        \
        cudaError_t e = (x);                                                                    \
        if (e != cudaSuccess) {                                                                 \
            printf("CUDA hatasi: %s (%s:%d)\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)

const int BLOK = 256;

// ---------------------------------------------------------------- kerneller

// 1-2) histogram: her blok 3 x 256'lik kendi histogramini shared memory'de tutar
// (atomicAdd shared memory'de hizli), blok bitince sonucu global histograma ekler
__global__ void histogramKernel(const uchar* img, int n, unsigned int* hist) {
    __shared__ unsigned int yerel[3 * 256];
    for (int i = threadIdx.x; i < 3 * 256; i += blockDim.x) yerel[i] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        atomicAdd(&yerel[img[3 * i]], 1u);
        atomicAdd(&yerel[256 + img[3 * i + 1]], 1u);
        atomicAdd(&yerel[512 + img[3 * i + 2]], 1u);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < 3 * 256; i += blockDim.x)
        if (yerel[i]) atomicAdd(&hist[i], yerel[i]);
}

// 3) gri: her thread bir piksel
__global__ void griKernel(const uchar* img, uchar* gri, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gri[i] = griTamSayi(img[3 * i], img[3 * i + 1], img[3 * i + 2]);
}

// 4) renk uzayi donusumu: hangi donusumun yapilacagi function pointer ile verilir
__global__ void donusumKernel(const uchar* img, uchar* out, int n, DonusumFn fn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) fn(img + 3 * i, out + 3 * i);
}

// GPU tarafindaki fonksiyonlarin adresleri. Host bu adresleri cudaMemcpyFromSymbol ile okuyup kernele verir.
__device__ DonusumFn d_hsv = bgrToHsv;
__device__ DonusumFn d_hsi = bgrToHsi;
__device__ DonusumFn d_ycrcb = bgrToYCrCb;
__device__ DonusumFn d_yuv = bgrToYuv;
__device__ DonusumFn d_lab = bgrToLab;

// 5) palet tablosu sabit bellekte (butun threadler ayni tabloyu okur)
__constant__ uchar c_palet[256 * 3];

__global__ void paletKernel(const uchar* gri, uchar* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int g = gri[i];
        out[3 * i] = c_palet[3 * g];
        out[3 * i + 1] = c_palet[3 * g + 1];
        out[3 * i + 2] = c_palet[3 * g + 2];
    }
}

// ---------------------------------------------------------------- yardimci fonksiyonlar

int blokSayisi(int n) { return (n + BLOK - 1) / BLOK; }

void farkRaporu(const string& baslik, const Mat& a, const Mat& b) {
    long long toplam = 0;
    int farkli = 0, enBuyuk = 0;
    int kanal = a.channels();
    for (int y = 0; y < a.rows; y++) {
        const uchar* p = a.ptr<uchar>(y);
        const uchar* q = b.ptr<uchar>(y);
        for (int x = 0; x < a.cols * kanal; x++) {
            int d = abs((int)p[x] - (int)q[x]);
            toplam += d;
            if (d) farkli++;
            enBuyuk = max(enBuyuk, d);
        }
    }
    printf("%s SAD = %lld, farkli deger %d / %d, en buyuk fark %d\n", baslik.c_str(), toplam, farkli,
           a.rows * a.cols * kanal, enBuyuk);
}

// CPU tarafinda ayni fonksiyonla piksel piksel donusum (GPU sonucunu kontrol etmek icin)
Mat cpuDonustur(const Mat& img, DonusumFn fn) {
    Mat out(img.size(), CV_8UC3);
    for (int y = 0; y < img.rows; y++) {
        const uchar* p = img.ptr<uchar>(y);
        uchar* o = out.ptr<uchar>(y);
        for (int x = 0; x < img.cols; x++) fn(p + 3 * x, o + 3 * x);
    }
    return out;
}

Mat cpuGri(const Mat& img) {
    Mat out(img.size(), CV_8U);
    for (int y = 0; y < img.rows; y++) {
        const uchar* p = img.ptr<uchar>(y);
        uchar* o = out.ptr<uchar>(y);
        for (int x = 0; x < img.cols; x++) o[x] = griTamSayi(p[3 * x], p[3 * x + 1], p[3 * x + 2]);
    }
    return out;
}

// GPU suresi (ms), cudaEvent ile
float gpuSure(const function<void()>& f) {
    cudaEvent_t bas, son;
    cudaEventCreate(&bas);
    cudaEventCreate(&son);
    cudaEventRecord(bas);
    f();
    cudaEventRecord(son);
    cudaEventSynchronize(son);
    float ms = 0;
    cudaEventElapsedTime(&ms, bas, son);
    cudaEventDestroy(bas);
    cudaEventDestroy(son);
    return ms;
}

double cpuSure(const function<void()>& f) {
    auto t0 = chrono::high_resolution_clock::now();
    f();
    auto t1 = chrono::high_resolution_clock::now();
    return chrono::duration<double, milli>(t1 - t0).count();
}

// GPU'da bir resim: giris (3 kanal), gri (1 kanal), cikis (3 kanal)
struct GpuTampon {
    uchar *img = nullptr, *gri = nullptr, *out = nullptr;
    int n = 0;
    void ayir(int piksel) {
        n = piksel;
        CUDA_KONTROL(cudaMalloc(&img, 3 * n));
        CUDA_KONTROL(cudaMalloc(&gri, n));
        CUDA_KONTROL(cudaMalloc(&out, 3 * n));
    }
    void birak() {
        cudaFree(img);
        cudaFree(gri);
        cudaFree(out);
    }
};

// ---------------------------------------------------------------- 1-2) histogram

void madde1_2(const Mat& img, GpuTampon& t, unsigned int* d_hist) {
    int n = t.n;
    int bloklar = min(blokSayisi(n), 1024);
    CUDA_KONTROL(cudaMemset(d_hist, 0, 3 * 256 * sizeof(unsigned int)));
    histogramKernel<<<bloklar, BLOK>>>(t.img, n, d_hist);
    CUDA_KONTROL(cudaGetLastError());
    unsigned int gpuHist[3 * 256];
    CUDA_KONTROL(cudaMemcpy(gpuHist, d_hist, sizeof gpuHist, cudaMemcpyDeviceToHost));

    const char* ad[3] = {"B", "G", "R"};
    for (int c = 0; c < 3; c++) {
        int kanallar[] = {c};
        int boyut[] = {256};
        float aralik[] = {0, 256};
        const float* araliklar[] = {aralik};
        Mat h;
        calcHist(&img, 1, kanallar, Mat(), h, 1, boyut, araliklar);
        long long fark = 0;
        for (int i = 0; i < 256; i++) fark += abs((long long)gpuHist[c * 256 + i] - cvRound(h.at<float>(i)));
        printf("[1-2] %s kanali: GPU histogrami ile OpenCV calcHist arasindaki kutu farklari toplami %lld\n", ad[c], fark);
    }
}

// ---------------------------------------------------------------- 3) gri

void madde3(const Mat& img, GpuTampon& t) {
    griKernel<<<blokSayisi(t.n), BLOK>>>(t.img, t.gri, t.n);
    CUDA_KONTROL(cudaGetLastError());
    Mat gpuGri(img.size(), CV_8U);
    CUDA_KONTROL(cudaMemcpy(gpuGri.data, t.gri, t.n, cudaMemcpyDeviceToHost));
    imwrite("sonuclar/cuda/m3_gri_gpu.png", gpuGri);

    Mat cvGri;
    cvtColor(img, cvGri, COLOR_BGR2GRAY);
    farkRaporu("[3] gri, OpenCV - GPU  :", cvGri, gpuGri);
    farkRaporu("[3] gri, CPU    - GPU  :", cpuGri(img), gpuGri);
}

// ---------------------------------------------------------------- 4) renk uzaylari

struct GpuDonusum {
    const char* ad;
    const char* dosya;
    const DonusumFn* sembol;  // GPU'daki function pointer degiskeni
    DonusumFn cpuFn;          // ayni fonksiyonun CPU hali
    int cvKod;                // OpenCV karsiligi, yoksa -1
};

void madde4(const Mat& img, GpuTampon& t) {
    const GpuDonusum donusumler[] = {
        {"HSV", "hsv", &d_hsv, bgrToHsv, COLOR_BGR2HSV},
        {"HSI", "hsi", &d_hsi, bgrToHsi, -1},
        {"YCrCb", "ycrcb", &d_ycrcb, bgrToYCrCb, COLOR_BGR2YCrCb},
        {"YUV", "yuv", &d_yuv, bgrToYuv, COLOR_BGR2YUV},
        {"Lab", "lab", &d_lab, bgrToLab, COLOR_BGR2Lab},
    };
    for (const GpuDonusum& d : donusumler) {
        DonusumFn gpuFn;
        CUDA_KONTROL(cudaMemcpyFromSymbol(&gpuFn, *d.sembol, sizeof(DonusumFn)));
        donusumKernel<<<blokSayisi(t.n), BLOK>>>(t.img, t.out, t.n, gpuFn);
        CUDA_KONTROL(cudaGetLastError());
        Mat gpuSonuc(img.size(), CV_8UC3);
        CUDA_KONTROL(cudaMemcpy(gpuSonuc.data, t.out, 3 * t.n, cudaMemcpyDeviceToHost));
        imwrite(string("sonuclar/cuda/m4_") + d.dosya + "_gpu.png", gpuSonuc);

        char baslik[64];
        snprintf(baslik, sizeof baslik, "[4] %-5s : CPU    - GPU", d.ad);
        farkRaporu(baslik, cpuDonustur(img, d.cpuFn), gpuSonuc);
        if (d.cvKod >= 0) {
            Mat cvSonuc;
            cvtColor(img, cvSonuc, d.cvKod);
            snprintf(baslik, sizeof baslik, "[4] %-5s : OpenCV - GPU", d.ad);
            farkRaporu(baslik, cvSonuc, gpuSonuc);
        }
    }
}

// ---------------------------------------------------------------- 5) X-ray yeniden renklendirme

void madde5(const string& klasor, const uchar lut[256][3]) {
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

    for (auto& yol : dosyalar) {
        Mat img = imread(yol.string(), IMREAD_COLOR);
        if (img.empty()) continue;
        if (!img.isContinuous()) img = img.clone();
        string ad = yol.stem().string();

        GpuTampon t;
        t.ayir(img.rows * img.cols);
        CUDA_KONTROL(cudaMemcpy(t.img, img.data, 3 * t.n, cudaMemcpyHostToDevice));
        griKernel<<<blokSayisi(t.n), BLOK>>>(t.img, t.gri, t.n);
        paletKernel<<<blokSayisi(t.n), BLOK>>>(t.gri, t.out, t.n);
        CUDA_KONTROL(cudaGetLastError());
        Mat gpuRenkli(img.size(), CV_8UC3);
        CUDA_KONTROL(cudaMemcpy(gpuRenkli.data, t.out, 3 * t.n, cudaMemcpyDeviceToHost));
        t.birak();
        imwrite("sonuclar/cuda/m5_" + ad + "_renkli_gpu.png", gpuRenkli);

        // CPU'da ayni tabloyla
        Mat gri = cpuGri(img), cpuRenkli(img.size(), CV_8UC3);
        for (int y = 0; y < img.rows; y++)
            for (int x = 0; x < img.cols; x++)
                for (int c = 0; c < 3; c++) cpuRenkli.ptr<uchar>(y)[3 * x + c] = lut[gri.ptr<uchar>(y)[x]][c];
        farkRaporu("[5] " + ad + ": CPU - GPU", cpuRenkli, gpuRenkli);
    }
}

// ---------------------------------------------------------------- CPU / GPU sure karsilastirmasi

void sureKarsilastirma(const Mat& img) {
    Mat buyuk;
    resize(img, buyuk, Size(3840, 2160));  // 4K, kucuk resimde GPU'yu baslatma maliyeti baskin olur
    int n = buyuk.rows * buyuk.cols;
    GpuTampon t;
    t.ayir(n);
    DonusumFn gpuHsv;
    CUDA_KONTROL(cudaMemcpyFromSymbol(&gpuHsv, d_hsv, sizeof(DonusumFn)));

    // isinma
    CUDA_KONTROL(cudaMemcpy(t.img, buyuk.data, 3 * n, cudaMemcpyHostToDevice));
    griKernel<<<blokSayisi(n), BLOK>>>(t.img, t.gri, n);
    CUDA_KONTROL(cudaDeviceSynchronize());

    Mat sonuc(buyuk.size(), CV_8UC3);
    double cpuG = cpuSure([&] { cpuGri(buyuk); });
    double cpuH = cpuSure([&] { cpuDonustur(buyuk, bgrToHsv); });
    float gpuG = gpuSure([&] { griKernel<<<blokSayisi(n), BLOK>>>(t.img, t.gri, n); });
    float gpuH = gpuSure([&] { donusumKernel<<<blokSayisi(n), BLOK>>>(t.img, t.out, n, gpuHsv); });
    float gpuHTransfer = gpuSure([&] {
        cudaMemcpy(t.img, buyuk.data, 3 * n, cudaMemcpyHostToDevice);
        donusumKernel<<<blokSayisi(n), BLOK>>>(t.img, t.out, n, gpuHsv);
        cudaMemcpy(sonuc.data, t.out, 3 * n, cudaMemcpyDeviceToHost);
    });
    t.birak();

    printf("[sure] 3840x2160 resim:\n");
    printf("  gri : CPU %8.2f ms | GPU kernel %7.2f ms\n", cpuG, gpuG);
    printf("  HSV : CPU %8.2f ms | GPU kernel %7.2f ms | GPU kopyalama dahil %7.2f ms\n", cpuH, gpuH, gpuHTransfer);
}

// ----------------------------------------------------------------

int main(int argc, char** argv) {
    int cihazSayisi = 0;
    if (cudaGetDeviceCount(&cihazSayisi) != cudaSuccess || cihazSayisi == 0) {
        printf("CUDA destekli GPU bulunamadi\n");
        return 1;
    }
    cudaDeviceProp ozellik;
    CUDA_KONTROL(cudaGetDeviceProperties(&ozellik, 0));
    printf("GPU: %s\n", ozellik.name);

    fs::create_directories("sonuclar/cuda");
    string yol = argc > 1 ? argv[1] : "veri/image_0_129.jpg";
    Mat img = imread(yol, IMREAD_COLOR);
    if (img.empty()) {
        printf("resim acilamadi: %s\n", yol.c_str());
        return 1;
    }
    if (!img.isContinuous()) img = img.clone();
    printf("resim: %s (%dx%d)\n", yol.c_str(), img.cols, img.rows);

    uchar lut[256][3];
    paletTablosu(lut);
    CUDA_KONTROL(cudaMemcpyToSymbol(c_palet, lut, sizeof(c_palet)));

    GpuTampon t;
    t.ayir(img.rows * img.cols);
    CUDA_KONTROL(cudaMemcpy(t.img, img.data, 3 * t.n, cudaMemcpyHostToDevice));
    unsigned int* d_hist;
    CUDA_KONTROL(cudaMalloc(&d_hist, 3 * 256 * sizeof(unsigned int)));

    madde1_2(img, t, d_hist);
    madde3(img, t);
    madde4(img, t);
    cudaFree(d_hist);
    t.birak();

    madde5("veri", lut);
    sureKarsilastirma(img);
    return 0;
}
