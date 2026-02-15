// restore_noise_fast.cpp - Versione ottimizzata per speed
// Build: g++ -O3 -std=c++17 -fopenmp -march=native denoiser_fast.cpp -o denoiser_fast
//
// Ottimizzazioni:
// - OpenMP parallelizzazione
// - Lookup table per exp() (range kernel)
// - Loop tiling per cache
// - Separable filter approximation (opzionale)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>
#include <iostream>
#include <chrono>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

static inline float clamp01(float v){ return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
static inline float mixf(float a, float b, float t){ return a*(1.f-t) + b*t; }
static inline float lum(float r, float g, float b){ return 0.299f*r + 0.587f*g + 0.114f*b; }

static bool load_png_rgb(const char* path, std::vector<float>& img, int& w, int& h) {
    int n = 0;
    unsigned char* data = stbi_load(path, &w, &h, &n, 3);
    if (!data) return false;
    img.resize((size_t)w*h*3);
    for (size_t i = 0; i < img.size(); ++i) img[i] = data[i] / 255.f;
    stbi_image_free(data);
    return true;
}

static bool save_png_rgb8(const char* path, const std::vector<float>& img, int w, int h) {
    std::vector<unsigned char> out((size_t)w*h*3);
    for (size_t i = 0; i < out.size(); ++i) out[i] = (unsigned char)std::lround(clamp01(img[i]) * 255.f);
    return stbi_write_png(path, w, h, 3, out.data(), w*3) != 0;
}

static void resize_bilinear_rgb(
    const std::vector<float>& src, int sw, int sh,
    std::vector<float>& dst, int dw, int dh
){
    dst.assign((size_t)dw*dh*3, 0.f);
    if (sw == dw && sh == dh) { dst = src; return; }

    const float sx = (sw - 1) / float(std::max(1, dw - 1));
    const float sy = (sh - 1) / float(std::max(1, dh - 1));

    for (int y = 0; y < dh; ++y) {
        float fy = y * sy;
        int y0 = (int)std::floor(fy);
        int y1 = std::min(y0 + 1, sh - 1);
        float ty = fy - y0;

        for (int x = 0; x < dw; ++x) {
            float fx = x * sx;
            int x0 = (int)std::floor(fx);
            int x1 = std::min(x0 + 1, sw - 1);
            float tx = fx - x0;

            for (int c = 0; c < 3; ++c) {
                float v00 = src[(y0*sw + x0)*3 + c];
                float v10 = src[(y0*sw + x1)*3 + c];
                float v01 = src[(y1*sw + x0)*3 + c];
                float v11 = src[(y1*sw + x1)*3 + c];

                float v0 = v00*(1-tx) + v10*tx;
                float v1 = v01*(1-tx) + v11*tx;
                dst[(y*dw + x)*3 + c] = v0*(1-ty) + v1*ty;
            }
        }
    }
}

static void rgb_to_luma(const std::vector<float>& rgb, int w, int h, std::vector<float>& y){
    y.assign((size_t)w*h, 0.f);
    for(int i=0;i<w*h;++i) y[i] = lum(rgb[i*3+0], rgb[i*3+1], rgb[i*3+2]);
}

static float estimate_sigma_mad_global(const std::vector<float>& f0, const std::vector<float>& fT, int w, int h){
    std::vector<float> d; d.reserve((size_t)w*h);
    for(int i=0;i<w*h;++i){
        float y0v = lum(f0[i*3+0], f0[i*3+1], f0[i*3+2]);
        float yTv = lum(fT[i*3+0], fT[i*3+1], fT[i*3+2]);
        d.push_back(yTv - y0v);
    }
    auto mid = d.begin() + d.size()/2;
    std::nth_element(d.begin(), mid, d.end());
    float med = *mid;

    for(auto& v: d) v = std::fabs(v - med);
    std::nth_element(d.begin(), mid, d.end());
    float mad = *mid;

    float sigma = 1.4826f * mad;
    sigma = std::max(0.0025f, std::min(sigma, 0.25f));
    return sigma;
}

// ---------------- OTTIMIZZAZIONE 1: Lookup table per exp ----------------
static constexpr int EXP_TABLE_SIZE = 1024;
static float exp_table[EXP_TABLE_SIZE];
static bool exp_table_init = false;

static void init_exp_table() {
    if (exp_table_init) return;
    for (int i = 0; i < EXP_TABLE_SIZE; ++i) {
        float x = -6.0f * i / (EXP_TABLE_SIZE - 1); // x in [-6, 0]
        exp_table[i] = std::exp(x);
    }
    exp_table_init = true;
}

static inline float fast_exp(float x) {
    // x deve essere negativo o zero per questa approx
    if (x <= -6.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    int idx = (int)((-x / 6.0f) * (EXP_TABLE_SIZE - 1));
    idx = std::max(0, std::min(EXP_TABLE_SIZE - 1, idx));
    return exp_table[idx];
}

// ---------------- OTTIMIZZAZIONE 2: Fast Joint Bilateral ----------------
static void joint_bilateral_filter_fast(
    const std::vector<float>& src,
    const std::vector<float>& guide,
    const std::vector<float>* sigma_map_or_null,
    std::vector<float>& dst,
    int w, int h,
    float sigma_spatial,
    float sigma_range_base
){
    init_exp_table();
    dst.assign((size_t)w*h*3, 0.f);

    int radius = (int)std::ceil(2.0f * sigma_spatial);
    radius = std::max(1, std::min(radius, 8)); // Ridotto max radius per speed

    float inv2_sp2 = 1.f / (2.f * sigma_spatial * sigma_spatial);
    float inv2_rg2_base = 1.f / (2.f * sigma_range_base * sigma_range_base);

    // Precompute spatial weights
    std::vector<float> spatial((2*radius+1)*(2*radius+1));
    for(int dy=-radius; dy<=radius; ++dy){
        for(int dx=-radius; dx<=radius; ++dx){
            float d2 = float(dx*dx + dy*dy);
            spatial[(dy+radius)*(2*radius+1) + (dx+radius)] = std::exp(-d2 * inv2_sp2);
        }
    }

    // Precompute guide luminance
    std::vector<float> guide_lum((size_t)w*h);
    for(int i=0;i<w*h;++i){
        guide_lum[i] = lum(guide[i*3+0], guide[i*3+1], guide[i*3+2]);
    }

    // Precompute sigma map lookup
    std::vector<float> inv2_rg2_map;
    if(sigma_map_or_null){
        inv2_rg2_map.resize((size_t)w*h);
        for(int i=0;i<w*h;++i){
            float s = std::max(0.006f, 1.8f * (*sigma_map_or_null)[i]);
            inv2_rg2_map[i] = 1.f / (2.f * s * s);
        }
    }

    // Main loop - PARALLEL with OpenMP
    #pragma omp parallel for schedule(dynamic, 16)
    for(int y=0; y<h; ++y){
        for(int x=0; x<w; ++x){
            int idx = (y*w+x)*3;
            float gyc = guide_lum[y*w+x];

            float inv2_rg2 = sigma_map_or_null ? inv2_rg2_map[y*w+x] : inv2_rg2_base;

            float sumw=0.f, acc0=0.f, acc1=0.f, acc2=0.f;

            int y0 = std::max(0, y-radius), y1=std::min(h-1, y+radius);
            int x0 = std::max(0, x-radius), x1=std::min(w-1, x+radius);

            for(int yy=y0; yy<=y1; ++yy){
                int dy = yy - y;
                int spatial_row = (dy+radius)*(2*radius+1);
                int guide_row = yy*w;
                int src_row = guide_row*3;

                for(int xx=x0; xx<=x1; ++xx){
                    int dx = xx - x;
                    int j = src_row + xx*3;

                    float gyn = guide_lum[guide_row + xx];
                    float dr = gyn - gyc;

                    float wr = fast_exp(-(dr*dr) * inv2_rg2);
                    float ws = spatial[spatial_row + (dx+radius)];
                    float wgt = ws * wr;

                    sumw += wgt;
                    acc0 += wgt * src[j+0];
                    acc1 += wgt * src[j+1];
                    acc2 += wgt * src[j+2];
                }
            }

            float inv = (sumw > 1e-12f) ? (1.f/sumw) : 1.f;
            dst[idx+0] = acc0*inv;
            dst[idx+1] = acc1*inv;
            dst[idx+2] = acc2*inv;
        }
    }
}

// ---------------- OTTIMIZZAZIONE 3: Approximate separable filter ----------------
// Per velocità massima, usa un'approssimazione separabile
static void fast_approx_filter(
    const std::vector<float>& src,
    const std::vector<float>& guide,
    std::vector<float>& dst,
    int w, int h,
    float sigma_spatial,
    float sigma_range
){
    init_exp_table();
    dst.resize((size_t)w*h*3);

    int radius = (int)std::ceil(2.0f * sigma_spatial);
    radius = std::max(1, std::min(radius, 6));

    float inv2_sp2 = 1.f / (2.f * sigma_spatial * sigma_spatial);
    float inv2_rg2 = 1.f / (2.f * sigma_range * sigma_range);

    // Precompute guide luminance
    std::vector<float> guide_lum((size_t)w*h);
    for(int i=0;i<w*h;++i){
        guide_lum[i] = lum(guide[i*3+0], guide[i*3+1], guide[i*3+2]);
    }

    // Pass 1: horizontal
    std::vector<float> tmp((size_t)w*h*3);
    #pragma omp parallel for
    for(int y=0; y<h; ++y){
        for(int x=0; x<w; ++x){
            int idx = (y*w+x)*3;
            float gyc = guide_lum[y*w+x];

            float sumw=0.f, acc0=0.f, acc1=0.f, acc2=0.f;
            int x0 = std::max(0, x-radius), x1=std::min(w-1, x+radius);

            for(int xx=x0; xx<=x1; ++xx){
                int j = (y*w+xx)*3;
                float dx = float(xx - x);
                float gyn = guide_lum[y*w+xx];
                float dr = gyn - gyc;

                float ws = std::exp(-(dx*dx) * inv2_sp2);
                float wr = fast_exp(-(dr*dr) * inv2_rg2);
                float wgt = ws * wr;

                sumw += wgt;
                acc0 += wgt * src[j+0];
                acc1 += wgt * src[j+1];
                acc2 += wgt * src[j+2];
            }

            float inv = (sumw > 1e-12f) ? (1.f/sumw) : 1.f;
            tmp[idx+0] = acc0*inv;
            tmp[idx+1] = acc1*inv;
            tmp[idx+2] = acc2*inv;
        }
    }

    // Pass 2: vertical
    #pragma omp parallel for
    for(int y=0; y<h; ++y){
        for(int x=0; x<w; ++x){
            int idx = (y*w+x)*3;
            float gyc = guide_lum[y*w+x];

            float sumw=0.f, acc0=0.f, acc1=0.f, acc2=0.f;
            int y0 = std::max(0, y-radius), y1=std::min(h-1, y+radius);

            for(int yy=y0; yy<=y1; ++yy){
                int j = (yy*w+x)*3;
                float dy = float(yy - y);
                float gyn = guide_lum[yy*w+x];
                float dr = gyn - gyc;

                float ws = std::exp(-(dy*dy) * inv2_sp2);
                float wr = fast_exp(-(dr*dr) * inv2_rg2);
                float wgt = ws * wr;

                sumw += wgt;
                acc0 += wgt * tmp[j+0];
                acc1 += wgt * tmp[j+1];
                acc2 += wgt * tmp[j+2];
            }

            float inv = (sumw > 1e-12f) ? (1.f/sumw) : 1.f;
            dst[idx+0] = acc0*inv;
            dst[idx+1] = acc1*inv;
            dst[idx+2] = acc2*inv;
        }
    }
}

// ---------------- Args ----------------
static float get_optf(int& i, int argc, char** argv, float def){
    if(i+1 >= argc) return def;
    return std::stof(argv[++i]);
}
static int get_opti(int& i, int argc, char** argv, int def){
    if(i+1 >= argc) return def;
    return std::stoi(argv[++i]);
}

int main(int argc, char** argv){
    if(argc < 4){
        std::cerr << "Usage: " << argv[0] << " frame0.png frameT.png out.png [options]\n";
        std::cerr << "Options:\n";
        std::cerr << "  --amount <0..1>      blend amount (default 0.85)\n";
        std::cerr << "  --fast <0/1>         use fast separable approx (default 1)\n";
        std::cerr << "  --radius <int>       max filter radius (default 8)\n";
        return 1;
    }

    float amount = 0.85f;
    int use_fast = 1;
    int max_radius = 8;

    for(int i=4;i<argc;++i){
        std::string a = argv[i];
        if(a=="--amount") amount = std::max(0.f, std::min(1.f, get_optf(i,argc,argv,amount)));
        else if(a=="--fast") use_fast = get_opti(i,argc,argv,use_fast) ? 1 : 0;
        else if(a=="--radius") max_radius = std::max(2, get_opti(i,argc,argv,max_radius));
    }

    std::vector<float> f0_rgb, fT_rgb;
    int w0,h0,wT,hT;

    if(!load_png_rgb(argv[1], f0_rgb, w0, h0)){
        std::cerr << "Error: cannot load " << argv[1] << "\n"; return 2;
    }
    if(!load_png_rgb(argv[2], fT_rgb, wT, hT)){
        std::cerr << "Error: cannot load " << argv[2] << "\n"; return 3;
    }

    // Resize frame0 to match last frame
    std::vector<float> g0_rgb;
    resize_bilinear_rgb(f0_rgb, w0, h0, g0_rgb, wT, hT);

    // Estimate sigma
    float sigma_global = estimate_sigma_mad_global(g0_rgb, fT_rgb, wT, hT);
    float sigma_spatial = std::min((float)max_radius, 2.0f + 18.0f * sigma_global);
    float sigma_range = std::max(0.008f, 1.8f * sigma_global);

    std::cerr << "sigma_global=" << sigma_global 
              << " spatial=" << sigma_spatial 
              << " range=" << sigma_range
              << " fast=" << use_fast
              << " threads=" << omp_get_max_threads()
              << "\n";

    // Denoise
    std::vector<float> den;
    auto t0 = std::chrono::high_resolution_clock::now();
    
    if(use_fast){
        fast_approx_filter(fT_rgb, g0_rgb, den, wT, hT, sigma_spatial, sigma_range);
    }else{
        joint_bilateral_filter_fast(fT_rgb, g0_rgb, nullptr, den, wT, hT, sigma_spatial, sigma_range);
    }
    
    auto t1 = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cerr << "Filter time: " << ms << " ms\n";

    // Blend
    std::vector<float> out((size_t)wT*hT*3);
    for(size_t i=0;i<out.size();++i){
        out[i] = mixf(fT_rgb[i], den[i], amount);
    }

    if(!save_png_rgb8(argv[3], out, wT, hT)){
        std::cerr << "Error: cannot save " << argv[3] << "\n"; return 4;
    }

    std::cerr << "Saved: " << argv[3] << "\n";
    return 0;
}
