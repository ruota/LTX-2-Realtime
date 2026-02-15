// restore_noise.cpp (single file, optional ALIGN + optional YCbCr denoise)
// Build: g++ -O3 -std=c++17 restore_noise.cpp -o restore_noise
// Run:   ./restore_noise frame0.png frameT.png out.png [options]
//
// Options (core):
//   --amount      <0..1>  blend denoise into last frame (default 0.85)
//   --multiscale  <0/1>   2-pass multiscale (default 0)
//   --sigmamap    <0/1>   spatial noise map (default 0)
//   --block       <int>   block size for sigmamap (default 16)
//   --sharpen     <0/1>   mild unsharp (default 1)
//
// Detail / faces (recommended):
//   --edgeprotect <0/1>   edge/detail-adaptive denoise strength (default 1)
//   --detailboost <0..0.5> reinject guide micro-detail (default 0.0)
//   --edgek       <float> edge sensitivity (default auto)
//   --edgemin     <0..1>  min denoise factor on edges (default 0.25)
//
// NEW robustness / color:
///  --align       <0/1>   align guide (frame0) to frameT via global translation (default 0)
///  --maxshift    <int>   max shift (in low-res pixels) for align search (default 14)
///  --ycbcr       <0/1>   process in YCbCr with reduced chroma denoise (default 0)
///  --chroma      <0..1>  chroma denoise multiplier vs luma (default 0.35)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>
#include <iostream>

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

static void downsample2_rgb(const std::vector<float>& src, int w, int h, std::vector<float>& dst, int& w2, int& h2){
    w2 = std::max(1, w/2);
    h2 = std::max(1, h/2);
    dst.assign((size_t)w2*h2*3, 0.f);
    for(int y=0;y<h2;++y){
        for(int x=0;x<w2;++x){
            float acc[3]={0,0,0};
            int x0=x*2, y0=y*2;
            for(int dy=0;dy<2;++dy){
                for(int dx=0;dx<2;++dx){
                    int xx = std::min(w-1, x0+dx);
                    int yy = std::min(h-1, y0+dy);
                    int i=(yy*w+xx)*3;
                    acc[0]+=src[i+0]; acc[1]+=src[i+1]; acc[2]+=src[i+2];
                }
            }
            int j=(y*w2+x)*3;
            dst[j+0]=acc[0]*0.25f; dst[j+1]=acc[1]*0.25f; dst[j+2]=acc[2]*0.25f;
        }
    }
}

// ---------------- ALIGN (global translation) ----------------

static void rgb_to_luma(const std::vector<float>& rgb, int w, int h, std::vector<float>& y){
    y.assign((size_t)w*h, 0.f);
    for(int i=0;i<w*h;++i) y[i] = lum(rgb[i*3+0], rgb[i*3+1], rgb[i*3+2]);
}

static void resize_bilinear_gray(
    const std::vector<float>& src, int sw, int sh,
    std::vector<float>& dst, int dw, int dh
){
    dst.assign((size_t)dw*dh, 0.f);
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

            float v00 = src[y0*sw + x0];
            float v10 = src[y0*sw + x1];
            float v01 = src[y1*sw + x0];
            float v11 = src[y1*sw + x1];

            float v0 = v00*(1-tx) + v10*tx;
            float v1 = v01*(1-tx) + v11*tx;
            dst[y*dw + x] = v0*(1-ty) + v1*ty;
        }
    }
}

// Score shift by SSD on overlapping region
static double ssd_shift(const std::vector<float>& a, const std::vector<float>& b, int w, int h, int dx, int dy){
    int x0 = std::max(0, dx);
    int y0 = std::max(0, dy);
    int x1 = std::min(w, w + dx);
    int y1 = std::min(h, h + dy);

    // if dx positive, compare a(x) with b(x-dx). If dx negative, compare a(x) with b(x-dx) still works.
    // We'll index b at (x - dx, y - dy).
    if(x1 - x0 < w/4 || y1 - y0 < h/4) return 1e300;

    double s = 0.0;
    for(int y=y0; y<y1; ++y){
        int by = y - dy;
        for(int x=x0; x<x1; ++x){
            int bx = x - dx;
            float da = a[y*w + x] - b[by*w + bx];
            s += (double)da * (double)da;
        }
    }
    return s;
}

static void estimate_global_shift(
    const std::vector<float>& y0, int w0, int h0,
    const std::vector<float>& yT, int wT, int hT,
    int maxshift_lowres,
    int& dx_out, int& dy_out
){
    // Work at a capped resolution for speed (preserve aspect)
    int maxSide = 256;
    int dw = wT, dh = hT;
    if(std::max(wT,hT) > maxSide){
        float s = maxSide / float(std::max(wT,hT));
        dw = std::max(32, (int)std::lround(wT * s));
        dh = std::max(32, (int)std::lround(hT * s));
    }

    std::vector<float> a, b;
    // resize y0 to yT size first if needed then downsample both to same (dw,dh)
    std::vector<float> y0_toT;
    resize_bilinear_gray(y0, w0, h0, y0_toT, wT, hT);
    resize_bilinear_gray(y0_toT, wT, hT, a, dw, dh);
    resize_bilinear_gray(yT,     wT, hT, b, dw, dh);

    int bestdx=0, bestdy=0;
    double best = 1e300;

    for(int dy=-maxshift_lowres; dy<=maxshift_lowres; ++dy){
        for(int dx=-maxshift_lowres; dx<=maxshift_lowres; ++dx){
            double ssd = ssd_shift(a, b, dw, dh, dx, dy);
            if(ssd < best){
                best = ssd;
                bestdx = dx;
                bestdy = dy;
            }
        }
    }

    // scale shift back to full resolution
    float sx = wT / float(dw);
    float sy = hT / float(dh);
    dx_out = (int)std::lround(bestdx * sx);
    dy_out = (int)std::lround(bestdy * sy);
}

// Warp (translate) RGB image with bilinear sampling
static void warp_translate_rgb(
    const std::vector<float>& src, int w, int h,
    std::vector<float>& dst,
    int dx, int dy
){
    dst.assign((size_t)w*h*3, 0.f);

    auto sample = [&](float fx, float fy, int c)->float{
        int x0 = (int)std::floor(fx);
        int y0 = (int)std::floor(fy);
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        float tx = fx - x0;
        float ty = fy - y0;

        auto at = [&](int x, int y)->float{
            x = std::min(w-1, std::max(0, x));
            y = std::min(h-1, std::max(0, y));
            return src[(y*w + x)*3 + c];
        };

        float v00 = at(x0,y0), v10 = at(x1,y0), v01 = at(x0,y1), v11 = at(x1,y1);
        float v0 = v00*(1-tx) + v10*tx;
        float v1 = v01*(1-tx) + v11*tx;
        return v0*(1-ty) + v1*ty;
    };

    // dst(x,y) = src(x - dx, y - dy)
    for(int y=0;y<h;++y){
        for(int x=0;x<w;++x){
            float sx = float(x - dx);
            float sy = float(y - dy);
            int i = (y*w + x)*3;
            for(int c=0;c<3;++c){
                dst[i+c] = sample(sx, sy, c);
            }
        }
    }
}

// ---------------- Noise estimation (MAD) + sigma map ----------------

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

static void estimate_sigma_map_blocks(
    const std::vector<float>& f0,
    const std::vector<float>& fT,
    int w, int h,
    int block,
    std::vector<float>& sigma_map,
    float& sigma_global_out
){
    sigma_global_out = estimate_sigma_mad_global(f0, fT, w, h);
    sigma_map.assign((size_t)w*h, sigma_global_out);
    block = std::max(8, block);

    int bxN = (w + block - 1)/block;
    int byN = (h + block - 1)/block;

    std::vector<float> block_sigma((size_t)bxN*byN, sigma_global_out);
    std::vector<float> tmp;

    for(int by=0; by<byN; ++by){
        for(int bx=0; bx<bxN; ++bx){
            int x0 = bx*block, y0 = by*block;
            int x1 = std::min(w, x0+block);
            int y1 = std::min(h, y0+block);

            tmp.clear();
            tmp.reserve((size_t)(x1-x0)*(y1-y0));

            for(int y=y0; y<y1; ++y){
                for(int x=x0; x<x1; ++x){
                    int i = y*w+x;
                    float y0v = lum(f0[i*3+0], f0[i*3+1], f0[i*3+2]);
                    float yTv = lum(fT[i*3+0], fT[i*3+1], fT[i*3+2]);
                    tmp.push_back(yTv - y0v);
                }
            }

            if(tmp.size() < 32){
                block_sigma[by*bxN+bx] = sigma_global_out;
                continue;
            }

            auto mid = tmp.begin() + tmp.size()/2;
            std::nth_element(tmp.begin(), mid, tmp.end());
            float med = *mid;

            for(auto& v: tmp) v = std::fabs(v - med);
            std::nth_element(tmp.begin(), mid, tmp.end());
            float mad = *mid;

            float s = 1.4826f * mad;
            float lo = 0.5f * sigma_global_out;
            float hi = 2.0f * sigma_global_out;
            s = std::max(0.0015f, std::min(s, 0.35f));
            s = std::max(lo, std::min(s, hi));
            block_sigma[by*bxN+bx] = s;
        }
    }

    for(int y=0;y<h;++y){
        int by = std::min(byN-1, y / block);
        for(int x=0;x<w;++x){
            int bx = std::min(bxN-1, x / block);
            sigma_map[y*w+x] = block_sigma[by*bxN+bx];
        }
    }

    // smooth sigma map 3x3
    std::vector<float> sm = sigma_map;
    for(int y=0;y<h;++y){
        for(int x=0;x<w;++x){
            float acc=0.f; int cnt=0;
            for(int dy=-1;dy<=1;++dy){
                int yy = std::min(h-1, std::max(0, y+dy));
                for(int dx=-1;dx<=1;++dx){
                    int xx = std::min(w-1, std::max(0, x+dx));
                    acc += sm[yy*w+xx];
                    cnt++;
                }
            }
            sigma_map[y*w+x] = acc / float(cnt);
        }
    }
}

// ---------------- Edge map + detail helpers ----------------

static void compute_edge_map_from_guide(const std::vector<float>& guide_rgb, int w, int h, std::vector<float>& edge01){
    std::vector<float> y((size_t)w*h, 0.f);
    for(int i=0;i<w*h;++i) y[i] = lum(guide_rgb[i*3+0], guide_rgb[i*3+1], guide_rgb[i*3+2]);

    edge01.assign((size_t)w*h, 0.f);
    float maxg = 1e-6f;

    for(int yy=0; yy<h; ++yy){
        for(int xx=0; xx<w; ++xx){
            auto at = [&](int x,int yv)->float{
                x = std::min(w-1, std::max(0, x));
                yv = std::min(h-1, std::max(0, yv));
                return y[yv*w+x];
            };
            float gx =
                -1*at(xx-1,yy-1) + 1*at(xx+1,yy-1) +
                -2*at(xx-1,yy  ) + 2*at(xx+1,yy  ) +
                -1*at(xx-1,yy+1) + 1*at(xx+1,yy+1);
            float gy =
                -1*at(xx-1,yy-1) -2*at(xx,yy-1) -1*at(xx+1,yy-1) +
                 1*at(xx-1,yy+1) +2*at(xx,yy+1) +1*at(xx+1,yy+1);
            float g = std::sqrt(gx*gx + gy*gy);
            edge01[yy*w+xx] = g;
            if(g > maxg) maxg = g;
        }
    }

    for(auto& v: edge01) v = v / maxg;

    // light smoothing 3x3
    std::vector<float> sm = edge01;
    for(int yy=0; yy<h; ++yy){
        for(int xx=0; xx<w; ++xx){
            float acc=0.f; int cnt=0;
            for(int dy=-1;dy<=1;++dy){
                int y2 = std::min(h-1, std::max(0, yy+dy));
                for(int dx=-1;dx<=1;++dx){
                    int x2 = std::min(w-1, std::max(0, xx+dx));
                    acc += sm[y2*w+x2];
                    cnt++;
                }
            }
            edge01[yy*w+xx] = acc / float(cnt);
        }
    }
}

static void blur3_rgb(const std::vector<float>& src, std::vector<float>& dst, int w, int h){
    static const float k[9] = {
        1/16.f, 2/16.f, 1/16.f,
        2/16.f, 4/16.f, 2/16.f,
        1/16.f, 2/16.f, 1/16.f
    };
    dst.assign((size_t)w*h*3, 0.f);
    for(int y=0;y<h;++y){
        for(int x=0;x<w;++x){
            float acc[3]={0,0,0};
            for(int dy=-1;dy<=1;++dy){
                int yy = std::min(h-1, std::max(0, y+dy));
                for(int dx=-1;dx<=1;++dx){
                    int xx = std::min(w-1, std::max(0, x+dx));
                    float kw = k[(dy+1)*3+(dx+1)];
                    int j = (yy*w+xx)*3;
                    acc[0]+=kw*src[j+0];
                    acc[1]+=kw*src[j+1];
                    acc[2]+=kw*src[j+2];
                }
            }
            int i=(y*w+x)*3;
            dst[i+0]=acc[0]; dst[i+1]=acc[1]; dst[i+2]=acc[2];
        }
    }
}

static void unsharp_mask(const std::vector<float>& src, std::vector<float>& dst, int w, int h, float amount){
    std::vector<float> blur;
    blur3_rgb(src, blur, w, h);
    dst.resize((size_t)w*h*3);
    for(int i=0;i<w*h*3;++i){
        float high = src[i] - blur[i];
        dst[i] = clamp01(src[i] + amount * high);
    }
}

// ---------------- Joint bilateral (guided) ----------------

static void joint_bilateral_filter_rgb(
    const std::vector<float>& src,
    const std::vector<float>& guide,
    const std::vector<float>* sigma_map_or_null,
    std::vector<float>& dst,
    int w, int h,
    float sigma_spatial,
    float sigma_range_base
){
    dst.assign((size_t)w*h*3, 0.f);

    int radius = (int)std::ceil(2.0f * sigma_spatial);
    radius = std::max(1, std::min(radius, 12));

    float inv2_sp2 = 1.f / (2.f * sigma_spatial * sigma_spatial);

    std::vector<float> spatial((2*radius+1)*(2*radius+1), 0.f);
    for(int dy=-radius; dy<=radius; ++dy){
        for(int dx=-radius; dx<=radius; ++dx){
            float d2 = float(dx*dx + dy*dy);
            spatial[(dy+radius)*(2*radius+1) + (dx+radius)] = std::exp(-d2 * inv2_sp2);
        }
    }

    for(int y=0;y<h;++y){
        for(int x=0;x<w;++x){
            int idx = (y*w+x)*3;
            float gyc = lum(guide[idx+0], guide[idx+1], guide[idx+2]);

            float sigma_range = sigma_range_base;
            if(sigma_map_or_null){
                float local_sigma = (*sigma_map_or_null)[y*w+x];
                sigma_range = std::max(0.006f, 1.8f*local_sigma);
            }
            float inv2_rg2 = 1.f / (2.f * sigma_range * sigma_range);

            float sumw=0.f, acc0=0.f, acc1=0.f, acc2=0.f;

            int y0 = std::max(0, y-radius), y1=std::min(h-1, y+radius);
            int x0 = std::max(0, x-radius), x1=std::min(w-1, x+radius);

            for(int yy=y0; yy<=y1; ++yy){
                int dy = yy - y;
                for(int xx=x0; xx<=x1; ++xx){
                    int dx = xx - x;
                    int j = (yy*w+xx)*3;

                    float gyn = lum(guide[j+0], guide[j+1], guide[j+2]);
                    float dr = gyn - gyc;

                    float wr = std::exp(-(dr*dr) * inv2_rg2);
                    float ws = spatial[(dy+radius)*(2*radius+1) + (dx+radius)];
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

// ---------------- YCbCr processing (optional) ----------------

// BT.601 full-range-ish mapping in [0..1] for floats:
static inline void rgb_to_ycbcr(float r,float g,float b,float& Y,float& Cb,float& Cr){
    Y  = 0.299f*r + 0.587f*g + 0.114f*b;
    Cb = (b - Y) * 0.564f + 0.5f;
    Cr = (r - Y) * 0.713f + 0.5f;
}
static inline void ycbcr_to_rgb(float Y,float Cb,float Cr,float& r,float& g,float& b){
    float cb = Cb - 0.5f;
    float cr = Cr - 0.5f;
    r = Y + 1.403f*cr;
    b = Y + 1.773f*cb;
    g = Y - 0.714f*cr - 0.344f*cb;
}

static void rgb_to_ycbcr_img(const std::vector<float>& rgb, std::vector<float>& ycc, int w, int h){
    ycc.assign((size_t)w*h*3, 0.f);
    for(int i=0;i<w*h;++i){
        float r=rgb[i*3+0], g=rgb[i*3+1], b=rgb[i*3+2];
        float Y,Cb,Cr;
        rgb_to_ycbcr(r,g,b,Y,Cb,Cr);
        ycc[i*3+0]=Y;
        ycc[i*3+1]=Cb;
        ycc[i*3+2]=Cr;
    }
}

static void ycbcr_to_rgb_img(const std::vector<float>& ycc, std::vector<float>& rgb, int w, int h){
    rgb.assign((size_t)w*h*3, 0.f);
    for(int i=0;i<w*h;++i){
        float Y=ycc[i*3+0], Cb=ycc[i*3+1], Cr=ycc[i*3+2];
        float r,g,b;
        ycbcr_to_rgb(Y,Cb,Cr,r,g,b);
        rgb[i*3+0]=clamp01(r);
        rgb[i*3+1]=clamp01(g);
        rgb[i*3+2]=clamp01(b);
    }
}

// ---------------- Args helpers ----------------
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
        return 1;
    }

    float amount = 0.85f;
    int multiscale = 0;
    int sigmamap = 0;
    int block = 16;
    int do_sharpen = 1;

    int edgeprotect = 1;
    float detailboost = 0.0f;
    float edgek_user = -1.f;
    float edgemin = 0.25f;

    int align = 0;
    int maxshift_low = 14;

    int use_ycbcr = 0;
    float chroma_mul = 0.35f;

    for(int i=4;i<argc;++i){
        std::string a = argv[i];
        if(a=="--amount") amount = std::max(0.f, std::min(1.f, get_optf(i,argc,argv,amount)));
        else if(a=="--multiscale") multiscale = get_opti(i,argc,argv,multiscale) ? 1 : 0;
        else if(a=="--sigmamap") sigmamap = get_opti(i,argc,argv,sigmamap) ? 1 : 0;
        else if(a=="--block") block = std::max(8, get_opti(i,argc,argv,block));
        else if(a=="--sharpen") do_sharpen = get_opti(i,argc,argv,do_sharpen) ? 1 : 0;

        else if(a=="--edgeprotect") edgeprotect = get_opti(i,argc,argv,edgeprotect) ? 1 : 0;
        else if(a=="--detailboost") detailboost = std::max(0.f, std::min(0.5f, get_optf(i,argc,argv,detailboost)));
        else if(a=="--edgek") edgek_user = std::max(0.001f, get_optf(i,argc,argv,edgek_user));
        else if(a=="--edgemin") edgemin = std::max(0.f, std::min(1.f, get_optf(i,argc,argv,edgemin)));

        else if(a=="--align") align = get_opti(i,argc,argv,align) ? 1 : 0;
        else if(a=="--maxshift") maxshift_low = std::max(4, get_opti(i,argc,argv,maxshift_low));

        else if(a=="--ycbcr") use_ycbcr = get_opti(i,argc,argv,use_ycbcr) ? 1 : 0;
        else if(a=="--chroma") chroma_mul = std::max(0.f, std::min(1.f, get_optf(i,argc,argv,chroma_mul)));
    }

    std::vector<float> f0_rgb, fT_rgb;
    int w0,h0,wT,hT;

    if(!load_png_rgb(argv[1], f0_rgb, w0, h0)){
        std::cerr << "Error: cannot load " << argv[1] << "\n"; return 2;
    }
    if(!load_png_rgb(argv[2], fT_rgb, wT, hT)){
        std::cerr << "Error: cannot load " << argv[2] << "\n"; return 3;
    }

    // Resize frame0 to match last frame size
    std::vector<float> g0_rgb;
    resize_bilinear_rgb(f0_rgb, w0, h0, g0_rgb, wT, hT);

    // Optional: ALIGN guide to frameT (translation only)
    int dx=0, dy=0;
    if(align){
        std::vector<float> y0, yT;
        rgb_to_luma(g0_rgb, wT, hT, y0);
        rgb_to_luma(fT_rgb, wT, hT, yT);
        estimate_global_shift(y0, wT, hT, yT, wT, hT, maxshift_low, dx, dy);

        std::vector<float> aligned;
        warp_translate_rgb(g0_rgb, wT, hT, aligned, dx, dy);
        g0_rgb.swap(aligned);
        std::cerr << "ALIGN: estimated shift dx=" << dx << " dy=" << dy << " (applied to guide only)\n";
    }

    // Optionally convert working space to YCbCr
    std::vector<float> g0, fT;
    if(use_ycbcr){
        rgb_to_ycbcr_img(g0_rgb, g0, wT, hT);
        rgb_to_ycbcr_img(fT_rgb, fT, wT, hT);
    }else{
        g0 = g0_rgb;
        fT = fT_rgb;
    }

    // Sigma global/map based on RGB-like arrays (works also for YCbCr because we always use luminance function
    // In YCbCr case, lum() isn't correct; but our lum() is only used inside guided filter.
    // To keep correctness, for YCbCr we will run joint bilateral separately per-channel using guide Y for range.
    // We'll handle that below.

    // Build edge map from guide RGB (better for detail structure) even if we process in YCbCr
    std::vector<float> edge01;
    if(edgeprotect || detailboost > 0.f){
        compute_edge_map_from_guide(g0_rgb, wT, hT, edge01);
    }

    // Sigma estimation and optional map MUST be done in LUMA space:
    std::vector<float> y0_full, yT_full;
    rgb_to_luma(g0_rgb, wT, hT, y0_full);
    rgb_to_luma(fT_rgb, wT, hT, yT_full);

    // We'll create fake RGB containers for sigma estimation that use luma replicated, to reuse MAD code
    std::vector<float> g0_lumaRGB((size_t)wT*hT*3), fT_lumaRGB((size_t)wT*hT*3);
    for(int i=0;i<wT*hT;++i){
        float a=y0_full[i], b=yT_full[i];
        g0_lumaRGB[i*3+0]=a; g0_lumaRGB[i*3+1]=a; g0_lumaRGB[i*3+2]=a;
        fT_lumaRGB[i*3+0]=b; fT_lumaRGB[i*3+1]=b; fT_lumaRGB[i*3+2]=b;
    }

    float sigma_global = 0.f;
    std::vector<float> sigma_map;
    if(sigmamap){
        estimate_sigma_map_blocks(g0_lumaRGB, fT_lumaRGB, wT, hT, block, sigma_map, sigma_global);
    }else{
        sigma_global = estimate_sigma_mad_global(g0_lumaRGB, fT_lumaRGB, wT, hT);
    }

    // Auto params
    float sigma_spatial = std::min(8.0f, 2.0f + 18.0f * sigma_global);
    float sigma_range   = std::max(0.008f, 1.8f * sigma_global);

    float edgek = (edgek_user > 0.f) ? edgek_user : (0.12f + 0.6f * sigma_global);
    edgek = std::max(0.05f, std::min(edgek, 0.6f));

    std::cerr
        << "sigma_global~" << sigma_global
        << " | amount=" << amount
        << " | multiscale=" << multiscale
        << " | sigmamap=" << sigmamap << " (block " << block << ")"
        << " | edgeprotect=" << edgeprotect
        << " | detailboost=" << detailboost
        << " | ycbcr=" << use_ycbcr << " chroma_mul=" << chroma_mul
        << " | sharpen=" << do_sharpen
        << "\n";

    // ---- DENOISE ----
    // If RGB: use joint_bilateral_filter_rgb as-is.
    // If YCbCr: we denoise Y strongly (range guided by Y), and denoise Cb/Cr with reduced amount.

    auto denoise_pass = [&](const std::vector<float>& src, const std::vector<float>& guide,
                            const std::vector<float>* sigmap, float sp, float rg,
                            std::vector<float>& den_out)
    {
        joint_bilateral_filter_rgb(src, guide, sigmap, den_out, wT, hT, sp, rg);
    };

    std::vector<float> den;
    if(!use_ycbcr){
        if(!multiscale){
            denoise_pass(fT, g0, sigmamap ? &sigma_map : nullptr, sigma_spatial, sigma_range, den);
        }else{
            // 2-pass multiscale
            std::vector<float> fT2, g02;
            int w2,h2;
            downsample2_rgb(fT, wT, hT, fT2, w2, h2);
            downsample2_rgb(g0, wT, hT, g02, w2, h2);

            std::vector<float> den2;
            float sp2 = std::max(1.5f, sigma_spatial * 0.75f);
            float rg2 = std::max(0.006f, sigma_range   * 0.90f);
            // denoise at half res (no sigmamap there)
            joint_bilateral_filter_rgb(fT2, g02, nullptr, den2, w2, h2, sp2, rg2);

            std::vector<float> up;
            resize_bilinear_rgb(den2, w2, h2, up, wT, hT);

            float sp = std::max(1.5f, sigma_spatial * 0.65f);
            float rg = std::max(0.006f, sigma_range   * 0.85f);
            denoise_pass(up, g0, sigmamap ? &sigma_map : nullptr, sp, rg, den);
        }
    }else{
        // YCbCr mode: split channels into RGB-like containers to reuse filter with guide = (Y,Y,Y)
        // Build guideY RGB and srcY RGB
        auto makeYrgb = [&](const std::vector<float>& ycc, std::vector<float>& yRGB){
            yRGB.assign((size_t)wT*hT*3, 0.f);
            for(int i=0;i<wT*hT;++i){
                float Y = ycc[i*3+0];
                yRGB[i*3+0]=Y; yRGB[i*3+1]=Y; yRGB[i*3+2]=Y;
            }
        };

        std::vector<float> guideYrgb, srcYrgb;
        makeYrgb(g0, guideYrgb);
        makeYrgb(fT, srcYrgb);

        std::vector<float> denYrgb;
        if(!multiscale){
            denoise_pass(srcYrgb, guideYrgb, sigmamap ? &sigma_map : nullptr, sigma_spatial, sigma_range, denYrgb);
        }else{
            // multiscale on Y only
            std::vector<float> src2, g2;
            int w2,h2;
            downsample2_rgb(srcYrgb, wT, hT, src2, w2, h2);
            downsample2_rgb(guideYrgb, wT, hT, g2, w2, h2);

            std::vector<float> den2;
            float sp2 = std::max(1.5f, sigma_spatial * 0.75f);
            float rg2 = std::max(0.006f, sigma_range   * 0.90f);
            joint_bilateral_filter_rgb(src2, g2, nullptr, den2, w2, h2, sp2, rg2);

            std::vector<float> up;
            resize_bilinear_rgb(den2, w2, h2, up, wT, hT);

            float sp = std::max(1.5f, sigma_spatial * 0.65f);
            float rg = std::max(0.006f, sigma_range   * 0.85f);
            denoise_pass(up, guideYrgb, sigmamap ? &sigma_map : nullptr, sp, rg, denYrgb);
        }

        // Now denoise Cb/Cr lightly (range still guided by guideY)
        auto makeCrgb = [&](const std::vector<float>& ycc, int ch, std::vector<float>& cRGB){
            cRGB.assign((size_t)wT*hT*3, 0.f);
            for(int i=0;i<wT*hT;++i){
                float C = ycc[i*3+ch];
                cRGB[i*3+0]=C; cRGB[i*3+1]=C; cRGB[i*3+2]=C;
            }
        };

        std::vector<float> srcCb, srcCr, denCb, denCr;
        makeCrgb(fT, 1, srcCb);
        makeCrgb(fT, 2, srcCr);

        float rgC = std::max(0.004f, sigma_range * chroma_mul);
        float spC = std::max(1.5f, sigma_spatial * 0.85f);

        joint_bilateral_filter_rgb(srcCb, guideYrgb, nullptr, denCb, wT, hT, spC, rgC);
        joint_bilateral_filter_rgb(srcCr, guideYrgb, nullptr, denCr, wT, hT, spC, rgC);

        // Reassemble denoised YCbCr
        den.assign((size_t)wT*hT*3, 0.f);
        for(int i=0;i<wT*hT;++i){
            den[i*3+0] = denYrgb[i*3+0];
            den[i*3+1] = denCb[i*3+0];
            den[i*3+2] = denCr[i*3+0];
        }
    }

    // ---- Edge-adaptive blend + detailboost (in working space) ----
    std::vector<float> out((size_t)wT*hT*3, 0.f);

    for(int y=0;y<hT;++y){
        for(int x=0;x<wT;++x){
            int i = (y*wT + x)*3;

            float local_amount = amount;
            if(edgeprotect){
                float e = edge01[y*wT + x];
                float t = std::exp(-(e*e) / (edgek*edgek));
                local_amount = amount * (edgemin + (1.f - edgemin) * t);
            }

            out[i+0] = mixf(fT[i+0], den[i+0], local_amount);
            out[i+1] = mixf(fT[i+1], den[i+1], local_amount);
            out[i+2] = mixf(fT[i+2], den[i+2], local_amount);
        }
    }

    // Detail reinjection uses guide RGB high-pass (best for facial micro-lines).
    // We inject into OUT in RGB space, so if we are in YCbCr we convert out->rgb, inject, then convert back.
    if(detailboost > 1e-6f){
        std::vector<float> out_rgb;
        if(use_ycbcr) ycbcr_to_rgb_img(out, out_rgb, wT, hT);
        else out_rgb = out;

        std::vector<float> gblur;
        blur3_rgb(g0_rgb, gblur, wT, hT);

        for(int y=0;y<hT;++y){
            for(int x=0;x<wT;++x){
                int i = (y*wT + x)*3;
                float e = edge01[y*wT + x];
                float w = std::min(1.f, std::max(0.f, (e - 0.05f) / 0.35f));
                w = w*w;

                float hr = g0_rgb[i+0] - gblur[i+0];
                float hg = g0_rgb[i+1] - gblur[i+1];
                float hb = g0_rgb[i+2] - gblur[i+2];

                out_rgb[i+0] = clamp01(out_rgb[i+0] + detailboost * w * hr);
                out_rgb[i+1] = clamp01(out_rgb[i+1] + detailboost * w * hg);
                out_rgb[i+2] = clamp01(out_rgb[i+2] + detailboost * w * hb);
            }
        }

        if(use_ycbcr){
            rgb_to_ycbcr_img(out_rgb, out, wT, hT);
        }else{
            out.swap(out_rgb);
        }
    }

    // Optional unsharp (usually disable if detailboost is used a lot)
    if(do_sharpen){
        float sharpen_amt = std::min(0.22f, 0.40f * sigma_global);
        if(sharpen_amt > 1e-4f){
            std::vector<float> tmp;
            if(use_ycbcr){
                // unsharp in RGB then back
                std::vector<float> out_rgb;
                ycbcr_to_rgb_img(out, out_rgb, wT, hT);
                unsharp_mask(out_rgb, tmp, wT, hT, sharpen_amt);
                rgb_to_ycbcr_img(tmp, out, wT, hT);
            }else{
                unsharp_mask(out, tmp, wT, hT, sharpen_amt);
                out.swap(tmp);
            }
        }
    }

    // Convert final output to RGB for saving
    std::vector<float> final_rgb;
    if(use_ycbcr) ycbcr_to_rgb_img(out, final_rgb, wT, hT);
    else final_rgb = out;

    if(!save_png_rgb8(argv[3], final_rgb, wT, hT)){
        std::cerr << "Error: cannot save " << argv[3] << "\n"; return 4;
    }

    std::cerr << "Saved: " << argv[3] << "\n";
    return 0;
}
