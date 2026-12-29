#include "FrameConvert.hpp"

#include <array>

#include "utils/Assert.hpp"
#include "utils/Clocker.hpp"

using namespace std;

static unordered_map<SwsContext*, AVColorSpace> lastColorSpace;
static int getSwsCS(AVColorSpace cs) {
    switch (cs) {
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
        return SWS_CS_ITU601;
    
    case AVCOL_SPC_BT709:
        return SWS_CS_ITU709;

    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
    case AVCOL_SPC_CHROMA_DERIVED_NCL:
    case AVCOL_SPC_CHROMA_DERIVED_CL:
    case AVCOL_SPC_ICTCP:
        return SWS_CS_BT2020;

    case AVCOL_SPC_FCC:
        return SWS_CS_FCC;

    case AVCOL_SPC_SMPTE240M:
        return SWS_CS_SMPTE240M;

    default:
        return SWS_CS_DEFAULT;
    }
}
static const int* getSwsTable(AVColorSpace cs) {
    int swsCS = getSwsCS(cs);
    return sws_getCoefficients(swsCS);
}

static inline int clampYUV(int x, int lo, int hi) {
    return x<lo ? lo : (x>hi ? hi : x);
}

constexpr struct _K{
    double r,g,b;
} Ks[3] = {
    {0.299, 0.587, 0.114},
    {0.2126, 0.7152, 0.0722},
    {0.2627, 0.6780, 0.0593}
};
struct _Y2RArgs {
    double a,b,c,d;
};
constexpr array<_Y2RArgs,3> Y2RArgs = []{
    array<_Y2RArgs,3> args{};
    for (int i=0 ; i<3 ; ++i) {
        const auto& K = Ks[i];
        auto& arg = args[i];
        arg.a = 2*(1-K.r);
        arg.b = 2*K.b*(1-K.b)/K.g;
        arg.c = 2*K.r*(1-K.r)/K.g;
        arg.d = 2*(1-K.b);
    }
    return args;
}();
struct _R2YArgs {
    float Kr, Kg, Kb;
    float Ku_r, Ku_g, Ku_b;
    float Kv_r, Kv_g, Kv_b;
};
constexpr array<_R2YArgs,3> R2YArgs = []{
    array<_R2YArgs,3> args{};
    for (int i=0 ; i<3 ; ++i) {
        const auto& K = Ks[i];
        auto& arg = args[i];
        arg.Kr = K.r;
        arg.Kg = K.g;
        arg.Kb = K.b;
        arg.Ku_r = -K.r/(2*(1-K.b));
        arg.Ku_g = -K.g/(2*(1-K.b));
        arg.Ku_b = 0.5f;
        arg.Kv_r = 0.5f;
        arg.Kv_g = -K.g/(2*(1-K.r));
        arg.Kv_b = -K.b/(2*(1-K.r));
    }
    return args;
}();
// YUV -> RGB[~= 0~1]
template <int yuvType=420, bool fullRange=false>
static HvFrame& yuv2rgb(const HvFrame& fr_in, HvFrame& fr_out) {
    CLKINFO(10, "YUV 2 RGB transform");
    clocker.start(10);
    AVFrame &fi=*fr_in.fr, &fo=*fr_out.fr;
    const int w=fi.width, h=fi.height;

    int swsCS = getSwsCS(fi.colorspace);
    const auto& arg = Y2RArgs[swsCS==SWS_CS_ITU709 ? 1 : (swsCS==SWS_CS_BT2020 ? 2 : 0)];

    constexpr double yscale = fullRange ? 1.0/255 : 1.0/219;
    constexpr double uvscale = fullRange ? 1.0/255 : 1.0/224;

    const auto &in_data= fi.data, &out_data= fo.data;
    const auto &in_ls = fi.linesize, &out_ls = fo.linesize;

    if constexpr (yuvType==420) {
        #pragma omp parallel for
        for (int i=0 ; i<h ; i+=2) {
            const uint8_t *rowY[2] = {in_data[0]+i*in_ls[0], in_data[0]+(i+1)*in_ls[0]},
                *rowU = in_data[1]+(i>>1)*in_ls[1],
                *rowV = in_data[2]+(i>>1)*in_ls[2];
            float *rowG[2] = {(float*)(out_data[0]+i*out_ls[0]), (float*)(out_data[0]+(i+1)*out_ls[0])},
                *rowB[2] = {(float*)(out_data[1]+i*out_ls[1]), (float*)(out_data[1]+(i+1)*out_ls[1])},
                *rowR[2] = {(float*)(out_data[2]+i*out_ls[2]), (float*)(out_data[2]+(i+1)*out_ls[2])};
            double y[2][2], u, v;
            double _A,_B,_C;
            for (int j=0 ; j<w ; j+=2) {
                u = (*(rowU++)-128)*uvscale;
                v = (*(rowV++)-128)*uvscale;
                _A = arg.a*v;
                _B = arg.b*u + arg.c*v;
                _C = arg.d*u;
                if constexpr (fullRange) {
                    y[0][0] = *(rowY[0]++)*yscale;
                    y[0][1] = *(rowY[0]++)*yscale;
                    y[1][0] = *(rowY[1]++)*yscale;
                    y[1][1] = *(rowY[1]++)*yscale;
                } else {
                    y[0][0] = (*(rowY[0]++)-16)*yscale;
                    y[0][1] = (*(rowY[0]++)-16)*yscale;
                    y[1][0] = (*(rowY[1]++)-16)*yscale;
                    y[1][1] = (*(rowY[1]++)-16)*yscale;
                }
                *(rowR[0]++) = y[0][0] + _A;
                *(rowR[0]++) = y[0][1] + _A;
                *(rowR[1]++) = y[1][0] + _A;
                *(rowR[1]++) = y[1][1] + _A;

                *(rowG[0]++) = y[0][0] - _B;
                *(rowG[0]++) = y[0][1] - _B;
                *(rowG[1]++) = y[1][0] - _B;
                *(rowG[1]++) = y[1][1] - _B;
                
                *(rowB[0]++) = y[0][0] + _C;
                *(rowB[0]++) = y[0][1] + _C;
                *(rowB[1]++) = y[1][0] + _C;
                *(rowB[1]++) = y[1][1] + _C;
            }
        }
    } else if constexpr (yuvType==422) {
        #pragma omp parallel for
        for (int i=0 ; i<h ; ++i) {
            const uint8_t *rowY = in_data[0]+i*in_ls[0],
                *rowU = in_data[1]+i*in_ls[1],
                *rowV = in_data[2]+i*in_ls[2];
            float *rowG = (float*)(out_data[0]+i*out_ls[0]),
                *rowB = (float*)(out_data[1]+i*out_ls[1]),
                *rowR = (float*)(out_data[2]+i*out_ls[2]);
            double y[2], u, v;
            double _A,_B,_C;
            for (int j=0 ; j<w ; j+=2) {
                u = (*(rowU++)-128)*uvscale;
                v = (*(rowV++)-128)*uvscale;
                _A = arg.a*v;
                _B = arg.b*u + arg.c*v;
                _C = arg.d*u;
                if constexpr (fullRange) {
                    y[0] = *(rowY++)*yscale;
                    y[1] = *(rowY++)*yscale;
                } else {
                    y[0] = (*(rowY++)-16)*yscale;
                    y[1] = (*(rowY++)-16)*yscale;
                }
                *(rowR++) = y[0] + _A;
                *(rowR++) = y[1] + _A;

                *(rowG++) = y[0] - _B;
                *(rowG++) = y[1] - _B;
                
                *(rowB++) = y[0] + _C;
                *(rowB++) = y[1] + _C;
            }
        }
    } else {
        // yuvType==444
        #pragma omp parallel for
        for (int i=0 ; i<h ; ++i) {
            const uint8_t *rowY = in_data[0]+i*in_ls[0],
                *rowU = in_data[1]+i*in_ls[1],
                *rowV = in_data[2]+i*in_ls[2];
            float *rowG = (float*)(out_data[0]+i*out_ls[0]),
                *rowB = (float*)(out_data[1]+i*out_ls[1]),
                *rowR = (float*)(out_data[2]+i*out_ls[2]);
            double y, u, v;
            for (int j=0 ; j<w ; ++j) {
                if constexpr (fullRange) {
                    y = rowY[j]*yscale;
                } else {
                    y = (rowY[j]-16)*yscale;
                }
                u = (rowU[j]-128)*uvscale;
                v = (rowV[j]-128)*uvscale;
                rowR[j] = y + arg.a*v;
                rowG[j] = y - arg.b*u - arg.c*v;
                rowB[j] = y + arg.d*u;
            }
        }
    }
    av_frame_copy_props(fr_out.fr, fr_in.fr);
    clocker.end(10);
    return fr_out;
}
// RGB[~= 0~1]-> YUV444P
template <bool fullRange=false>
static HvFrame& rgb2yuv(const HvFrame& fr_in, HvFrame& fr_out) {
    CLKINFO(11, "RGB 2 YUV transform");
    clocker.start(11);
    AVFrame &fi=*fr_in.fr, &fo=*fr_out.fr;
    const int w=fi.width, h=fi.height;
    int swsCS = getSwsCS(fi.colorspace);
    const auto& arg = R2YArgs[swsCS==SWS_CS_ITU709 ? 1 : (swsCS==SWS_CS_BT2020 ? 2 : 0)];

    #pragma omp parallel for schedule(static)
    for (int i=0 ; i<h ; ++i) {
        const float* __restrict rowG = (float*)(fi.data[0]+i*fi.linesize[0]);
        const float* __restrict rowB = (float*)(fi.data[1]+i*fi.linesize[1]);
        const float* __restrict rowR = (float*)(fi.data[2]+i*fi.linesize[2]);
        uint8_t* __restrict rowY = fo.data[0]+i*fo.linesize[0];
        uint8_t* __restrict rowU = fo.data[1]+i*fo.linesize[1];
        uint8_t* __restrict rowV = fo.data[2]+i*fo.linesize[2];
        float y, u, v;
        float r, g, b;
        for (int j=0 ; j<w ; ++j) {
            r = rowR[j];
            g = rowG[j];
            b = rowB[j];
            y = arg.Kr*r + arg.Kg*g + arg.Kb*b;
            u = arg.Ku_r*r + arg.Ku_g*g + arg.Ku_b*b;
            v = arg.Kv_r*r + arg.Kv_g*g + arg.Kv_b*b;
            if constexpr (fullRange) {
                rowY[j] = clampYUV(0.5f+(y*255), 0, 255);
                rowU[j] = clampYUV(0.5f+(u*255+128), 0, 255);
                rowV[j] = clampYUV(0.5f+(v*255+128), 0, 255);
            } else {
                rowY[j] = clampYUV(0.5f+(y*219+16), 16, 235);
                rowU[j] = clampYUV(0.5f+(u*224+128), 16, 240);
                rowV[j] = clampYUV(0.5f+(v*224+128), 16, 240);
            }
        }
    }
    av_frame_copy_props(fr_out.fr, fr_in.fr);
    clocker.end(11);
    return fr_out;
}


FrameConvert::FrameConvert(int dst_w, int dst_h, AVPixelFormat dst_f)
: dst_fmt({dst_w, dst_h, dst_f}) {}

FrameConvert::~FrameConvert() {
    for (auto& kv : sws_map) {
        lastColorSpace.erase(kv.second);
        sws_freeContext(kv.second);
    }
}

HvFrame& FrameConvert::convert(const HvFrame& fr_in, HvFrame& fr_out) {
    AVFrame &fi=*fr_in.fr, &fo=*fr_out.fr;
    const FrameFormat in_fmt = {fi.width, fi.height, (AVPixelFormat)fi.format};
    if (dst_fmt == in_fmt) {
        return fr_out = fr_in;
    }

    if (fr_in.isRGBFP) {
        HvFrame fr_tmp;
        fr_tmp.createBuffer(fi.width, fi.height, AV_PIX_FMT_YUV444P);
        fi.color_range==AVCOL_RANGE_JPEG ? rgb2yuv<true>(fr_in, fr_tmp) : rgb2yuv<false>(fr_in, fr_tmp);
        return convert(fr_tmp, fr_out);
    }
    
    SwsContext* sws_ctx;
    auto iter = sws_map.find(in_fmt);
    if (iter != sws_map.end()){
        sws_ctx = iter->second;
    } else {
        AssertP(sws_ctx = sws_getContext(
            in_fmt.width, in_fmt.height, in_fmt.format
            , dst_fmt.width, dst_fmt.height, dst_fmt.format
            , SWS_BILINEAR, NULL, NULL, NULL));
        int *it, sr, *t, dr, b, c, s;
        auto table = getSwsTable(fi.colorspace);
        sws_getColorspaceDetails(sws_ctx, &it, &sr, &t, &dr, &b, &c, &s);
        sws_setColorspaceDetails(sws_ctx, table, sr||fi.color_range==AVCOL_RANGE_JPEG, table, dr, b, c, s);
        sws_map[in_fmt] = sws_ctx;
        lastColorSpace[sws_ctx] = fi.colorspace;
    }

    if (lastColorSpace[sws_ctx] != fi.colorspace) {
        int *it, sr, *t, dr, b, c, s;
        auto table = getSwsTable(fi.colorspace);
        sws_getColorspaceDetails(sws_ctx, &it, &sr, &t, &dr, &b, &c, &s);
        sws_setColorspaceDetails(sws_ctx, table, sr, table, dr, b, c, s);
        lastColorSpace[sws_ctx] = fi.colorspace;
    }
    
    const FrameFormat out_fmt = {fo.width, fo.height, (AVPixelFormat)fo.format};
    if (fr_in.fr!=fr_out.fr && out_fmt==dst_fmt) {
        // 原地操作，减少内存分配开销
        sws_scale(sws_ctx, fi.data, fi.linesize, 0, fi.height, fo.data, fo.linesize);
    } else {
        fr_buf.createBuffer(dst_fmt.width, dst_fmt.height, dst_fmt.format);
        sws_scale(sws_ctx, fi.data, fi.linesize, 0, fi.height, fr_buf.fr->data, fr_buf.fr->linesize);
        fr_out = move(fr_buf);
    }

    av_frame_copy_props(fr_out.fr, fr_in.fr);
    return fr_out;
}

HvFrame& FrameConvert::toRGBPF(const HvFrame& fr_in, HvFrame& fr_out) {
    if (fr_in.isRGBFP) {
        return fr_out = fr_in;
    }
    const int w=fr_in.fr->width, h=fr_in.fr->height;
    if (!fr_out.isRGBFP || fr_out.fr->width!=w || fr_out.fr->height!=h)
        fr_out.createRGBFP(w, h);
    
    const AVPixelFormat format = (AVPixelFormat)fr_in.fr->format;
    int swsCS = getSwsCS(fr_in.fr->colorspace);
    if (swsCS==SWS_CS_ITU601 || swsCS==SWS_CS_ITU709 || swsCS==SWS_CS_BT2020) {
        if (format == AV_PIX_FMT_YUV420P) {
            return fr_in.fr->color_range==AVCOL_RANGE_JPEG ? yuv2rgb<420,true>(fr_in, fr_out) : yuv2rgb<420,false>(fr_in, fr_out);
        } else if (format == AV_PIX_FMT_YUV422P) {
            return fr_in.fr->color_range==AVCOL_RANGE_JPEG ? yuv2rgb<422,true>(fr_in, fr_out) : yuv2rgb<422,false>(fr_in, fr_out);
        } else if (format == AV_PIX_FMT_YUV444P) {
            return fr_in.fr->color_range==AVCOL_RANGE_JPEG ? yuv2rgb<444,true>(fr_in, fr_out) : yuv2rgb<444,false>(fr_in, fr_out);
        }
    }

    union wxh_t { struct{int w,h;}; uint64_t hash; };
    const wxh_t wxh = {w, h};
    static unordered_map<uint64_t, FrameConvert*> convertMap;
    FrameConvert* converter = convertMap[wxh.hash];
    if (!converter) {
        converter = new FrameConvert(w, h, AV_PIX_FMT_GBRPF32LE);
        convertMap[wxh.hash] = converter;
    }
    converter->convert(fr_in, fr_out);
    return fr_out;
}