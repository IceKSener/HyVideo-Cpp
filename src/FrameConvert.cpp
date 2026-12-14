#include "FrameConvert.hpp"

#include <array>

#include "utils/Assert.hpp"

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

static inline int clamp(int x, int min, int max) {
    return x<min ? min : (x>max ? max : x);
}

constexpr struct _K{
    double r,g,b;
} Ks[3] = {
    {0.299, 0.587, 0.114},
    {0.2126, 0.7152, 0.0722},
    {0.2627, 0.6780, 0.0593}
};
struct _R{
    double a,b,c,d;
};
constexpr array<_R,3> Rs = []{
    array<_R,3> _Rs{};
    for (int i=0 ; i<3 ; ++i) {
        const auto& K = Ks[i];
        _Rs[i].a = 2*(1-K.r);
        _Rs[i].b = 2*K.b*(1-K.b)/K.g;
        _Rs[i].c = 2*K.r*(1-K.r)/K.g;
        _Rs[i].d = 2*(1-K.b);
    }
    return _Rs;
}();
// YUV -> RGB[~= 0~1]
template <int yuvType=420, bool fullRange=false>
static HvFrame& yuv2rgb(const HvFrame& fr_in, HvFrame& fr_out) {
    AVFrame &fi=*fr_in.fr, &fo=*fr_out.fr;
    const int w=fi.width, h=fi.height;

    int swsCS = getSwsCS(fi.colorspace);
    const _R& args = swsCS==SWS_CS_ITU709 ? Rs[1] : (swsCS==SWS_CS_BT2020 ? Rs[2] : Rs[0]);

    constexpr double yscale = fullRange ? 1.0/255 : 1.0/219;
    constexpr double uvscale = fullRange ? 1.0/255 : 1.0/224;

    #pragma omp parallel for
    for (int i=0 ; i<h ; ++i) {
        const uint8_t *rowY, *rowU, *rowV;
        if constexpr (yuvType==420) {
            rowY = fi.data[0]+i*fi.linesize[0];
            rowU = fi.data[1]+(i/2)*fi.linesize[1];
            rowV = fi.data[2]+(i/2)*fi.linesize[2];
        } else if constexpr (yuvType==422) {
            rowY = fi.data[0]+i*fi.linesize[0];
            rowU = fi.data[1]+(i/1)*fi.linesize[1];
            rowV = fi.data[2]+(i/1)*fi.linesize[2];
        } else if constexpr (yuvType==444) {
            rowY = fi.data[0]+i*fi.linesize[0];
            rowU = fi.data[1]+(i/1)*fi.linesize[1];
            rowV = fi.data[2]+(i/1)*fi.linesize[2];
        }
        float *rowR = (float*)(fo.data[2]+i*fo.linesize[0]),
            *rowG = (float*)(fo.data[0]+i*fo.linesize[1]),
            *rowB = (float*)(fo.data[1]+i*fo.linesize[2]);
        double y, u, v;
        for (int j=0 ; j<w ; ++j) {
            if constexpr (fullRange) {
                y = rowY[j]*yscale;
            } else {
                y = (rowY[j]-16)*yscale;
            }
            if constexpr (yuvType==420) {
                u = (rowU[j>>1]-128)*uvscale;
                v = (rowV[j>>1]-128)*uvscale;
            } else if constexpr (yuvType==422) {
                u = (rowU[j>>1]-128)*uvscale;
                v = (rowV[j>>1]-128)*uvscale;
            } else if constexpr (yuvType==444) {
                u = (rowU[j]-128)*uvscale;
                v = (rowV[j]-128)*uvscale;
            }
            rowR[j] = y + args.a*v;
            rowG[j] = y - args.b*u - args.c*v;
            rowB[j] = y + args.d*u;
        }
    }
    av_frame_copy_props(fr_out.fr, fr_in.fr);
    return fr_out;
}
// RGB[~= 0~1]-> YUV444P
template <bool fullRange=false>
static HvFrame& rgb2yuv(const HvFrame& fr_in, HvFrame& fr_out) {
    AVFrame &fi=*fr_in.fr, &fo=*fr_out.fr;
    const int w=fi.width, h=fi.height;
    int swsCS = getSwsCS(fi.colorspace);
    const auto &K = Ks[swsCS==SWS_CS_ITU709 ? 1 : (swsCS==SWS_CS_BT2020 ? 2 : 0)];
    const float den_u = 1/(2*(1-K.b));
    const float den_v = 1/(2*(1-K.r));

    #pragma omp parallel for
    for (int i=0 ; i<h ; ++i) {
        const float *rowR = (float*)(fi.data[2]+i*fi.linesize[0]),
            *rowG = (float*)(fi.data[0]+i*fi.linesize[1]),
            *rowB = (float*)(fi.data[1]+i*fi.linesize[2]);
        uint8_t *rowY, *rowU, *rowV;
        rowY = fo.data[0]+i*fo.linesize[0];
        rowU = fo.data[1]+i*fo.linesize[1];
        rowV = fo.data[2]+i*fo.linesize[2];
        float y, u, v;
        float r, g, b;
        for (int j=0 ; j<w ; ++j) {
            r = rowR[j];
            g = rowG[j];
            b = rowB[j];
            y = K.r*r + K.g*g + K.b*b;
            u = (b-y)*den_u;
            v = (r-y)*den_v;
            if constexpr (fullRange) {
                rowY[j] = clamp(round(y*255), 0, 255);
                rowU[j] = clamp(round(u*255+128), 0, 255);
                rowV[j] = clamp(round(v*255+128), 0, 255);
            } else {
                rowY[j] = clamp(round(y*219+16), 16, 235);
                rowU[j] = clamp(round(u*224+128), 16, 240);
                rowV[j] = clamp(round(v*224+128), 16, 240);
            }
        }
    }
    av_frame_copy_props(fr_out.fr, fr_in.fr);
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