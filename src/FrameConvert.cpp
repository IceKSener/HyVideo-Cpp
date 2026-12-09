#include "FrameConvert.hpp"

#include "utils/Assert.hpp"

using namespace std;

static unordered_map<SwsContext*, AVColorSpace> lastColorSpace;
const int* getSwsTable(AVColorSpace cs) {
    int swsCS;
    switch (cs) {
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
        swsCS = SWS_CS_ITU601;
        break;
    
    case AVCOL_SPC_BT709:
        swsCS = SWS_CS_ITU709;
        break;

    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:
    case AVCOL_SPC_CHROMA_DERIVED_NCL:
    case AVCOL_SPC_CHROMA_DERIVED_CL:
    case AVCOL_SPC_ICTCP:
        swsCS = SWS_CS_BT2020;
        break;

    case AVCOL_SPC_FCC:
        swsCS = SWS_CS_FCC;
        break;

    case AVCOL_SPC_SMPTE240M:
        swsCS = SWS_CS_SMPTE240M;
        break;
    
    default:
        swsCS = SWS_CS_DEFAULT;
        break;
    }
    return sws_getCoefficients(swsCS);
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
        sws_setColorspaceDetails(sws_ctx, table, sr, table, dr, b, c, s);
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