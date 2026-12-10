#ifndef HVFRAME
#define HVFRAME

extern "C" {
    #include "libavutil/frame.h"
}

#include "utils/Assert.hpp"

// RAII 封装 AVFrame结构
class HvFrame {
public:
    AVFrame *fr = nullptr;
    bool isRGBFP = false;   // RGB三平面浮点数据
    inline HvFrame() {
        AssertP(fr = av_frame_alloc());
    }
    inline HvFrame(const HvFrame& f) {
        AssertP(fr = av_frame_alloc());
        av_frame_ref(fr, f.fr);
        isRGBFP = f.isRGBFP;
    }
    inline HvFrame& operator=(const HvFrame& f) {
        if (fr != f.fr) {
            av_frame_unref(fr);
            av_frame_ref(fr, f.fr);
            isRGBFP = f.isRGBFP;
        }
        return *this;
    }
    inline HvFrame(HvFrame&& f) {
        fr = f.fr;
        isRGBFP = f.isRGBFP;
        f.fr = nullptr;
    }
    inline HvFrame& operator=(HvFrame&& f) {
        if (fr != f.fr) {
            av_frame_unref(fr);
            av_frame_move_ref(fr, f.fr);
            isRGBFP = f.isRGBFP;
        }
        return *this;
    }
    inline ~HvFrame() {
        if (fr) av_frame_free(&fr);
    }
    inline bool isEmpty() {
        return fr->height <= 0;
    }
    inline void swap(HvFrame& f) {
        AVFrame* tmp = fr;
        bool tmpB = isRGBFP;
        fr = f.fr;
        isRGBFP = f.isRGBFP;
        f.fr = tmp;
        f.isRGBFP = tmpB;
    }
    inline HvFrame& createBuffer(int width, int height, AVPixelFormat format, int align=0) {
        av_frame_unref(fr);
        fr->width = width;
        fr->height = height;
        fr->format = format;
        Assert(av_frame_get_buffer(fr, align));
        isRGBFP = false;
        return *this;
    }
    inline HvFrame& createRGBFP(int width, int height, int align=16) {
        av_frame_unref(fr);
        fr->width = width;
        fr->height = height;
        fr->format = AV_PIX_FMT_GBRPF32LE;
        size_t cstep = width*height*sizeof(float);
        cstep = (cstep+align-1)/align*align;
        AVBufferRef* buffer = av_buffer_alloc(cstep*3);
        AssertP(buffer);
        fr->buf[0] = buffer;
        fr->data[0] = buffer->data + cstep;
        fr->data[1] = buffer->data + 2*cstep;
        fr->data[2] = buffer->data;
        fr->linesize[0] = fr->linesize[1] = fr->linesize[2] = width*sizeof(float);
        isRGBFP = true;
        return *this;
    }
};
#endif // HVFRAME