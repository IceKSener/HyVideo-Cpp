#include <iostream>
#include <fstream>

#include "FrameGetter/VideoFrameReader.hpp"
#include "FrameConvert.hpp"
#include "rife/rife.h"

using namespace std;

void dump(HvFrame& f, const string& path, int K=3, bool half=false) {
    auto &data = f.fr->data;
    auto &linesize = f.fr->linesize;
    int width=f.fr->width, height=f.fr->height, channel=K, isHalf= half?1:0;
    ofstream o(path, ios::binary);
    o.write((char*)&width, 4);
    o.write((char*)&height, 4);
    o.write((char*)&channel, 4);
    o.write((char*)&isHalf, 4);
    for (int k=0 ; k<K ; ++k) {
        if (k>0 && half) {
            for (int i=0 ; i<height/2 ; ++i) {
                o.write((char*)data[k]+linesize[k]*i, linesize[k]);
            }
        } else {
            for (int i=0 ; i<height ; ++i) {
                o.write((char*)data[k]+linesize[k]*i, linesize[k]);
            }
        }
    }
}

void test1() {
    InputVideo v("W:\\vd.mp4");
    VideoFrameReader r(v);
    HvFrame fa, fb;
    HvFrame fa2, fb2;
    int fn = 180*30;
    while (fn--)
        r.nextFrame(fa);
    fn = 1;
    while (fn--)
        r.nextFrame(fb);
    const int w = fa.fr->width, h = fa.fr->height;
    fa2.createBuffer(w,h,AV_PIX_FMT_RGB24,1);
    fb2.createBuffer(w,h,AV_PIX_FMT_RGB24,1);
    FrameConvert c(w, h, AV_PIX_FMT_RGB24);
    c.convert(fa, fa2);
    c.convert(fb, fb2);

    RIFE rife(-1, false, true, false, 4, false, true, 32, true);
    rife.load(L"./models/RIFE/rife-v4.22-lite");
    ncnn::Mat in0(w, h, fa2.fr->data[0], 3llu, 1);
    ncnn::Mat in1(w, h, fb2.fr->data[0], 3llu, 1);
    ncnn::Mat out;
    out = rife.process_buf(in0, in1, 0.5f, out);
    FILE* f = fopen("W:/bin_0.3", "wb");
    if (f) {
        fwrite(out.data, 1, out.total() * out.elemsize, f);
        fclose(f);
    }
    
    // dump(f, "W:/out1.uint8");
    // dump(f_fin, "W:/out2.uint8");
}
#include "Mat.h"
void test2() {
    uint8_t pix[] = {10,20,30,10,20,30,10,20,30,10,20,30,};
    ncnn::Mat m = ncnn::Mat::from_pixels(pix, ncnn::Mat::PIXEL_RGB, 1, 1);
    m.channel(0).row(0)[0] += 1.3;
    m.channel(1).row(0)[0] += 2.5;
    m.channel(2).row(0)[0] += 3.9;
    m.to_pixels(pix, ncnn::Mat::PIXEL_RGB);
    cout << (int)pix[0] << " "
        << (int)pix[1] << " "
        << (int)pix[2] << endl;
}

int main() {
    try {
        // test1();
        test2();
    } catch (string s) {
        cerr << s << endl;
    }
    return 0;
}