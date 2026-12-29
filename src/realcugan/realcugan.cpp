// realcugan implemented with ncnn library

#include "realcugan/realcugan.h"

#include <algorithm>
#include <vector>
#include <map>

// ncnn
#include "cpu.h"

#include "realcugan/comps/realcugan_preproc.comp.hex.h"
#include "realcugan/comps/realcugan_postproc.comp.hex.h"
#include "realcugan/comps/realcugan_4x_postproc.comp.hex.h"
#include "realcugan/comps/realcugan_preproc_tta.comp.hex.h"
#include "realcugan/comps/realcugan_postproc_tta.comp.hex.h"
#include "realcugan/comps/realcugan_4x_postproc_tta.comp.hex.h"

struct RealCUGAN::CpuContext {
    const int w,h,c;
    int tilesize=32, xtiles=0, ytiles=0;
    const int scale, prepadding;
    const ncnn::Option& opt;
    const bool use_int8_storage;
    ncnn::Layer *a2x=nullptr, *a3x=nullptr, *a4x=nullptr;
    CpuContext(const ncnn::Mat& in, int scale, int prepadding, const ncnn::Option& opt, bool use_int8_storage)
        : w(in.w), h(in.h), c(use_int8_storage?in.elemsize:in.c)
        , scale(scale), prepadding(prepadding)
        , opt(opt)
        , use_int8_storage(use_int8_storage)
    { }
    void setTilesize(int tilesize) {
        this->tilesize = tilesize;
        xtiles = (w+tilesize-1) / tilesize;
        ytiles = (h+tilesize-1) / tilesize;
    }
    void setUpscaleLayers(ncnn::Layer* _2x, ncnn::Layer* _3x, ncnn::Layer* _4x) {
        a2x=_2x; a3x=_3x; a4x=_4x;
    }
    // 获取归一化的拓展边缘图像块
    void func_get_padded_tile(const ncnn::Mat& in, ncnn::Mat& in_tile_padded, int xi, int yi, int& tile_w, int& tile_h) const {
        const int tile_x0 = xi * tilesize;
        const int tile_y0 = yi * tilesize;
        tile_w = std::min(w - tile_x0, tilesize);
        tile_h = std::min(h - tile_y0, tilesize);

        int x0 = tile_x0 - prepadding;
        int y0 = tile_y0 - prepadding;
        int x1 = tile_x0 + tile_w + prepadding;
        int y1 = tile_y0 + tile_h + prepadding;
        if (scale == 1 || scale == 3) {
            x1 += (4 - (tile_w & 0x3)) & 0x3;
            y1 += (4 - (tile_h & 0x3)) & 0x3;
        } else if (scale == 2 || scale == 4) {
            x1 += tile_w & 0x1;
            y1 += tile_h & 0x1;
        }

        const int src_x0 = std::max(x0, 0);
        const int src_y0 = std::max(y0, 0);
        const int src_x1 = std::min(x1, w);
        const int src_y1 = std::min(y1, h);
        const int pad_left = src_x0 - x0;
        const int pad_top = src_y0 - y0;
        const int pad_right = x1 - src_x1;
        const int pad_bottom = y1 - src_y1;

        ncnn::Mat cropped(src_x1-src_x0, src_y1-src_y0, 3);
        if (use_int8_storage) {
            constexpr float norm = 1.f / 255.f;
            #pragma omp parallel for
            for (int y=0 ; y<cropped.h ; ++y) {
                auto src = (const uint8_t*)(in.row(src_y0+y)) + src_x0*c;
                for (int q=0 ; q<3 ; ++q) {
                    float* dst = cropped.channel(q).row(y);
                    for (int x=0 ; x<cropped.w ; ++x)
                        dst[x] = src[x*c + q] * norm;
                }
            }
        } else {
            for (int q=0 ; q<3 ; ++q) {
                auto src_channel = in.channel(q);
                auto dst_channel = cropped.channel(q);
                #pragma omp parallel for
                for (int y=0 ; y<cropped.h ; ++y) {
                    const float* src = src_channel.row(src_y0 + y) + src_x0;
                    float* dst = dst_channel.row(y);
                    std::copy(src, src + cropped.w, dst);
                }
            }
        }

        ncnn::copy_make_border(cropped, in_tile_padded, pad_top, pad_bottom, pad_left, pad_right, 2, 0.f, opt);
    }
    // 获取八个方向的归一化填充图块
    void func_get_padded_tiles_tta(const ncnn::Mat& in, ncnn::Mat in_tile_padded[8], int xi, int yi, int& tile_w, int& tile_h) const {
        func_get_padded_tile(in, in_tile_padded[0], xi, yi, tile_w, tile_h);
        const int W=in_tile_padded[0].w, H=in_tile_padded[0].h;

        for (int i=1 ; i<4 ; ++i)
            in_tile_padded[i].create(W, H, 3);
        for (int i=4 ; i<8 ; ++i)
            in_tile_padded[i].create(H, W, 3);
        
        for (int q=0 ; q<3 ; q++) {
            const ncnn::Mat tile_0 = in_tile_padded[0].channel(q);
            ncnn::Mat tile_1 = in_tile_padded[1].channel(q);
            ncnn::Mat tile_2 = in_tile_padded[2].channel(q);
            ncnn::Mat tile_3 = in_tile_padded[3].channel(q);
            ncnn::Mat tile_4 = in_tile_padded[4].channel(q);
            ncnn::Mat tile_5 = in_tile_padded[5].channel(q);
            ncnn::Mat tile_6 = in_tile_padded[6].channel(q);
            ncnn::Mat tile_7 = in_tile_padded[7].channel(q);

            #pragma omp parallel for
            for (int i=0 ; i<H ; i++) {
                const float* ptr = tile_0.row(i);
                float* outptr1 = tile_1.row(H - 1 - i);
                float* outptr2 = tile_2.row(i) + W - 1;
                float* outptr3 = tile_3.row(H - 1 - i) + W - 1;

                float* outptr4 = tile_4.row(0) + i;
                float* outptr5 = tile_5.row(W - 1) + i;
                float* outptr6 = tile_6.row(0) + H - 1 - i;
                float* outptr7 = tile_7.row(W - 1) + H - 1 - i;

                for (int j=0 ; j<W ; j++) {
                    float v = *ptr++;

                    *outptr1++ = v;
                    *outptr2-- = v;
                    *outptr3-- = v;
                    *outptr4 = v;
                    *outptr5 = v;
                    *outptr6 = v;
                    *outptr7 = v;

                    outptr4 += H;
                    outptr5 -= H;
                    outptr6 += H;
                    outptr7 -= H;
                }
            }
        }
    }
    // 提取可能的透明通道块
    void func_get_alpha_tile(const ncnn::Mat& in, ncnn::Mat& in_alpha_tile, int xi, int yi) const {
        if (c != 4) return;
        const int tile_x0 = xi * tilesize;
        const int tile_y0 = yi * tilesize;
        const int tile_w = std::min(w - tile_x0, tilesize);
        const int tile_h = std::min(h - tile_y0, tilesize);

        in_alpha_tile.create(tile_w, tile_h, 1);
        if (use_int8_storage) {
            #pragma omp parallel for
            for (int y=0 ; y<tile_h ; ++y) {
                auto src = (const uint8_t*)(in.row(tile_y0+y)) + tile_x0*c;
                float* dst = in_alpha_tile.row(y);
                for (int x=0 ; x<tile_w ; ++x) {
                    dst[x] = src[3];
                    src += c;
                }
            }
        } else {
            auto src_channel = in.channel(3);
            #pragma omp parallel for
            for (int y=0 ; y<tile_h ; ++y) {
                auto src = src_channel.row(tile_y0+y) + tile_x0;
                float* dst = in_alpha_tile.row(y);
                std::copy(src, src+tile_w, dst);
            }
        }
    }
    // 扩大透明块
    void func_upscale_alhpa_tile(const ncnn::Mat& in_alpha_tile, ncnn::Mat& out_alpha_tile) const {
        if (c!=4 || in_alpha_tile.empty()) return;
        switch (scale) {
        case 2: a2x->forward(in_alpha_tile, out_alpha_tile, opt); break;
        case 3: a3x->forward(in_alpha_tile, out_alpha_tile, opt); break;
        case 4: a4x->forward(in_alpha_tile, out_alpha_tile, opt); break;
        default: out_alpha_tile = in_alpha_tile; break;
        }
    }
    // 0~1 转 0~255区间值
    constexpr static uint8_t to_pixel_value(float v) {
        if (v<=0) return 0;
        if (v>=1) return 255;
        return v*255.f+0.5f;
    };
    // 0~255区间值限制
    constexpr static uint8_t to_alpha_value(float v) {
        if (v<=0) return 0;
        if (v>=255) return 255;
        return v+0.5f;
    };
    // 处理RGB输出并合并未归一化的alpha通道
    void func_post_proc(const ncnn::Mat& in_tile_padded, const ncnn::Mat& out_tile, const ncnn::Mat& out_alpha, ncnn::Mat& out, int xi, int yi) const {
        const int out_x0 = xi*tilesize*scale;
        const int out_y0 = yi*tilesize*scale;
        const int out_dx = std::min(w*scale-out_x0, tilesize*scale);
        const int out_dy = std::min(h*scale-out_y0, tilesize*scale);
        for (int q = 0; q < c; q++) {
            if (q < 3) {
                const auto it_chan = in_tile_padded.channel(q);
                const auto ot_chan = out_tile.channel(q);
                #pragma omp parallel for
                for (int i=0 ; i<out_dy ; i++) {
                    auto ptr = ot_chan.row(i);
                    if (use_int8_storage) {
                        auto outptr = (uint8_t*)out.row(out_y0+i) + out_x0*c + q;
                        if (scale == 4) {
                            const float* inptr = it_chan.row(prepadding+(i>>2)) + prepadding;
                            for (int j=0 ; j<out_dx ; j++) {
                                *outptr = to_pixel_value(*ptr++ + inptr[j>>2]);
                                outptr+=c;
                            }
                        } else {
                            for (int j=0 ; j<out_dx ; j++) {
                                *outptr = to_pixel_value(*ptr++);
                                outptr+=c;
                            }
                        }
                    } else {
                        float* outptr = out.channel(q).row(out_y0+i) + out_x0;
                        if (scale == 4) {
                            const float* inptr = it_chan.row(prepadding+(i>>2)) + prepadding;
                            for (int j=0 ; j<out_dx ; j++) {
                                *outptr++ = *ptr++ + inptr[j>>2];
                            }
                        } else {
                            for (int j=0 ; j<out_dx ; j++) {
                                *outptr++ = *ptr++ ;
                            }
                        }
                    }
                }
            } else if (q==3 && !out_alpha.empty()) {
                if (use_int8_storage) {
                    #pragma omp parallel for
                    for (int i=0 ; i<out_dy ; i++) {
                        const float* ptr = out_alpha.row(i);
                        auto outptr = (uint8_t*)out.row(out_y0+i) + out_x0*c + q;
                        for (int j=0 ; j<out_dx ; j++) {
                            *outptr = to_alpha_value(*ptr++);
                            outptr += c;
                        }
                    }
                } else {
                    auto out_chan = out.channel(3);
                    #pragma omp parallel for
                    for (int i=0 ; i<out_dy ; i++) {
                        const float* ptr = out_alpha.row(i);
                        float* outptr = out_chan.row(out_y0+i) + out_x0;
                        for (int j=0 ; j<out_dx ; j++)
                            *outptr++ = to_alpha_value(*ptr++);
                    }
                }
            }
        }
    }
    // TTA的后处理
    void func_post_proc_tta(const ncnn::Mat& in_tile_padded, const ncnn::Mat out_tile[8], const ncnn::Mat& out_alpha, ncnn::Mat& out, int xi, int yi) const {
        const int out_x0 = xi*tilesize*scale;
        const int out_y0 = yi*tilesize*scale;
        const int out_dx = std::min(w*scale-out_x0, tilesize*scale);
        const int out_dy = std::min(h*scale-out_y0, tilesize*scale);
        const int W=out_tile[0].w, H=out_tile[0].h;
        constexpr float avg = 1.f/8;
        
        for (int q = 0; q < 3; q++) {
            const ncnn::Mat out_tile_0 = out_tile[0].channel(q);
            const ncnn::Mat out_tile_1 = out_tile[1].channel(q);
            const ncnn::Mat out_tile_2 = out_tile[2].channel(q);
            const ncnn::Mat out_tile_3 = out_tile[3].channel(q);
            const ncnn::Mat out_tile_4 = out_tile[4].channel(q);
            const ncnn::Mat out_tile_5 = out_tile[5].channel(q);
            const ncnn::Mat out_tile_6 = out_tile[6].channel(q);
            const ncnn::Mat out_tile_7 = out_tile[7].channel(q);
            const ncnn::Mat in_chan = in_tile_padded.channel(q);
            #pragma omp parallel for
            for (int i = 0; i < out_dy; i++) {
                const float* inptr = in_chan.row(prepadding + (i>>2)) + prepadding;
                const float* ptr0 = out_tile_0.row(i);
                const float* ptr1 = out_tile_1.row(H - 1 - i);
                const float* ptr2 = out_tile_2.row(i) + W - 1;
                const float* ptr3 = out_tile_3.row(H - 1 - i) + W - 1;
                
                const float* ptr4 = out_tile_4.row(0) + i;
                const float* ptr5 = out_tile_5.row(W - 1) + i;
                const float* ptr6 = out_tile_6.row(0) + H - 1 - i;
                const float* ptr7 = out_tile_7.row(W - 1) + H - 1 - i;

                if (use_int8_storage) {
                    auto outptr = (uint8_t*)out.row(out_y0+i)+ out_x0*c + q;
                    float v;
                    for (int j = 0; j < out_dx; j++) {
                        v = (*ptr0++ + *ptr1++ + *ptr2-- + *ptr3-- + *ptr4 + *ptr5 + *ptr6 + *ptr7) * avg;
                        ptr4 += H;
                        ptr5 -= H;
                        ptr6 += H;
                        ptr7 -= H;
                        if (scale == 4) v += inptr[j>>2];
                        *outptr = to_pixel_value(v);
                        outptr += c;
                    }
                } else {
                    float* outptr = out.channel(q).row(out_y0+i) + out_x0;
                    for (int j = 0; j < out_dx; j++) {
                        outptr[j] = (*ptr0++ + *ptr1++ + *ptr2-- + *ptr3-- + *ptr4 + *ptr5 + *ptr6 + *ptr7) * avg;
                        ptr4 += H;
                        ptr5 -= H;
                        ptr6 += H;
                        ptr7 -= H;
                        if (scale == 4) outptr[j] += inptr[j>>2];
                    }
                }
            }
        }

        if (!out_alpha.empty() && c==4) {
            if (use_int8_storage) {
                #pragma omp parallel for
                for (int i=0 ; i<out_dy ; i++) {
                    const float* ptr = out_alpha.row(i);
                    auto outptr = (uint8_t*)out.row(out_y0+i)+ out_x0*c + 3;
                    for (int j=0 ; j<out_dx ; j++) {
                        *outptr = to_alpha_value(*ptr++);
                        outptr += c;
                    }
                }
            } else {
                auto out_chan = out.channel(3);
                #pragma omp parallel for
                for (int i=0 ; i<out_dy ; i++) {
                    const float* ptr = out_alpha.row(i);
                    float* outptr = out_chan.row(out_y0+i) + out_x0;
                    for (int j=0 ; j<out_dx ; j++)
                        *outptr++ = to_alpha_value(*ptr++);
                }
            }
        }
    }
};

struct RealCUGAN::GpuContext {
    const int w,h,c;
    int tilesize=32, xtiles=0, ytiles=0;
    const int scale, prepadding;
    ncnn::Option opt;
    const size_t gpu_elemsize;
    const bool use_int8_storage;
    ncnn::Layer *a2x=nullptr, *a3x=nullptr, *a4x=nullptr;
    ncnn::VulkanDevice* vkdev;
    ncnn::VkCompute cmd;
    ncnn::VkAllocator* blob_vkallocator, *staging_vkallocator;
    ncnn::Pipeline *preproc=nullptr, *postproc=nullptr, *postproc_4x=nullptr;
    GpuContext(const ncnn::Mat& in, int scale, int prepadding, const ncnn::Option& opt, bool use_int8_storage, ncnn::VulkanDevice* vkdev)
        : w(in.w), h(in.h), c(use_int8_storage?in.elemsize:in.c)
        , scale(scale), prepadding(prepadding)
        , opt(opt), gpu_elemsize(opt.use_fp16_storage ? 2u :4u)
        , use_int8_storage(use_int8_storage)
        , vkdev(vkdev), cmd(vkdev)
    {
        blob_vkallocator = vkdev->acquire_blob_allocator();
        staging_vkallocator = vkdev->acquire_staging_allocator();
        this->opt.blob_vkallocator = blob_vkallocator;
        this->opt.workspace_vkallocator = blob_vkallocator;
        this->opt.staging_vkallocator = staging_vkallocator;
    }
    ~GpuContext() {
        vkdev->reclaim_blob_allocator(blob_vkallocator);
        vkdev->reclaim_staging_allocator(staging_vkallocator);
    }
    void setTilesize(int tilesize) {
        this->tilesize = tilesize;
        xtiles = (w+tilesize-1) / tilesize;
        ytiles = (h+tilesize-1) / tilesize;
    }
    void setUpscaleLayers(ncnn::Layer* _2x, ncnn::Layer* _3x, ncnn::Layer* _4x) {
        a2x=_2x; a3x=_3x; a4x=_4x;
    }
    void setPipeline(ncnn::Pipeline* pre, ncnn::Pipeline* post, ncnn::Pipeline* post4) {
        preproc=pre; postproc=post; postproc_4x=post4;
    }
    // 将一行tiles切出并上传到GPU
    void func_get_yi_tiles(const ncnn::Mat& in, ncnn::VkMat& in_yi, int yi, int& tile_h) {
        const int tile_y0 = yi * tilesize;
        tile_h = std::min(h - tile_y0, tilesize);

        int y0 = tile_y0 - prepadding;
        int y1 = tile_y0 + tile_h + prepadding;
        if (scale == 1 || scale == 3) {
            y1 += (4 - (tile_h & 0x3)) & 0x3;
        } else if (scale == 2 || scale == 4) {
            y1 += tile_h & 0x1;
        }

        const int src_y0 = std::max(y0, 0);
        const int src_y1 = std::min(y1, h);

        if (src_y1-src_y0 == h) {
            cmd.record_clone(in, in_yi, opt);
        } else {
            const int crop_h = src_y1-src_y0;
            if (use_int8_storage) {
                auto data_from = (uint8_t*)in.data + src_y0*w*c;
                ncnn::Mat cropped(w, crop_h, data_from, (size_t)c);
                cmd.record_clone(cropped, in_yi, opt);
            } else {
                ncnn::Mat cropped(w, crop_h, c);
                for (int q=0 ; q<c ; ++q) {
                    auto in_data = in.channel(q).row_range(src_y0, crop_h);
                    float* outptr = cropped.channel(q);
                    memcpy(outptr, in_data.data, in_data.total()*in_data.elemsize);
                }
                cmd.record_clone(cropped, in_yi, opt);
            }
        }
    }
    // 从一行tiles中切出一块tile
    void func_get_xi_tile(const ncnn::VkMat& in_yi, ncnn::VkMat& in_tile_padded, ncnn::VkMat& in_alpha_tile, int xi, int yi, bool need_alpha=true) {
        const int tile_x0 = xi * tilesize;
        const int tile_y0 = yi * tilesize;
        const int tile_w = std::min(w - tile_x0, tilesize);
        const int tile_h = std::min(h - tile_y0, tilesize);

        int x0 = tile_x0 - prepadding;
        int y0 = tile_y0 - prepadding;
        int x1 = tile_x0 + tile_w + prepadding;
        int y1 = tile_y0 + tile_h + prepadding;
        if (scale == 1 || scale == 3) {
            x1 += (4 - (tile_w & 0x3)) & 0x3;
            y1 += (4 - (tile_h & 0x3)) & 0x3;
        } else if (scale == 2 || scale == 4) {
            x1 += tile_w & 0x1;
            y1 += tile_h & 0x1;
        }
        in_tile_padded.create(x1-x0, y1-y0, c, gpu_elemsize, blob_vkallocator);
        if (c==4 && need_alpha)
            in_alpha_tile.create(tile_w, tile_h, 1, gpu_elemsize, blob_vkallocator);

        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = in_yi;
        bindings[1] = in_tile_padded;
        bindings[2] = in_alpha_tile;

        std::vector<ncnn::vk_constant_type> constants(13);
        constants[0].i = in_yi.w;
        constants[1].i = in_yi.h;
        constants[2].i = in_yi.cstep;
        constants[3].i = in_tile_padded.w;
        constants[4].i = in_tile_padded.h;
        constants[5].i = in_tile_padded.cstep;
        constants[6].i = prepadding;
        constants[7].i = prepadding;
        constants[8].i = tile_x0;
        constants[9].i = std::min(tile_y0, prepadding);
        constants[10].i = c;
        constants[11].i = in_alpha_tile.w;
        constants[12].i = in_alpha_tile.h;

        ncnn::VkMat dispatcher;
        dispatcher.w = in_tile_padded.w;
        dispatcher.h = in_tile_padded.h;
        dispatcher.c = need_alpha ? c : 3;

        cmd.record_pipeline(preproc, bindings, constants, dispatcher);
    }
    // 从一行tiles中切出一块tile并转为8个方向
    void func_get_xi_tile_tta(const ncnn::VkMat& in_yi, ncnn::VkMat in_tile_padded[8], ncnn::VkMat& in_alpha_tile, int xi, int yi, bool need_alpha=true) {
        const int tile_x0 = xi * tilesize;
        const int tile_y0 = yi * tilesize;
        const int tile_w = std::min(w - tile_x0, tilesize);
        const int tile_h = std::min(h - tile_y0, tilesize);

        int x0 = tile_x0 - prepadding;
        int y0 = tile_y0 - prepadding;
        int x1 = tile_x0 + tile_w + prepadding;
        int y1 = tile_y0 + tile_h + prepadding;
        if (scale == 1 || scale == 3) {
            x1 += (4 - (tile_w & 0x3)) & 0x3;
            y1 += (4 - (tile_h & 0x3)) & 0x3;
        } else if (scale == 2 || scale == 4) {
            x1 += tile_w & 0x1;
            y1 += tile_h & 0x1;
        }

        for (int i=0 ; i<4 ; ++i)
            in_tile_padded[i].create(x1-x0, y1-y0, 3, gpu_elemsize, blob_vkallocator);
        for (int i=4 ; i<8 ; ++i)
            in_tile_padded[i].create(y1-y0, x1-x0, 3, gpu_elemsize, blob_vkallocator);

        if (c==4 && need_alpha)
            in_alpha_tile.create(tile_w, tile_h, 1, gpu_elemsize, blob_vkallocator);

        std::vector<ncnn::VkMat> bindings(10);
        bindings[0] = in_yi;
        for (int i=0 ; i<8 ; ++i)
            bindings[i+1] = in_tile_padded[i];
        bindings[9] = in_alpha_tile;

        std::vector<ncnn::vk_constant_type> constants(13);
        constants[0].i = in_yi.w;
        constants[1].i = in_yi.h;
        constants[2].i = in_yi.cstep;
        constants[3].i = in_tile_padded[0].w;
        constants[4].i = in_tile_padded[0].h;
        constants[5].i = in_tile_padded[0].cstep;
        constants[6].i = prepadding;
        constants[7].i = prepadding;
        constants[8].i = tile_x0;
        constants[9].i = std::min(tile_y0, prepadding);
        constants[10].i = c;
        constants[11].i = in_alpha_tile.w;
        constants[12].i = in_alpha_tile.h;

        ncnn::VkMat dispatcher;
        dispatcher.w = in_tile_padded[0].w;
        dispatcher.h = in_tile_padded[0].h;
        dispatcher.c = need_alpha ? c : 3;

        cmd.record_pipeline(preproc, bindings, constants, dispatcher);
    }
    // 扩大透明块
    void func_upscale_alhpa_tile(const ncnn::VkMat& in_alpha_tile, ncnn::VkMat& out_alpha_tile) {
        if (c!=4 || in_alpha_tile.empty()) return;
        switch (scale) {
        case 2: a2x->forward(in_alpha_tile, out_alpha_tile, cmd, opt); break;
        case 3: a3x->forward(in_alpha_tile, out_alpha_tile, cmd, opt); break;
        case 4: a4x->forward(in_alpha_tile, out_alpha_tile, cmd, opt); break;
        default: out_alpha_tile = in_alpha_tile; break;
        }
    }
    // 处理RGB输出并合并未归一化的alpha通道
    void func_post_proc(const ncnn::VkMat& in_yi, const ncnn::VkMat& out_tile, const ncnn::VkMat& out_alpha_tile, ncnn::VkMat& out_yi, int xi, int yi) {
        const int out_x0 = xi*tilesize*scale;
        const int out_x1 = std::min((xi+1)*tilesize*scale, out_yi.w);
        const int out_dx = out_x1 - out_x0;
        if (scale == 4) {
            std::vector<ncnn::VkMat> bindings(4);
            bindings[0] = in_yi;
            bindings[1] = out_tile;
            bindings[2] = out_alpha_tile;
            bindings[3] = out_yi;

            std::vector<ncnn::vk_constant_type> constants(16);
            constants[0].i = in_yi.w;
            constants[1].i = in_yi.h;
            constants[2].i = in_yi.cstep;
            constants[3].i = out_tile.w;
            constants[4].i = out_tile.h;
            constants[5].i = out_tile.cstep;
            constants[6].i = out_yi.w;
            constants[7].i = out_yi.h;
            constants[8].i = out_yi.cstep;
            constants[9].i = xi*tilesize;
            constants[10].i = std::min(yi*tilesize, prepadding);
            constants[11].i = out_x0;
            constants[12].i = out_dx;
            constants[13].i = c;
            constants[14].i = out_alpha_tile.w;
            constants[15].i = out_alpha_tile.h;

            ncnn::VkMat dispatcher;
            dispatcher.w = out_dx;
            dispatcher.h = out_yi.h;
            dispatcher.c = c;

            cmd.record_pipeline(postproc_4x, bindings, constants, dispatcher);
        } else {
            std::vector<ncnn::VkMat> bindings(3);
            bindings[0] = out_tile;
            bindings[1] = out_alpha_tile;
            bindings[2] = out_yi;

            std::vector<ncnn::vk_constant_type> constants(11);
            constants[0].i = out_tile.w;
            constants[1].i = out_tile.h;
            constants[2].i = out_tile.cstep;
            constants[3].i = out_yi.w;
            constants[4].i = out_yi.h;
            constants[5].i = out_yi.cstep;
            constants[6].i = out_x0;
            constants[7].i = out_dx;
            constants[8].i = c;
            constants[9].i = out_alpha_tile.w;
            constants[10].i = out_alpha_tile.h;

            ncnn::VkMat dispatcher;
            dispatcher.w = out_dx;
            dispatcher.h = out_yi.h;
            dispatcher.c = c;

            cmd.record_pipeline(postproc, bindings, constants, dispatcher);
        }
    }
    // 处理RGB输出并合并未归一化的alpha通道
    void func_post_proc_tta(const ncnn::VkMat& in_yi, const ncnn::VkMat out_tile[8], const ncnn::VkMat& out_alpha_tile, ncnn::VkMat& out_yi, int xi, int yi) {
        const int out_x0 = xi*tilesize*scale;
        const int out_x1 = std::min((xi+1)*tilesize*scale, out_yi.w);
        const int out_dx = out_x1 - out_x0;
        if (scale == 4) {
            std::vector<ncnn::VkMat> bindings(11);
            bindings[0] = in_yi;
            for (int i=0 ; i<8 ; ++i)
                bindings[i+1] = out_tile[i];
            bindings[9] = out_alpha_tile;
            bindings[10] = out_yi;

            std::vector<ncnn::vk_constant_type> constants(16);
            constants[0].i = in_yi.w;
            constants[1].i = in_yi.h;
            constants[2].i = in_yi.cstep;
            constants[3].i = out_tile[0].w;
            constants[4].i = out_tile[0].h;
            constants[5].i = out_tile[0].cstep;
            constants[6].i = out_yi.w;
            constants[7].i = out_yi.h;
            constants[8].i = out_yi.cstep;
            constants[9].i = xi*tilesize;
            constants[10].i = std::min(yi*tilesize, prepadding);
            constants[11].i = out_x0;
            constants[12].i = out_dx;
            constants[13].i = c;
            constants[14].i = out_alpha_tile.w;
            constants[15].i = out_alpha_tile.h;

            ncnn::VkMat dispatcher;
            dispatcher.w = out_dx;
            dispatcher.h = out_yi.h;
            dispatcher.c = c;

            cmd.record_pipeline(postproc_4x, bindings, constants, dispatcher);
        } else {
            std::vector<ncnn::VkMat> bindings(10);
            for (int i=0 ; i<8 ; ++i)
                bindings[i] = out_tile[i];
            bindings[8] = out_alpha_tile;
            bindings[9] = out_yi;

            std::vector<ncnn::vk_constant_type> constants(11);
            constants[0].i = out_tile[0].w;
            constants[1].i = out_tile[0].h;
            constants[2].i = out_tile[0].cstep;
            constants[3].i = out_yi.w;
            constants[4].i = out_yi.h;
            constants[5].i = out_yi.cstep;
            constants[6].i = out_x0;
            constants[7].i = out_dx;
            constants[8].i = c;
            constants[9].i = out_alpha_tile.w;
            constants[10].i = out_alpha_tile.h;

            ncnn::VkMat dispatcher;
            dispatcher.w = out_dx;
            dispatcher.h = out_yi.h;
            dispatcher.c = c;

            cmd.record_pipeline(postproc, bindings, constants, dispatcher);
        }
    }
    // 将一行输出tiles写到对应内存位置
    void func_download_yi(ncnn::VkMat& out_yi, ncnn::Mat& out, int yi) {
        if (use_int8_storage) {
            ncnn::Mat out_tmp(out_yi.w, out_yi.h, (uint8_t*)out.data + yi*tilesize*scale * w*scale*c, (size_t)c);
            cmd.record_clone(out_yi, out_tmp, opt);
            cmd.submit_and_wait();
        } else {
            ncnn::Mat out_tmp;
            cmd.record_clone(out_yi, out_tmp, opt);
            cmd.submit_and_wait();
            for (int q=0 ; q<c ; ++q) {
                auto out_data = out.channel(q).row_range(yi*tilesize*scale, out_yi.h);
                memcpy(out_data.data, out_tmp.channel(q).data, out_data.total()*out_data.elemsize);
            }
        }
    }
};

class FeatureCache {
public:
    void clear() {
        gpu_cache.clear();
        cpu_cache.clear();
    }

    std::string make_key(int yi, int xi, int ti, const std::string& name) const {
        return std::to_string(yi) + "-" + std::to_string(xi) + "-" + std::to_string(ti) + "-" + name;
    }

    void load(int yi, int xi, int ti, const std::string& name, ncnn::VkMat& feat) {
        feat = gpu_cache[make_key(yi, xi, ti, name)];
    }

    void save(int yi, int xi, int ti, const std::string& name, ncnn::VkMat& feat) {
        gpu_cache[make_key(yi, xi, ti, name)] = feat;
    }

    void load(int yi, int xi, int ti, const std::string& name, ncnn::Mat& feat) {
        feat = cpu_cache[make_key(yi, xi, ti, name)];
    }

    void save(int yi, int xi, int ti, const std::string& name, ncnn::Mat& feat) {
        cpu_cache[make_key(yi, xi, ti, name)] = feat;
    }

public:
    std::map<std::string, ncnn::VkMat> gpu_cache;
    std::map<std::string, ncnn::Mat> cpu_cache;
};

RealCUGAN::RealCUGAN(int gpuid, bool _tta_mode, int num_threads, bool use_int8_storage)
    :use_int8_storage(use_int8_storage)
{
    vkdev = gpuid == -1 ? 0 : ncnn::get_gpu_device(gpuid);

    net.opt.num_threads = num_threads;

    realcugan_preproc = 0;
    realcugan_postproc = 0;
    realcugan_4x_postproc = 0;
    bicubic_2x = 0;
    bicubic_3x = 0;
    bicubic_4x = 0;
    tta_mode = _tta_mode;
}

RealCUGAN::~RealCUGAN() {
    // cleanup preprocess and postprocess pipeline
    {
        delete realcugan_preproc;
        delete realcugan_postproc;
        delete realcugan_4x_postproc;
    }

    bicubic_2x->destroy_pipeline(net.opt);
    delete bicubic_2x;

    bicubic_3x->destroy_pipeline(net.opt);
    delete bicubic_3x;

    bicubic_4x->destroy_pipeline(net.opt);
    delete bicubic_4x;
}

#if _WIN32
int RealCUGAN::load(const std::wstring& parampath, const std::wstring& modelpath)
#else
int RealCUGAN::load(const std::string& parampath, const std::string& modelpath)
#endif
{
    net.opt.use_vulkan_compute = vkdev ? true : false;
    net.opt.use_fp16_packed = true;
    net.opt.use_fp16_storage = vkdev ? true : false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_storage = use_int8_storage;

    if (vkdev != nullptr)
        net.set_vulkan_device(vkdev);

#if _WIN32
    {
        FILE* fp = _wfopen(parampath.c_str(), L"rb");
        if (!fp) {
            fwprintf(stderr, L"_wfopen %ls failed\n", parampath.c_str());
            return -1;
        }

        net.load_param(fp);

        fclose(fp);
    }
    {
        FILE* fp = _wfopen(modelpath.c_str(), L"rb");
        if (!fp) {
            fwprintf(stderr, L"_wfopen %ls failed\n", modelpath.c_str());
            return -1;
        }

        net.load_model(fp);

        fclose(fp);
    }
#else
    net.load_param(parampath.c_str());
    net.load_model(modelpath.c_str());
#endif

    // initialize preprocess and postprocess pipeline
    if (vkdev) {
        std::vector<ncnn::vk_specialization_type> specializations(1);
        specializations[0].i = 0;

        {
            std::vector<uint32_t> spirv;
            static ncnn::Mutex lock;
            {
                ncnn::MutexLockGuard guard(lock);
                if (spirv.empty()) {
                    if (tta_mode)
                        compile_spirv_module(realcugan_preproc_tta_comp_data, sizeof(realcugan_preproc_tta_comp_data), net.opt, spirv);
                    else
                        compile_spirv_module(realcugan_preproc_comp_data, sizeof(realcugan_preproc_comp_data), net.opt, spirv);
                }
            }

            realcugan_preproc = new ncnn::Pipeline(vkdev);
            realcugan_preproc->set_optimal_local_size_xyz(8, 8, 3);
            realcugan_preproc->create(spirv.data(), spirv.size() * 4, specializations);
        }

        {
            std::vector<uint32_t> spirv;
            static ncnn::Mutex lock;
            {
                ncnn::MutexLockGuard guard(lock);
                if (spirv.empty()) {
                    if (tta_mode)
                        compile_spirv_module(realcugan_postproc_tta_comp_data, sizeof(realcugan_postproc_tta_comp_data), net.opt, spirv);
                    else
                        compile_spirv_module(realcugan_postproc_comp_data, sizeof(realcugan_postproc_comp_data), net.opt, spirv);
                }
            }

            realcugan_postproc = new ncnn::Pipeline(vkdev);
            realcugan_postproc->set_optimal_local_size_xyz(8, 8, 3);
            realcugan_postproc->create(spirv.data(), spirv.size() * 4, specializations);
        }

        {
            std::vector<uint32_t> spirv;
            static ncnn::Mutex lock;
            {
                ncnn::MutexLockGuard guard(lock);
                if (spirv.empty()) {
                    if (tta_mode)
                        compile_spirv_module(realcugan_4x_postproc_tta_comp_data, sizeof(realcugan_4x_postproc_tta_comp_data), net.opt, spirv);
                    else
                        compile_spirv_module(realcugan_4x_postproc_comp_data, sizeof(realcugan_4x_postproc_comp_data), net.opt, spirv);
                }
            }

            realcugan_4x_postproc = new ncnn::Pipeline(vkdev);
            realcugan_4x_postproc->set_optimal_local_size_xyz(8, 8, 3);
            realcugan_4x_postproc->create(spirv.data(), spirv.size() * 4, specializations);
        }
    }

    // bicubic 2x/3x/4x for alpha channel
    {
        bicubic_2x = ncnn::create_layer("Interp");
        bicubic_2x->vkdev = vkdev;

        ncnn::ParamDict pd;
        pd.set(0, 3);// bicubic
        pd.set(1, 2.f);
        pd.set(2, 2.f);
        bicubic_2x->load_param(pd);

        bicubic_2x->create_pipeline(net.opt);
    }
    {
        bicubic_3x = ncnn::create_layer("Interp");
        bicubic_3x->vkdev = vkdev;

        ncnn::ParamDict pd;
        pd.set(0, 3);// bicubic
        pd.set(1, 3.f);
        pd.set(2, 3.f);
        bicubic_3x->load_param(pd);

        bicubic_3x->create_pipeline(net.opt);
    }
    {
        bicubic_4x = ncnn::create_layer("Interp");
        bicubic_4x->vkdev = vkdev;

        ncnn::ParamDict pd;
        pd.set(0, 3);// bicubic
        pd.set(1, 4.f);
        pd.set(2, 4.f);
        bicubic_4x->load_param(pd);

        bicubic_4x->create_pipeline(net.opt);
    }

    return 0;
}

ncnn::Mat RealCUGAN::process(const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    if (noise == -1 && scale == 1) {
        outimage = inimage;
        return outimage;
    }

    const bool syncgap_needed = tilesize < std::max(inimage.w, inimage.h);
    const int syncgap = syncgap_needed ? this->syncgap : 0;

    if (vkdev) {
        process_gpu(inimage, outimage, syncgap);
    } else {
        // cpu only
        process_cpu(inimage, outimage, syncgap);
    }

    return outimage;
}

int RealCUGAN::process_cpu(const ncnn::Mat& inimage, ncnn::Mat& outimage, int syncgap) const {
    if (noise == -1 && scale == 1) {
        outimage = inimage;
        return 0;
    }

    outimage.create(inimage.w*scale, inimage.h*scale, inimage.c, inimage.elemsize);
    CpuContext ctx(inimage, scale, prepadding, net.opt, use_int8_storage);
    ctx.setTilesize(tilesize);
    ctx.setUpscaleLayers(bicubic_2x, bicubic_3x, bicubic_4x);

    if (syncgap == 1)
        process_cpu_se(ctx, inimage, outimage);
    else if (syncgap == 2)
        process_cpu_se_rough(ctx, inimage, outimage);
    else if (syncgap == 3)
        process_cpu_se_very_rough(ctx, inimage, outimage);
    else
        process_cpu_nose(ctx, inimage, outimage);
    return 0;
}

int RealCUGAN::process_gpu(const ncnn::Mat& inimage, ncnn::Mat& outimage, int syncgap) const {
    if (noise == -1 && scale == 1) {
        outimage = inimage;
        return 0;
    }

    outimage.create(inimage.w*scale, inimage.h*scale, inimage.c, inimage.elemsize);
    GpuContext ctx(inimage, scale, prepadding, net.opt, use_int8_storage, vkdev);
    ctx.setTilesize(tilesize);
    ctx.setUpscaleLayers(bicubic_2x, bicubic_3x, bicubic_4x);
    ctx.setPipeline(realcugan_preproc, realcugan_postproc, realcugan_4x_postproc);
    if (syncgap == 1)
        process_gpu_se(ctx, inimage, outimage);
    else if (syncgap == 2)
        process_gpu_se_rough(ctx, inimage, outimage);
    else if (syncgap == 3)
        process_gpu_se_very_rough(ctx, inimage, outimage);
    else
        process_gpu_nose(ctx, inimage, outimage);
    return 0;
}

int RealCUGAN::process_gpu_nose(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const{
    const int w=ctx.w, h=ctx.h;

    for (int yi=0 ; yi<ctx.ytiles ; yi++) {
        if (yi > 0) ctx.cmd.reset();
        ncnn::VkMat in_yi_gpu;
        int tile_h;
        ctx.func_get_yi_tiles(inimage, in_yi_gpu, yi, tile_h);

        ncnn::VkMat out_yi_gpu;
        if (use_int8_storage)
            out_yi_gpu.create(w*scale, tile_h*scale, (size_t)ctx.c, ctx.blob_vkallocator);
        else
            out_yi_gpu.create(w*scale, tile_h*scale, ctx.c, (size_t)4u, ctx.blob_vkallocator);

        for (int xi=0 ; xi<ctx.xtiles ; ++xi) {
            if (tta_mode) {
                // preproc
                ncnn::VkMat in_tile_gpu[8];
                ncnn::VkMat in_alpha_tile_gpu;
                ctx.func_get_xi_tile_tta(in_yi_gpu, in_tile_gpu, in_alpha_tile_gpu, xi, yi);

                // realcugan
                ncnn::VkMat out_tile_gpu[8];
                for (int ti=0 ; ti<8 ; ti++) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.set_blob_vkallocator(ctx.blob_vkallocator);
                    ex.set_workspace_vkallocator(ctx.blob_vkallocator);
                    ex.set_staging_vkallocator(ctx.staging_vkallocator);
                    ex.input("in0", in_tile_gpu[ti]);
                    ex.extract("out0", out_tile_gpu[ti], ctx.cmd);
                }

                ncnn::VkMat out_alpha_tile_gpu;
                ctx.func_upscale_alhpa_tile(in_alpha_tile_gpu, out_alpha_tile_gpu);

                // postproc
                ctx.func_post_proc_tta(in_yi_gpu, out_tile_gpu, out_alpha_tile_gpu, out_yi_gpu, xi, yi);
            } else {
                // preproc
                ncnn::VkMat in_tile_gpu;
                ncnn::VkMat in_alpha_tile_gpu;
                ctx.func_get_xi_tile(in_yi_gpu, in_tile_gpu, in_alpha_tile_gpu, xi, yi);

                // realcugan
                ncnn::VkMat out_tile_gpu;
                ncnn::Extractor ex = net.create_extractor();
                ex.set_blob_vkallocator(ctx.blob_vkallocator);
                ex.set_workspace_vkallocator(ctx.blob_vkallocator);
                ex.set_staging_vkallocator(ctx.staging_vkallocator);
                ex.input("in0", in_tile_gpu);
                ex.extract("out0", out_tile_gpu, ctx.cmd);

                ncnn::VkMat out_alpha_tile_gpu;
                ctx.func_upscale_alhpa_tile(in_alpha_tile_gpu, out_alpha_tile_gpu);

                // postproc
                ctx.func_post_proc(in_yi_gpu, out_tile_gpu, out_alpha_tile_gpu, out_yi_gpu, xi, yi);
            }
            ctx.cmd.submit_and_wait();
            ctx.cmd.reset();
        }

        // download
        ctx.func_download_yi(out_yi_gpu, outimage, yi);
    }
    return 0;
}
int RealCUGAN::process_gpu_se(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    FeatureCache cache;

    std::vector<std::string> in0 = {};
    std::vector<std::string> out0 = {"gap0"};
    process_gpu_se_stage0(ctx, inimage, in0, out0, cache);

    std::vector<std::string> gap0 = {"gap0"};
    process_gpu_se_sync_gap(ctx, inimage, gap0, cache);

    std::vector<std::string> in1 = {"gap0"};
    std::vector<std::string> out1 = {"gap1"};
    process_gpu_se_stage0(ctx, inimage, in1, out1, cache);

    std::vector<std::string> gap1 = {"gap1"};
    process_gpu_se_sync_gap(ctx, inimage, gap1, cache);

    std::vector<std::string> in2 = {"gap0", "gap1"};
    std::vector<std::string> out2 = {"gap2"};
    process_gpu_se_stage0(ctx, inimage, in2, out2, cache);

    std::vector<std::string> gap2 = {"gap2"};
    process_gpu_se_sync_gap(ctx, inimage, gap2, cache);

    std::vector<std::string> in3 = {"gap0", "gap1", "gap2"};
    std::vector<std::string> out3 = {"gap3"};
    process_gpu_se_stage0(ctx, inimage, in3, out3, cache);

    std::vector<std::string> gap3 = {"gap3"};
    process_gpu_se_sync_gap(ctx, inimage, gap3, cache);

    std::vector<std::string> in4 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_stage2(ctx, inimage, in4, outimage, cache);

    cache.clear();

    return 0;
}
int RealCUGAN::process_gpu_se_rough(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    FeatureCache cache;

    std::vector<std::string> in0 = {};
    std::vector<std::string> out0 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_stage0(ctx, inimage, in0, out0, cache);

    std::vector<std::string> gap0 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_sync_gap(ctx, inimage, gap0, cache);

    std::vector<std::string> in4 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_stage2(ctx, inimage, in4, outimage, cache);

    cache.clear();

    return 0;
}
int RealCUGAN::process_gpu_se_very_rough(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    FeatureCache cache;

    ctx.setTilesize(32);

    std::vector<std::string> in0 = {};
    std::vector<std::string> out0 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_stage0<true>(ctx, inimage, in0, out0, cache);

    std::vector<std::string> gap0 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_sync_gap<true>(ctx, inimage, gap0, cache);

    ctx.setTilesize(tilesize);

    std::vector<std::string> in4 = {"gap0", "gap1", "gap2", "gap3"};
    process_gpu_se_stage2(ctx, inimage, in4, outimage, cache);

    cache.clear();

    return 0;
}
template <bool very_rough>
int RealCUGAN::process_gpu_se_stage0(GpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, const std::vector<std::string>& outnames, FeatureCache& cache) const {
    constexpr int step = very_rough ? 3 : 1;
    constexpr int detect = very_rough ? 2 : 0;
    
    for (int yi=0 ; yi+detect<ctx.ytiles; yi+=step) {
        ncnn::VkMat in_yi_gpu;
        int tile_h;
        ctx.func_get_yi_tiles(inimage, in_yi_gpu, yi, tile_h);

        for (int xi=0 ; xi+detect<ctx.xtiles ; xi+=step) {
            if (tta_mode) {
                // preproc
                ncnn::VkMat in_tile_gpu[8];
                ncnn::VkMat in_alpha_tile_gpu;
                ctx.func_get_xi_tile_tta(in_yi_gpu, in_tile_gpu, in_alpha_tile_gpu, xi, yi, false);

                // realcugan
                ncnn::VkMat out_tile_gpu[8];
                for (int ti=0 ; ti<8 ; ti++) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.set_blob_vkallocator(ctx.opt.blob_vkallocator);
                    ex.set_workspace_vkallocator(ctx.opt.blob_vkallocator);
                    ex.set_staging_vkallocator(ctx.opt.staging_vkallocator);
                    ex.input("in0", in_tile_gpu[ti]);
                    for (size_t i=0 ; i<names.size() ; i++) {
                        ncnn::VkMat feat;
                        cache.load(yi, xi, ti, names[i], feat);
                        ex.input(names[i].c_str(), feat);
                    }
                    for (size_t i=0 ; i<outnames.size() ; i++) {
                        ncnn::VkMat feat;
                        ex.extract(outnames[i].c_str(), feat, ctx.cmd);
                        cache.save(yi, xi, ti, outnames[i], feat);
                    }
                }
            } else {
                // preproc
                ncnn::VkMat in_tile_gpu;
                ncnn::VkMat in_alpha_tile_gpu;
                ctx.func_get_xi_tile(in_yi_gpu, in_tile_gpu, in_alpha_tile_gpu, xi, yi, false);

                // realcugan
                ncnn::Extractor ex = net.create_extractor();
                ex.set_blob_vkallocator(ctx.opt.blob_vkallocator);
                ex.set_workspace_vkallocator(ctx.opt.blob_vkallocator);
                ex.set_staging_vkallocator(ctx.opt.staging_vkallocator);
                ex.input("in0", in_tile_gpu);
                for (size_t i=0 ; i<names.size() ; i++) {
                    ncnn::VkMat feat;
                    cache.load(yi, xi, 0, names[i], feat);
                    ex.input(names[i].c_str(), feat);
                }
                for (size_t i=0 ; i<outnames.size() ; i++) {
                    ncnn::VkMat feat;
                    ex.extract(outnames[i].c_str(), feat, ctx.cmd);
                    cache.save(yi, xi, 0, outnames[i], feat);
                }
            }
            ctx.cmd.submit_and_wait();
            ctx.cmd.reset();
        }
    }

    return 0;
}
int RealCUGAN::process_gpu_se_stage2(GpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, ncnn::Mat& outimage, FeatureCache& cache) const {
    const int w=ctx.w, h=ctx.h;

    for (int yi=0 ; yi<ctx.ytiles; yi++) {
        if (yi > 0) ctx.cmd.reset();
        ncnn::VkMat in_yi_gpu;
        int tile_h;
        ctx.func_get_yi_tiles(inimage, in_yi_gpu, yi, tile_h);

        ncnn::VkMat out_yi_gpu;
        if (use_int8_storage)
            out_yi_gpu.create(w*scale, tile_h*scale, (size_t)ctx.c, ctx.blob_vkallocator);
        else
            out_yi_gpu.create(w*scale, tile_h*scale, ctx.c, (size_t)4u, ctx.blob_vkallocator);

        for (int xi=0 ; xi<ctx.xtiles ; xi++) {
            if (tta_mode) {
                // preproc
                ncnn::VkMat in_tile_gpu[8];
                ncnn::VkMat in_alpha_tile_gpu;
                ctx.func_get_xi_tile_tta(in_yi_gpu, in_tile_gpu, in_alpha_tile_gpu, xi, yi);

                // realcugan
                ncnn::VkMat out_tile_gpu[8];
                for (int ti=0 ; ti<8 ; ti++) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.set_blob_vkallocator(ctx.opt.blob_vkallocator);
                    ex.set_workspace_vkallocator(ctx.opt.blob_vkallocator);
                    ex.set_staging_vkallocator(ctx.opt.staging_vkallocator);
                    ex.input("in0", in_tile_gpu[ti]);
                    for (size_t i=0 ; i<names.size() ; i++) {
                        ncnn::VkMat feat;
                        cache.load(yi, xi, ti, names[i], feat);
                        ex.input(names[i].c_str(), feat);
                    }
                    ex.extract("out0", out_tile_gpu[ti], ctx.cmd);
                }

                ncnn::VkMat out_alpha_tile_gpu;
                ctx.func_upscale_alhpa_tile(in_alpha_tile_gpu, out_alpha_tile_gpu);

                // postproc
                ctx.func_post_proc_tta(in_yi_gpu, out_tile_gpu, out_alpha_tile_gpu, out_yi_gpu, xi, yi);
            } else {
                // preproc
                ncnn::VkMat in_tile_gpu;
                ncnn::VkMat in_alpha_tile_gpu;
                ctx.func_get_xi_tile(in_yi_gpu, in_tile_gpu, in_alpha_tile_gpu, xi, yi);

                // realcugan
                ncnn::VkMat out_tile_gpu;
                ncnn::Extractor ex = net.create_extractor();
                ex.set_blob_vkallocator(ctx.opt.blob_vkallocator);
                ex.set_workspace_vkallocator(ctx.opt.blob_vkallocator);
                ex.set_staging_vkallocator(ctx.opt.staging_vkallocator);
                ex.input("in0", in_tile_gpu);
                for (size_t i=0 ; i<names.size() ; i++) {
                    ncnn::VkMat feat;
                    cache.load(yi, xi, 0, names[i], feat);
                    ex.input(names[i].c_str(), feat);
                }
                ex.extract("out0", out_tile_gpu, ctx.cmd);

                ncnn::VkMat out_alpha_tile_gpu;
                ctx.func_upscale_alhpa_tile(in_alpha_tile_gpu, out_alpha_tile_gpu);

                // postproc
                ctx.func_post_proc(in_yi_gpu, out_tile_gpu, out_alpha_tile_gpu, out_yi_gpu, xi, yi);
            }
            ctx.cmd.submit_and_wait();
            ctx.cmd.reset();
        }

        // download
        ctx.func_download_yi(out_yi_gpu, outimage, yi);
    }

    return 0;
}
template <bool very_rough>
int RealCUGAN::process_gpu_se_sync_gap(GpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, FeatureCache& cache) const {
    constexpr int step = very_rough ? 3 : 1;
    constexpr int detect = very_rough ? 2 : 0;

    std::vector<std::vector<ncnn::VkMat>> feats(names.size());
    for (int yi=0 ; yi+detect<ctx.ytiles ; yi+=step) {
        for (int xi=0 ; xi+detect<ctx.xtiles ; xi+=step) {
            for (size_t i=0 ; i<names.size() ; i++) {
                if (tta_mode) {
                    for (int ti=0 ; ti<8 ; ti++) {
                        ncnn::VkMat feat;
                        cache.load(yi, xi, ti, names[i], feat);
                        feats[i].push_back(feat);
                    }
                } else {
                    ncnn::VkMat feat;
                    cache.load(yi, xi, 0, names[i], feat);
                    feats[i].push_back(feat);
                }
            }
        }
    }

    const int tiles = (ctx.ytiles/step) * (ctx.xtiles/step) * (tta_mode ? 8 : 1);
    const float avg = 1.f/tiles;

    auto& cmd = ctx.cmd;
    auto& opt = ctx.opt;
    // download
    std::vector<std::vector<ncnn::Mat>> feats_cpu(names.size());
    for (size_t i=0 ; i<names.size() ; i++) {
        feats_cpu[i].resize(tiles);
        for (int j=0 ; j<tiles ; j++)
            cmd.record_download(feats[i][j], feats_cpu[i][j], opt);
    }

    cmd.submit_and_wait();
    cmd.reset();

    // global average and upload
    std::vector<ncnn::VkMat> avgfeats(names.size());
    for (size_t i=0 ; i<names.size() ; i++) {
        for (int j=0 ; j<tiles ; j++) {
            if (opt.use_fp16_storage && ncnn::cpu_support_arm_asimdhp() && feats_cpu[i][j].elembits()==16) {
                ncnn::Mat feat_fp32;
                ncnn::cast_float16_to_float32(feats_cpu[i][j], feat_fp32, opt);
                feats_cpu[i][j] = feat_fp32;
            }

            if (opt.use_packing_layout && feats_cpu[i][j].elempack!=1) {
                ncnn::Mat feat_cpu_unpacked;
                ncnn::convert_packing(feats_cpu[i][j], feat_cpu_unpacked, 1, opt);
                feats_cpu[i][j] = feat_cpu_unpacked;
            }
        }

        // handle feats_cpu[i] vector
        
        ncnn::Mat avgfeat;
        avgfeat.create_like(feats_cpu[i][0]);
        avgfeat.fill(0.f);

        const int len = avgfeat.total();
        for (int j=0 ; j<tiles ; j++) {
            const ncnn::Mat f = feats_cpu[i][j];
            for (int k=0 ; k<len ; k++)
                avgfeat[k] += f[k];
        }
        for (int k=0 ; k<len ; k++)
            avgfeat[k] *= avg;

        cmd.record_upload(avgfeat, avgfeats[i], opt);
    }

    cmd.submit_and_wait();
    cmd.reset();


     for (int yi=0 ; yi+detect<ctx.ytiles ; yi+=step) {
        for (int xi=0 ; xi+detect<ctx.xtiles ; xi+=step) {
            for (size_t i=0 ; i<names.size() ; i++) {
                if constexpr (very_rough) {
                    if (tta_mode) {
                        for (int ti=0 ; ti<8 ; ti++)
                            for(int dy=0;dy<3;++dy)for(int dx=0;dx<3;++dx)
                                cache.save(yi+dy, xi+dx, ti, names[i], avgfeats[i]);
                    } else {
                        for(int dy=0;dy<3;++dy)for(int dx=0;dx<3;++dx)
                            cache.save(yi+dy, xi+dx, 0, names[i], avgfeats[i]);
                    }
                } else {
                    if (tta_mode) {
                        for (int ti=0 ; ti<8 ; ti++)
                            cache.save(yi, xi, ti, names[i], avgfeats[i]);
                    } else {
                        cache.save(yi, xi, 0, names[i], avgfeats[i]);
                    }
                }
            }
        }
    }

    return 0;
}

int RealCUGAN::process_cpu_nose(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    const int w=ctx.w, h=ctx.h;

    for (int yi = 0; yi < ctx.ytiles; yi++) {
        for (int xi = 0; xi < ctx.xtiles; xi++) {
            ncnn::Mat in_alpha_tile, out_alpha_tile;
            int tile_w, tile_h;

            // split alpha
            ctx.func_get_alpha_tile(inimage, in_alpha_tile, xi, yi);
            ctx.func_upscale_alhpa_tile(in_alpha_tile, out_alpha_tile);

            if (tta_mode) {
                // preproc
                ncnn::Mat in_tile_padded[8];
                ctx.func_get_padded_tiles_tta(inimage, in_tile_padded, xi, yi, tile_w, tile_h);

                // realcugan
                ncnn::Mat out_tile[8];
                for (int ti = 0; ti < 8; ti++) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input("in0", in_tile_padded[ti]);
                    ex.extract("out0", out_tile[ti]);
                }

                // postproc and merge alpha
                ctx.func_post_proc_tta(in_tile_padded[0], out_tile, out_alpha_tile, outimage, xi, yi);
            } else {
                // crop tile
                ncnn::Mat in_tile_padded;
                ctx.func_get_padded_tile(inimage, in_tile_padded, xi, yi, tile_w, tile_h);

                // realcugan
                ncnn::Mat out_tile;
                ncnn::Extractor ex = net.create_extractor();
                ex.input("in0", in_tile_padded);
                ex.extract("out0", out_tile);

                // postproc and merge alpha
                ctx.func_post_proc(in_tile_padded, out_tile, out_alpha_tile, outimage, xi, yi);
            }
        }
    }

    return 0;
}
int RealCUGAN::process_cpu_se(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    FeatureCache cache;

    std::vector<std::string> in0 = {};
    std::vector<std::string> out0 = {"gap0"};
    process_cpu_se_stage0(ctx, inimage, in0, out0, cache);

    std::vector<std::string> gap0 = {"gap0"};
    process_cpu_se_sync_gap(ctx, gap0, cache);

    std::vector<std::string> in1 = {"gap0"};
    std::vector<std::string> out1 = {"gap1"};
    process_cpu_se_stage0(ctx, inimage, in1, out1, cache);

    std::vector<std::string> gap1 = {"gap1"};
    process_cpu_se_sync_gap(ctx, gap1, cache);

    std::vector<std::string> in2 = {"gap0", "gap1"};
    std::vector<std::string> out2 = {"gap2"};
    process_cpu_se_stage0(ctx, inimage, in2, out2, cache);

    std::vector<std::string> gap2 = {"gap2"};
    process_cpu_se_sync_gap(ctx, gap2, cache);

    std::vector<std::string> in3 = {"gap0", "gap1", "gap2"};
    std::vector<std::string> out3 = {"gap3"};
    process_cpu_se_stage0(ctx, inimage, in3, out3, cache);

    std::vector<std::string> gap3 = {"gap3"};
    process_cpu_se_sync_gap(ctx, gap3, cache);

    std::vector<std::string> in4 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_stage2(ctx, inimage, in4, outimage, cache);

    cache.clear();

    return 0;
}
int RealCUGAN::process_cpu_se_rough(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    FeatureCache cache;

    std::vector<std::string> in0 = {};
    std::vector<std::string> out0 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_stage0(ctx, inimage, in0, out0, cache);

    std::vector<std::string> gap0 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_sync_gap(ctx, gap0, cache);

    std::vector<std::string> in4 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_stage2(ctx, inimage, in4, outimage, cache);

    cache.clear();

    return 0;
}
int RealCUGAN::process_cpu_se_very_rough(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const {
    FeatureCache cache;

    ctx.setTilesize(32);

    std::vector<std::string> in0 = {};
    std::vector<std::string> out0 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_stage0<true>(ctx, inimage, in0, out0, cache);

    std::vector<std::string> gap0 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_sync_gap<true>(ctx, gap0, cache);

    ctx.setTilesize(tilesize);

    std::vector<std::string> in4 = {"gap0", "gap1", "gap2", "gap3"};
    process_cpu_se_stage2(ctx, inimage, in4, outimage, cache);

    cache.clear();

    return 0;
}

template <bool very_rough>
int RealCUGAN::process_cpu_se_stage0(CpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, const std::vector<std::string>& outnames, FeatureCache& cache) const {
    const int w=ctx.w, h=ctx.h;
    constexpr int step = very_rough ? 3 : 1;
    constexpr int detect = very_rough ? 2 : 0;

    for (int yi=0 ; yi+detect<ctx.ytiles ; yi+=step) {
        for (int xi=0 ; xi+detect<ctx.xtiles ; xi+=step) {
            int tile_w, tile_h;

            if (tta_mode) {
                // preproc
                ncnn::Mat in_tile_padded[8];
                ctx.func_get_padded_tiles_tta(inimage, in_tile_padded, xi, yi, tile_w, tile_h);

                // realcugan
                for (int ti=0 ; ti<8 ; ti++) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input("in0", in_tile_padded[ti]);
                    for (size_t i=0 ; i<names.size() ; i++) {
                        ncnn::Mat feat;
                        cache.load(yi, xi, ti, names[i], feat);
                        ex.input(names[i].c_str(), feat);
                    }
                    for (size_t i=0 ; i<outnames.size() ; i++) {
                        ncnn::Mat feat;
                        ex.extract(outnames[i].c_str(), feat);
                        cache.save(yi, xi, ti, outnames[i], feat);
                    }
                }
            } else {
                // preproc
                ncnn::Mat in_tile_padded;
                ctx.func_get_padded_tile(inimage, in_tile_padded, xi, yi, tile_w, tile_h);

                // realcugan
                ncnn::Extractor ex = net.create_extractor();
                ex.input("in0", in_tile_padded);
                for (size_t i=0 ; i<names.size() ; i++) {
                    ncnn::Mat feat;
                    cache.load(yi, xi, 0, names[i], feat);
                    ex.input(names[i].c_str(), feat);
                }
                for (size_t i=0 ; i<outnames.size() ; i++) {
                    ncnn::Mat feat;
                    ex.extract(outnames[i].c_str(), feat);
                    cache.save(yi, xi, 0, outnames[i], feat);
                }
            }
        }
    }

    return 0;
}
int RealCUGAN::process_cpu_se_stage2(CpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, ncnn::Mat& outimage, FeatureCache& cache) const {
    const int w=ctx.w, h=ctx.h;

    for (int yi=0 ; yi<ctx.ytiles ; yi++) {
        for (int xi=0 ; xi<ctx.xtiles ; xi++) {
            ncnn::Mat in_alpha_tile, out_alpha_tile;
            int tile_w, tile_h;
        
            // split alpha
            ctx.func_get_alpha_tile(inimage, in_alpha_tile, xi, yi);
            ctx.func_upscale_alhpa_tile(in_alpha_tile, out_alpha_tile);

            if (tta_mode) {
                // preproc
                ncnn::Mat in_tile_padded[8];
                ctx.func_get_padded_tiles_tta(inimage, in_tile_padded, xi, yi, tile_w, tile_h);

                // realcugan
                ncnn::Mat out_tile[8];
                for (int ti=0 ; ti<8 ; ti++) {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input("in0", in_tile_padded[ti]);
                    for (size_t i=0 ; i<names.size() ; i++) {
                        ncnn::Mat feat;
                        cache.load(yi, xi, ti, names[i], feat);
                        ex.input(names[i].c_str(), feat);
                    }
                    ex.extract("out0", out_tile[ti]);
                }

                // postproc and merge alpha
                ctx.func_post_proc_tta(in_tile_padded[0], out_tile, out_alpha_tile, outimage, xi, yi);
            } else {
                // split alpha and preproc
                ncnn::Mat in_tile_padded;
                ctx.func_get_padded_tile(inimage, in_tile_padded, xi, yi, tile_w, tile_h);

                // realcugan
                ncnn::Mat out_tile;

                ncnn::Extractor ex = net.create_extractor();
                ex.input("in0", in_tile_padded);
                for (size_t i=0 ; i<names.size() ; i++) {
                    ncnn::Mat feat;
                    cache.load(yi, xi, 0, names[i], feat);
                    ex.input(names[i].c_str(), feat);
                }
                ex.extract("out0", out_tile);

                // postproc and merge alpha
                ctx.func_post_proc(in_tile_padded, out_tile, out_alpha_tile, outimage, xi, yi);
            }
        }
    }

    return 0;
}
template <bool very_rough>
int RealCUGAN::process_cpu_se_sync_gap(CpuContext& ctx, const std::vector<std::string>& names, FeatureCache& cache) const {
    constexpr int step = very_rough ? 3 : 1;
    constexpr int detect = very_rough ? 2 : 0;
    
    std::vector<std::vector<ncnn::Mat>> feats(names.size());
    for (int yi=0 ; yi+detect<ctx.ytiles ; yi+=step) {
        for (int xi=0 ; xi+detect<ctx.xtiles ; xi+=step) {
            for (size_t i=0 ; i<names.size() ; i++) {
                if (tta_mode) {
                    for (int ti=0 ; ti<8 ; ti++) {
                        ncnn::Mat feat;
                        cache.load(yi, xi, ti, names[i], feat);
                        feats[i].push_back(feat);
                    }
                } else {
                    ncnn::Mat feat;
                    cache.load(yi, xi, 0, names[i], feat);
                    feats[i].push_back(feat);
                }
            }
        }
    }

    const int tiles = (ctx.ytiles/step) * (ctx.xtiles/step) * (tta_mode ? 8 : 1);
    const float avg = 1.f/tiles;
    // global average
    std::vector<ncnn::Mat> avgfeats(names.size());
    for (size_t i=0 ; i<names.size() ; i++) {
        // handle feats[i] vector
        ncnn::Mat& avgfeat = avgfeats[i];
        avgfeat.create_like(feats[i][0]);
        avgfeat.fill(0.f);

        const int len = avgfeat.total();
        for (int j=0 ; j<tiles ; j++) {
            const ncnn::Mat& f = feats[i][j];
            for (int k=0 ; k<len ; k++)
                avgfeat[k] += f[k];
        }
        for (int k=0 ; k<len ; k++)
            avgfeat[k] *= avg;
    }

    for (int yi=0 ; yi+detect<ctx.ytiles ; yi+=step) {
        for (int xi=0 ; xi+detect<ctx.xtiles ; xi+=step) {
            for (size_t i=0 ; i<names.size() ; i++) {
                if constexpr (very_rough) {
                    if (tta_mode) {
                        for (int ti=0 ; ti<8 ; ti++)
                            for(int dy=0;dy<3;++dy)for(int dx=0;dx<3;++dx)
                                cache.save(yi+dy, xi+dx, ti, names[i], avgfeats[i]);
                    } else {
                        for(int dy=0;dy<3;++dy)for(int dx=0;dx<3;++dx)
                            cache.save(yi+dy, xi+dx, 0, names[i], avgfeats[i]);
                    }
                } else {
                    if (tta_mode) {
                        for (int ti=0 ; ti<8 ; ti++)
                            cache.save(yi, xi, ti, names[i], avgfeats[i]);
                    } else {
                        cache.save(yi, xi, 0, names[i], avgfeats[i]);
                    }
                }
                
            }
        }
    }
    return 0;
}
