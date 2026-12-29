// realcugan implemented with ncnn library

#ifndef REALCUGAN_H
#define REALCUGAN_H

#include <string>

// ncnn
#include "net.h"
#include "gpu.h"
#include "layer.h"

class FeatureCache;
class RealCUGAN
{
public:
    RealCUGAN(int gpuid, bool tta_mode = false, int num_threads = 1, bool use_int8_storage=true);
    ~RealCUGAN();

#if _WIN32
    int load(const std::wstring& parampath, const std::wstring& modelpath);
#else
    int load(const std::string& parampath, const std::string& modelpath);
#endif

    ncnn::Mat process(const ncnn::Mat& inimage, ncnn::Mat& outimage) const;

    int process_cpu(const ncnn::Mat& inimage, ncnn::Mat& outimage, int syncgap) const;

    int process_gpu(const ncnn::Mat& inimage, ncnn::Mat& outimage, int syncgap) const;

protected:
    struct GpuContext;
    struct CpuContext;

    int process_gpu_nose(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_gpu_se(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_gpu_se_rough(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_gpu_se_very_rough(GpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    
    template <bool very_rough=false>
    int process_gpu_se_stage0(GpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, const std::vector<std::string>& outnames, FeatureCache& cache) const;
    int process_gpu_se_stage2(GpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, ncnn::Mat& outimage, FeatureCache& cache) const;
    template <bool very_rough=false>
    int process_gpu_se_sync_gap(GpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, FeatureCache& cache) const;

    int process_cpu_nose(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_cpu_se(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_cpu_se_rough(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;
    int process_cpu_se_very_rough(CpuContext& ctx, const ncnn::Mat& inimage, ncnn::Mat& outimage) const;

    template <bool very_rough=false>
    int process_cpu_se_stage0(CpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, const std::vector<std::string>& outnames, FeatureCache& cache) const;
    int process_cpu_se_stage2(CpuContext& ctx, const ncnn::Mat& inimage, const std::vector<std::string>& names, ncnn::Mat& outimage, FeatureCache& cache) const;
    template <bool very_rough=false>
    int process_cpu_se_sync_gap(CpuContext& ctx, const std::vector<std::string>& names, FeatureCache& cache) const;

public:
    // realcugan parameters
    int noise;
    int scale;
    int tilesize;
    int prepadding;
    int syncgap;

private:
    ncnn::VulkanDevice* vkdev;
    ncnn::Net net;
    ncnn::Pipeline* realcugan_preproc;
    ncnn::Pipeline* realcugan_postproc;
    ncnn::Pipeline* realcugan_4x_postproc;
    ncnn::Layer* bicubic_2x;
    ncnn::Layer* bicubic_3x;
    ncnn::Layer* bicubic_4x;
    bool tta_mode;
    bool use_int8_storage;
};

#endif // REALCUGAN_H
