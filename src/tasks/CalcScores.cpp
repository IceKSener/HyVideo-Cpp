#include "Task.hpp"

#include <fstream>
#include <array>

#include "utils/FileStr.hpp"
#include "utils/Logger.hpp"
#include "utils/Interval.hpp"
#include "data/Score.hpp"
#include "GlobalConfig.hpp"
#include "FrameGetter/VideoFrameReader.hpp"
#include "FrameConvert.hpp"
#include "utils/Clocker.hpp"

using namespace std;

constexpr static bool isDirectFormat(int fmt, AVColorRange range, bool testRange=false) {
    switch (fmt) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_YUV410P:
    case AV_PIX_FMT_YUV411P:
        return testRange ? (range==AVCOL_RANGE_JPEG) : true;
    case AV_PIX_FMT_YUVJ420P:
    case AV_PIX_FMT_YUVJ422P:
    case AV_PIX_FMT_YUVJ444P:
    case AV_PIX_FMT_YUVJ440P:
    case AV_PIX_FMT_YUVJ411P:
    case AV_PIX_FMT_GRAY8:
        return true;
    default:
        return false;
    }
}
constexpr static double RangeScale = 255/219.0;
constexpr static double RangeScale2 = (255*255)/(219*219.0);

class ScoreCalcer {
public:
    virtual double init(HvFrame &f) = 0;
    virtual double calcNext(HvFrame &f) = 0;
    virtual ~ScoreCalcer(){}
};
// MSE计算
class MSECalcer: public ScoreCalcer {
    HvFrame f0;
    bool direct = true;
    int w=0, h=0;
    double n;
public:
    double init(HvFrame &f) override{
        f0 = f;
        w = f0.fr->width;
        h = f0.fr->height;
        n = w*h;
        direct = isDirectFormat(f.fr->format, f.fr->color_range, true);
        return 0;
    }
    double calcNext(HvFrame &f) override{
        uint64_t mse = 0;
        AVFrame *fa=f0.fr, *fb=f.fr;
        #pragma omp parallel for reduction(+:mse)
        for (int i=0; i<h ; ++i) {
            uint8_t* p1 = fa->data[0] + i*fa->linesize[0];
            uint8_t* p2 = fb->data[0] + i*fb->linesize[0];
            int t;
            for (int j=0 ; j<w ; ++j) {
                t = p1[j]-p2[j];
                mse += t*t;
            }
        }
        f0 = f;
        return direct ? (mse/n) : (RangeScale2*mse/n);
    }
};

//SSIM计算
class SSIMCalcer: public ScoreCalcer {
    HvFrame f0;
    unique_ptr<float[]> f_mx, f_my, f_mx2, f_my2, f_mxy, f_mid, f_rawx, f_rawy;
    bool direct = true;
    int w=0, h=0, n=1;
    template<size_t size>
    static auto MakeHalf1DKernel(){ // 创建半高斯核
        array<float,(size+1)/2> kernel{};
        float r=(size-1)/2.0, k, sum=0;
        for (int i=0 ; i<size ; ++i) {
            k = exp(-(i-r)*(i-r)/4.5);
            if (i < kernel.size())
                kernel[kernel.size()-i-1] = k;
            sum += k;
        }
        for (auto& k: kernel)
            k /= sum;
        return kernel;
    };
    constexpr static int reflectIndex(int i, int size){
        while (i<0 || i>=size) {
            if (i<0) i = -i;
            if (i>=size) i = 2*size-2-i;
        }
        return i;
    }
    template<typename type>
    class MemView {
        type* base;
        const int linesize;
    public:
        explicit MemView(type* base, int linesize): base(base),linesize(linesize){}
        inline type* getRow(int row)const { return base+row*linesize; }
    };
    static inline MemView<uint8_t> getView(HvFrame& f){
        return MemView<uint8_t>(f.fr->data[0], f.fr->linesize[0]);
    }
    inline MemView<float> getView(unique_ptr<float[]>& f){
        return MemView<float>(f.get(), w);
    }
    constexpr static int KernelSize = 11;
    constexpr static int HalfSize = (KernelSize+1)/2;
    template<typename type>
    void gaussBlur(const MemView<type>& f_in, float* f_out){
        static const auto gaussHalfKernel = MakeHalf1DKernel<KernelSize>();
        #pragma omp parallel for
        for (int i=0 ; i<h ; ++i) {
            type *p = f_in.getRow(i);
            float *mid = f_mid.get() + w*i;
            if (w >= KernelSize-1) {
                int j = 0;
                // 左边缘部分
                for (; j<HalfSize-1 ; ++j) {
                    float& r = mid[j];
                    r = p[j] * gaussHalfKernel[0];
                    for (int k=1 ; k<HalfSize ; ++k)
                        r += p[j+k]*gaussHalfKernel[k] + p[abs(j-k)]*gaussHalfKernel[k];
                }
                // 中间部分
                for (; j<=w-HalfSize ; ++j) {
                    float& r = mid[j];
                    r = p[j]*gaussHalfKernel[0];
                    for (int k=1 ; k<HalfSize ; ++k)
                        r += (p[j-k]+p[j+k]) * gaussHalfKernel[k];
                }
                // 右边缘部分
                for (; j<w ; ++j) {
                    float& r = mid[j];
                    r = p[j] * gaussHalfKernel[0];
                    for (int k=1 ; k<HalfSize ; ++k)
                        r += (p[j-k]+p[reflectIndex(j+k,w)]) * gaussHalfKernel[k];
                }
            } else {
                for (int j=0 ; j<w ; ++j) {
                    float& r = mid[j];
                    r = p[j] * gaussHalfKernel[0];
                    for (int k=1 ; k<HalfSize ; ++k)
                        r += (p[reflectIndex(j-k,w)]+p[reflectIndex(j+k,w)]) * gaussHalfKernel[k];
                }
            }
        }
        // 纵向模糊
        #pragma omp parallel for
        for (int i=0 ; i<h ; ++i) {
            float* outRow = f_out + i*w;
            float* midRow = f_mid.get() + i*w;
            {
                float g0 = gaussHalfKernel[0];
                for (int j=0 ; j<w ; ++j)
                    outRow[j] = midRow[j]*g0;
            }

            for (int k=1 ; k<HalfSize ; ++k) {
                float* midA = f_mid.get() + reflectIndex(i-k, h)*w;
                float* midB = f_mid.get() + reflectIndex(i+k, h)*w;
                float gk = gaussHalfKernel[k];
                for (int j=0 ; j<w ; ++j)
                    outRow[j] += (midA[j]+midB[j])*gk;
            }
        }
    }
public:
    double init(HvFrame& f) override{
        w = f.fr->width;
        h = f.fr->height;
        n = w*h;
        direct = isDirectFormat(f.fr->format, f.fr->color_range, true);
        
        f_mx.reset(new float[w*h]);
        f_my.reset(new float[w*h]);
        f_mx2.reset(new float[w*h]);
        f_my2.reset(new float[w*h]);
        f_mxy.reset(new float[w*h]);
        f_mid.reset(new float[w*h]);

        auto inView = getView(f);
        auto xxView = getView(f_mx2);
        if (direct) {
            f0 = f;
            #pragma omp parallel for
            for (int i=0 ; i<h ; ++i) {
                auto x = inView.getRow(i);
                auto xx = xxView.getRow(i);
                for (int j=0 ; j<w ; ++j)
                    xx[j] = x[j]*x[j];
            }
            gaussBlur(inView, f_mx.get());
        } else {
            f_rawx.reset(new float[w*h]);
            f_rawy.reset(new float[w*h]);
            auto rawView = getView(f_rawx);
            #pragma omp parallel for
            for (int i=0 ; i<h ; ++i) {
                auto in = inView.getRow(i);
                auto x = rawView.getRow(i);
                auto xx = xxView.getRow(i);
                for (int j=0 ; j<w ; ++j) {
                    x[j] = (in[j]-16)*RangeScale;
                    xx[j] = x[j]*x[j];
                }
            }
            gaussBlur(rawView, f_mx.get());
        }
        gaussBlur(xxView, f_mx2.get());
            
        return 1;
    }
    double calcNext(HvFrame& f) override{
        constexpr double C1 = 6.5025;
        constexpr double C2 = 58.5225;

        auto inView = getView(f);
        if (direct) {
            auto xView = getView(f0);
            auto yyView = getView(f_my2);
            auto xyView = getView(f_mxy);
            #pragma omp parallel for
            for (int i=0 ; i<h ; ++i) {
                auto y = inView.getRow(i);
                auto x = xView.getRow(i);
                auto yy = yyView.getRow(i);
                auto xy = xyView.getRow(i);
                for (int j=0 ; j<w ; ++j) {
                    yy[j] = y[j]*y[j];
                    xy[j] = y[j]*x[j];
                }
            };
            gaussBlur(inView, f_my.get());
            gaussBlur(yyView, f_my2.get());
            gaussBlur(xyView, f_mxy.get());
            f0 = f;
        } else {
            auto xView = getView(f_rawx);
            auto yView = getView(f_rawy);
            auto yyView = getView(f_my2);
            auto xyView = getView(f_mxy);
            #pragma omp parallel for
            for (int i=0 ; i<h ; ++i) {
                auto in = inView.getRow(i);
                auto x = xView.getRow(i);
                auto y = yView.getRow(i);
                auto yy = yyView.getRow(i);
                auto xy = xyView.getRow(i);
                for (int j=0 ; j<w ; ++j) {
                    y[j] = (in[j]-16)*RangeScale;
                    yy[j] = y[j]*y[j];
                    xy[j] = y[j]*x[j];
                }
            };
            gaussBlur(yView, f_my.get());
            gaussBlur(yyView, f_my2.get());
            gaussBlur(xyView, f_mxy.get());
            f_rawy.swap(f_rawx);
        }
        
        double mssim = 0;
        float *mx = f_mx.get(),
            *my = f_my.get(),
            *mx2 = f_mx2.get(),
            *my2 = f_my2.get(),
            *mxy = f_mxy.get();

        #pragma omp parallel for reduction(+:mssim)
        for (int i=0 ; i<n ; ++i) {
            double mx_mx = mx[i]*mx[i];
            double my_my = my[i]*my[i];
            double var_x = mx2[i] - mx_mx;
            double var_y = my2[i] - my_my;
            double cov_xy = mxy[i] - mx[i]*my[i];
            double num = (2*mx[i]*my[i]+C1)*(2*cov_xy+C2);
            double den = (mx_mx+my_my+C1)*(var_x+var_y+C2);
            mssim += num/den;
        }
        f_mx.swap(f_my);
        f_mx2.swap(f_my2);
        return mssim/n;
    }
};

// 分块直方图相似度计算
class BHisCalcer: public ScoreCalcer {
    constexpr static int BlockSize = 16;
    constexpr static int BinSizeLog = 4;
    constexpr static int BinNum = 1<<(8-BinSizeLog);
    int w=0, h=0;
    int wBlocks=0, hBlocks=0;
    unique_ptr<float[][BinNum]> lastVec, vec;
    void calcVecs(HvFrame& f, float output[][BinNum]) {
        #pragma omp parallel for
        for (int iBlock=0 ; iBlock<hBlocks ; ++iBlock) {
            array<uint8_t*, BlockSize> rows;
            int hBlockSize = min(BlockSize, h-iBlock*BlockSize);
            {
                int& linesize = f.fr->linesize[0];
                uint8_t* lineStart = f.fr->data[0] + iBlock*BlockSize*linesize;
                for (int i=0 ; i<hBlockSize ; ++i)
                    rows[i] = lineStart + i*linesize;
            }
            int wBlockSize;
            array<int,BinNum> count{};
            for (int jBlock=0 ; jBlock<wBlocks ; ++jBlock) {
                wBlockSize = min(BlockSize, w-jBlock*BlockSize);
                count.fill(0);
                for (int i=0 ; i<hBlockSize ; ++i) {
                    auto &row = rows[i];
                    for (int j=0 ; j<wBlockSize ; ++j)
                        ++count[*(row++)>>BinSizeLog];
                }
                auto& outVec = output[iBlock*wBlocks+jBlock];
                const float windowSize = wBlockSize*hBlockSize;
                for (int i=0 ; i<BinNum ; ++i)
                    outVec[i] = count[i]/windowSize;
            }
        }
    }
public:
    double init(HvFrame& f) override {
        w = f.fr->width;
        h = f.fr->height;
        wBlocks = (w-1)/BlockSize+1;
        hBlocks = (h-1)/BlockSize+1;
        lastVec.reset(new float[wBlocks*hBlocks][BinNum]);
        vec.reset(new float[wBlocks*hBlocks][BinNum]);
        calcVecs(f, lastVec.get());
        return 0;
    }

    double calcNext(HvFrame& f) override {
        double score = 0;
        constexpr double epsilon = 1e-5;
        int n = wBlocks * hBlocks;
        calcVecs(f, vec.get());

        for (int i=0 ; i<n ; ++i) {
            double num, d=0;
            auto& vec1 = lastVec.get()[i];
            auto& vec2 = vec.get()[i];
            for (int j=0 ; j<BinNum ; ++j) {
                num = vec1[j]-vec2[j];
                num *= num;
                d += num/(vec1[j]+vec2[j]+epsilon);
            }
            score += d;
        }
        lastVec.swap(vec);
        return score/(2*n);
    }
};

static void writeScoreToFile(const string& path, const Score& score, bool& coverAllow) {
    if (filesystem::is_regular_file(path) && !coverAllow) {
        AvLog("\"%s\"已存在，是否覆盖[y/a(全部覆盖)/n]:",path.c_str());
        fflush(stdin);
        switch(tolower(getchar())){
            case 'a': coverAllow=true;
            case 'y': break;
            case 'n':
            default: return;;
        }
    }
    ofstream of(path, ios::binary);
    int datalen = score.Dump();
    char* data=new char[datalen];
    score.Dump((uint8_t*)data);
    of.write(data, datalen);
    delete[] data;
}

template <bool verbose>
static Score CalcScore(InputVideo& vd, ScoreType type, vector<int64_t>* timestamps=nullptr) {
    unique_ptr<ScoreCalcer> calcer;
    switch (type) {
    case ScoreType::MSE: calcer = make_unique<MSECalcer>();
        break;
    case ScoreType::SSIM: calcer = make_unique<SSIMCalcer>();
        break;
    case ScoreType::BHis: calcer = make_unique<BHisCalcer>();
        break;
    default:
        ThrowErr("不支持的指数类型");
    }
    VideoFrameReader vfr(vd);
    HvFrame fr;
    vector <double> scoreValues;
    scoreValues.reserve(max(vd.getInfo().num_frames, 2));
    if (!vfr.nextFrame(fr)) ThrowErr("无法读取视频帧");
    if constexpr (verbose) {
        timestamps->reserve(max(vd.getInfo().num_frames, 2));
        timestamps->emplace_back(fr.fr->pts);
    }
    Interval progress([&]{
        double pg = fr.fr->pts*av_q2d(vd.getVS()->time_base);
        pg /= vd.getVS()->duration*av_q2d(vd.getVS()->time_base);
        auto& t = Score::typestr.at(type);
        AvLog("[%4.1lf%%](%s) 已计算%5" PRIu64 "帧\n", max(0.,pg)*100, t.c_str(), scoreValues.size());
    } ,chrono::milliseconds(2000));
    if (isDirectFormat(fr.fr->format, fr.fr->color_range)) {
        clocker.start(2);
        scoreValues.push_back(calcer->init(fr));
        clocker.end(2);
        while (vfr.nextFrame(fr) && !GlobalConfig.interrupted) {
            if constexpr (verbose) timestamps->emplace_back(fr.fr->pts);
            clocker.start(2);
            scoreValues.push_back(calcer->calcNext(fr));
            clocker.end(2);
        }
    } else {
        FrameConvert converter(fr.fr->width, fr.fr->height, AV_PIX_FMT_GRAY8);
        HvFrame fr_gray, fr_gray2;
        converter.convert(fr, fr_gray);
        clocker.start(2);
        scoreValues.push_back(calcer->init(fr_gray));
        clocker.end(2);
        while (vfr.nextFrame(fr) && !GlobalConfig.interrupted){
            if constexpr (verbose) timestamps->emplace_back(fr.fr->pts);
            fr_gray2.swap(fr_gray);
            converter.convert(fr, fr_gray);
            clocker.start(2);
            scoreValues.push_back(calcer->calcNext(fr_gray));
            clocker.end(2);
        }
    }
    progress.pause();
    return Score(move(scoreValues), type);
}

bool Task::_taskCalcScores(){
    string typeStr = tolower(getStr("type", "mse"));
    ScoreType type;
    bool coverAll = false;
    if (typeStr=="mse") type = ScoreType::MSE;
    else if (typeStr=="ssim") type = ScoreType::SSIM;
    else if (typeStr=="bhis") type = ScoreType::BHis;
    else ThrowErr("未知指数类型");

    if (args["s"].has_value() && !args["static"].has_value())
        args["static"] = move(args["s"]);
    if (args["c"].has_value() && !args["cut"].has_value())
        args["cut"] = move(args["c"]);
    bool hasStatic = args["static"].has_value();
    bool hasCut = args["cut"].has_value();
    const double STATIC = getReal("static");
    const double CUT = getReal("cut");
    bool verbose = args["verbose"].has_value() || args["v"].has_value();

    AvLog("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n");
    AvLog("Task: Calc\n");
    if(hasStatic) AvLog("static:%lf\n", STATIC);
    if(hasCut) AvLog("cut:   %lf\n", CUT);
    AvLog("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n");

    while (!inputs.empty() && !GlobalConfig.interrupted) {
        InputVideo vd = move(inputs.front());
        inputs.pop_front();
        
        vd.print();
        vector<int64_t> timestamps;
        Score score = verbose ? CalcScore<true>(vd, type, &timestamps) : CalcScore<false>(vd, type);
        score.setFPS(av_q2d(vd.getInfo().fps));
        if (hasStatic) score.setStatic(STATIC);
        if (hasCut) score.setCut(CUT);
        if (verbose) {
            const auto timebase = vd.getVS()->time_base;
            vector<int> static_fr;
            auto proc = score.CalcProcess();
            for (int i=0 ; i<proc.size() ; ++i) {
                if (proc[i] == 0) continue;
                if (proc[i] < 0) {
                    static_fr.emplace_back(i);
                    continue;
                }
                string time = getTimeStr(timestamps[i], timebase);
                AvLog("转场帧[%5d](%s)\n", i, time.c_str());
            }
            for (int i: static_fr) {
                string time = getTimeStr(timestamps[i], timebase);
                AvLog("静帧[%5d](%s)\n", i, time.c_str());
            }
        }
        writeScoreToFile(vd.getPath()+".scob", score, coverAll);
    }
    return true;
}