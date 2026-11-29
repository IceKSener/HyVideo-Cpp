#include "Task.hpp"

#include <fstream>

#include "utils/FileStr.hpp"
#include "utils/Logger.hpp"
#include "data/Score.hpp"
#include "GlobalConfig.hpp"
#include "FrameGetter/VideoFrameReader.hpp"
#include "FrameConvert.hpp"

using namespace std;


class ScoreCalcer {
    public:
    virtual double init(HvFrame &f) = 0;
    virtual double calcNext(HvFrame &f) = 0;
    virtual ~ScoreCalcer(){}
};
//MSE计算
class MSECalcer: public ScoreCalcer {
    HvFrame f0;
    int w=0, h=0;
    public:
    double init(HvFrame &f) override{
        f0 = f;
        w = f0.fr->width;
        h = f0.fr->height;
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
        return (double)mse / (w*h);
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

constexpr static bool isDirectFormat(int fmt) {
    switch (fmt) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_YUV410P:
    case AV_PIX_FMT_YUV411P:
    case AV_PIX_FMT_GRAY8:
        return true;
    default:
        return false;
    }
}

static Score CalcScore(InputVideo& vd, ScoreType type) {
    unique_ptr<ScoreCalcer> calcer;
    switch (type) {
    case ScoreType::MSE: calcer = make_unique<MSECalcer>();
        break;
    // case ScoreType::SSIM: calcer = make_unique<SSIMCalcer>();
    //     break;
    default:
        ThrowErr("不支持的指数类型");
    }
    VideoFrameReader vfr(vd);
    HvFrame fr;
    vector <double> scoreValues;
    scoreValues.reserve(max(vd.getInfo().num_frames, 2));
    if (!vfr.nextFrame(fr)) ThrowErr("无法读取视频帧");
    if (isDirectFormat(vd.getInfo().pix_fmt)) {
        scoreValues.push_back(calcer->init(fr));
        while (vfr.nextFrame(fr) && !GlobalConfig.interrupted)
            scoreValues.push_back(calcer->calcNext(fr));
    } else {
        FrameConvert converter(fr.fr->width, fr.fr->height, AV_PIX_FMT_GRAY8);
        HvFrame fr_gray;
        converter.convert(fr, fr_gray);
        scoreValues.push_back(calcer->init(fr_gray));
        while (vfr.nextFrame(fr) && !GlobalConfig.interrupted){
            converter.convert(fr, fr_gray);
            scoreValues.push_back(calcer->calcNext(fr_gray));
        }
    }
    return Score(move(scoreValues), type);
}

bool Task::_taskCalcScores(){
    string typeStr = tolower(args["type"].value_or("mse"));
    ScoreType type;
    bool coverAll = false;
    if (typeStr=="mse") type = ScoreType::MSE;
    else ThrowErr("未知指数类型");

    bool hasStatic = args["static"].has_value();
    bool hasCut = args["cut"].has_value();
    const double STATIC = hasStatic ? getReal("static") : 0;
    const double CUT = hasCut ? getReal("cut") : 0;

    AvLog("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n");
    AvLog("Task: Calc\n");
    if(hasStatic) AvLog("static:%lf\n", STATIC);
    if(hasCut) AvLog("cut:   %lf\n", CUT);
    AvLog("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n");

    while (!inputs.empty() && !GlobalConfig.interrupted) {
        InputVideo vd = move(inputs.front());
        inputs.pop_front();
        
        vd.print();
        Score score = CalcScore(vd, type);
        score.setFPS(av_q2d(vd.getInfo().fps));
        if (hasStatic) score.setStatic(STATIC);
        if (hasCut) score.setCut(CUT);
        writeScoreToFile(vd.getPath()+".scob", score, coverAll);
    }
    return true;
}