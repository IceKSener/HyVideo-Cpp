#include "Task.hpp"

#include <fstream>

#include "utils/FileStr.hpp"
#include "utils/Logger.hpp"
#include "utils/Interval.hpp"
#include "GlobalConfig.hpp"
#include "FrameGetter/VideoFrameReader.hpp"
#include "FrameConvert.hpp"
#include "utils/Clocker.hpp"
#include "utils/ScoreCalcer.hpp"
#include "utils/Keyboard.hpp"

using namespace std;
static bool coverAll = false;
static void writeScoreToFile(const string& path, const Score& score) {
    if (filesystem::is_regular_file(path) && !coverAll) {
        AvLog("\"%s\"已存在，是否覆盖?\n[y(本次覆盖) / a(全部覆盖) / n(本次取消)]", path.c_str());
        clearInputs();
        while (!GlobalConfig.interrupted) {
            char ch = tolower(waitNextKey());
            if (ch == 'a') {
                coverAll = true;
                break;
            } else if(ch == 'y') {
                break;
            } else if(ch == 'n'){
                return;
            }
            if (GlobalConfig.interrupted) return;
        }
        AvLog("\n");
    }
    AvLog("写入文件:%s\n", path.c_str());
    ofstream of(path, ios::binary);
    int datalen = score.Dump();
    char* data=new char[datalen];
    score.Dump((uint8_t*)data);
    of.write(data, datalen);
    delete[] data;
}

template <bool verbose>
static Score CalcScore(InputVideo& vd, ScoreType type, vector<int64_t>* timestamps=nullptr) {
    unique_ptr<ScoreCalcer> calcer = ScoreCalcer::fromType(type);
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
        
        if (verbose)
            vd.print();
        else
            AvLog("File: %s\n", vd.getPath().c_str());
        vector<int64_t> timestamps;
        Score score = verbose ? CalcScore<true>(vd, type, &timestamps) : CalcScore<false>(vd, type);
        score.setFPS(av_q2d(vd.getInfo().fps));
        if (hasStatic) score.setStatic(STATIC);
        if (hasCut) score.setCut(CUT);
        if (verbose) {
            const auto& timebase = vd.getVS()->time_base;
            auto proc = score.CalcProcess();
            vector<int> cut_index, static_index;
            for (int i=0 ; i<proc.size() ; ++i) {
                if (proc[i] == 0) continue;
                else if (proc[i]>0) cut_index.emplace_back(i);
                else static_index.emplace_back(i);
            }
            if (!cut_index.empty()) {
                for (int i: cut_index)
                    AvLog("转场帧[%5d](%s)\n", i, getTimeStr(timestamps[i], timebase).c_str());
                AvLog("\n");
            }
            if (!static_index.empty()) {
                for (int i: static_index)
                    AvLog("静帧[%5d](%s)\n", i, getTimeStr(timestamps[i], timebase).c_str());
                AvLog("\n");
            }
        }
        writeScoreToFile(vd.getPath()+".scob", score);
    }
    return true;
}