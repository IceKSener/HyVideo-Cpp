#ifndef SCORECALCER_HPP
#define SCORECALCER_HPP

#include <memory>

#include "data/HvFrame.hpp"
#include "data/Score.hpp"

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

class ScoreCalcer {
public:
    virtual double init(HvFrame &f) = 0;
    virtual double calcNext(HvFrame &f) = 0;
    virtual ~ScoreCalcer(){}
    static std::unique_ptr<ScoreCalcer> fromType(ScoreType type);
};

#endif // SCORECALCER_HPP