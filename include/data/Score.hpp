#ifndef SCORE_HPP
#define SCORE_HPP 1

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <optional>

enum ScoreType{
    MSE,SSIM,BHis
};
class Score{
private:
    inline static const union {
        uint8_t c[4];
        uint32_t i;
    }MAGIC={(uint8_t)~'S','C','O','B'};
public:
    inline static const std::unordered_map<ScoreType,std::string> typestr={{MSE,"mse"},{SSIM,"ssim"},{BHis,"bhis"}};
    std::vector<double> scores;
    ScoreType type;
    double fps=0;
    std::optional<double> Static,Cut;
    Score(const std::vector<double>& scores, ScoreType type=MSE): scores(scores), type(type) {}
    // 从二进制文件读取数据
    static Score LoadScob(const std::string& path);
    Score& setFPS(double fps){ this->fps=fps;return *this; }
    Score& setStatic(double value){ Static=value;return *this; }
    Score& setCut(double value){ Cut=value;return *this; }
    // 根据阈值计算每帧的处理方法
    std::vector<int8_t> CalcProcess() const;
    // 将数据导出到内存，返回数据大小
    int Dump(uint8_t* output=nullptr) const;
};

#endif //SCORE_HPP