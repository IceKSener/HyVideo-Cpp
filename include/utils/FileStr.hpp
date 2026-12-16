#ifndef FILESTR_HPP
#define FILESTR_HPP 1

#include <string>
#include <vector>
#include <filesystem>

extern "C" {
    #include "libavutil/rational.h"
}

// 将字符串转为小写
std::string tolower(std::string str);
// 无视大小写比较字符串
bool striequal(const std::string& str1, const std::string& str2, size_t len=SIZE_MAX);
// 将字符串分割
std::vector<std::string> strsplit(const std::string& str, const std::string& c);
// 根据配置名找到配置文件路径
bool findConf(std::filesystem::path& out, const std::string& name,const std::filesystem::path& dir);
// 根据double转时间字符串
std::string getTimeStr(double time, bool simple=false);
// 根据pts、timebase计算时间字符串
std::string getTimeStr(int64_t pts, const AVRational& timebase, bool simple=false);
#ifdef WIN32
// 将本地编码字符串转为UTF-8字符串
std::string LocaltoUTF8(const std::string& str);
// 将UTF-8字符串转为本地编码字符串
std::string UTF8toLocal(const std::string& str);
#endif // WIN32

#endif // FILESTR_HPP