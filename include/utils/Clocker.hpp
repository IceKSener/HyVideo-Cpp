#ifndef CLOCKER_HPP
#define CLOCKER_HPP

#ifdef ENABLE_CLOCKER
#include <chrono>
#include <string>

namespace hv::clocker{
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
static inline PROCESS_MEMORY_COUNTERS _m;
static inline const HANDLE h = GetCurrentProcess();
#endif

using namespace ::std;
using namespace chrono;
// 高精度计时器

class Clocker{
public:
    // 启动index编号计时(0-99)
    inline void start(int index) {
        #ifdef _WIN32
        GetProcessMemoryInfo(h, &_m, sizeof(_m));
        memFaultStart[index] = _m.PageFaultCount;
        #endif
        start_time[index] = steady_clock::now();
        used[index] = true;
    }
    // 结束一次计时并累加总用时，并记录最后结束时间
    inline void end(int index) {
        if (!used[index]) return;
        #ifdef _WIN32
        GetProcessMemoryInfo(h, &_m, sizeof(_m));
        memFault[index] += _m.PageFaultCount-memFaultStart[index];
        #endif
        auto now_steady = steady_clock::now();
        auto now_system = system_clock::now();
        use_times[index] += duration_cast<nanoseconds>(now_steady-start_time[index]);
        last_end_system[index] = now_system;
    }
    
    #define __CLKINFO(i,m,c) static bool _clkinfo_str_##c = clocker.info(i,m)
    #define _CLKINFO(i,m,c) __CLKINFO(i,m,c)
    #define CLKINFO(i,m) _CLKINFO(i,m,__COUNTER__)
    inline bool info(int index, const char* detail) {
        auto& inner = this->detail[index];
        int len = strlen(detail);
        if (inner) {
            delete[] inner;
            inner = new char[len+1];
            strcpy(inner, detail);
            return false;
        } else {
            inner = new char[len+1];
            strcpy(inner, detail);
            return true;
        }
    }
    // 结束后打印所有计时器用时
    ~Clocker();
private:
    // 将时间点以纳秒精度转化为字符串
    static string format_system_time(const system_clock::time_point& tp);
    steady_clock::time_point start_time[100];
    nanoseconds use_times[100];
    system_clock::time_point last_end_system[100];
    bool used[100] = {false};
    char* detail[100] = {nullptr};
    #ifdef _WIN32
    DWORD memFault[100] = {0};
    DWORD memFaultStart[100];
    #endif // _WIN32
};

} // namespace hv::clocker
inline hv::clocker::Clocker clocker;

#else // ENABLE_CLOCKER

#define CLKINFO(i,m)
inline struct Clocker{
    void start(int i){}
    void end(int i){}
} clocker;

#endif // ENABLE_CLOCKER

#endif // CLOCKER_HPP