#ifndef CLOCKER_HPP
#define CLOCKER_HPP

#ifdef ENABLE_CLOCKER
#include <chrono>
#include <string>

// 高精度计时器

class Clocker{
public:
    // 启动index编号计时(0-99)
    inline void start(int index) {
        start_time[index] = std::chrono::steady_clock::now();
        used[index] = true;
    }
    // 结束一次计时并累加总用时，并记录最后结束时间
    inline void end(int index) {
        if (!used[index]) return;
        auto now_steady = std::chrono::steady_clock::now();
        auto now_system = std::chrono::system_clock::now();
        use_times[index] += std::chrono::duration_cast<std::chrono::nanoseconds>(now_steady-start_time[index]);
        last_end_system[index] = now_system;
    }
    // 结束后打印所有计时器用时
    ~Clocker();
private:
    // 将时间点以纳秒精度转化为字符串
    static std::string format_system_time(const std::chrono::system_clock::time_point& tp);
    std::chrono::steady_clock::time_point start_time[100];
    std::chrono::nanoseconds use_times[100];
    std::chrono::system_clock::time_point last_end_system[100];
    bool used[100] = {false};
};
static Clocker clocker;

#else // ENABLE_CLOCKER

struct Clocker{
    void start(int i){}
    void end(int i){}
};
static Clocker clocker;

#endif // ENABLE_CLOCKER

#endif // CLOCKER_HPP