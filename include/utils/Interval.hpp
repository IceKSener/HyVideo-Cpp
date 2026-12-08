#ifndef INTERVAL_HPP
#define INTERVAL_HPP

#include <chrono>
#include <functional>
#include <unordered_map>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>

class IntervalScheduler {
private:
    friend class Interval;
    using Clock = std::chrono::steady_clock;
    using Callback = std::function<void()>;
    struct Interval {
        Callback cb;
        std::chrono::milliseconds period;
    };
    struct Task {
        Clock::time_point when;
        uint64_t id;
        bool operator<(const Task& o) const { return when > o.when; }
    };
    
    std::unordered_map<uint64_t, Interval> intervals_;
    std::priority_queue<Task> heap_;
    uint64_t next_id_ = 0;
    bool stopped_ = false;

    std::mutex mtx_;
    std::condition_variable cv_;
    std::thread worker_;

    void run();
    IntervalScheduler() : worker_(&IntervalScheduler::run, this) {}
    ~IntervalScheduler() { stop(); }
    IntervalScheduler(const IntervalScheduler&) = delete;
    IntervalScheduler& operator=(const IntervalScheduler&) = delete;

    uint64_t setInterval(Callback cb, std::chrono::milliseconds period);
    void clearInterval(uint64_t id);
    void clearAll();
    void stop();
};

class Interval {
private:
    static IntervalScheduler scheduler;
    IntervalScheduler::Callback cb;
    std::chrono::milliseconds period;
    bool isPause = true;
    uint64_t id;
public:
    Interval(IntervalScheduler::Callback cb, std::chrono::milliseconds period, bool start=true)
    : cb(std::move(cb)), period(move(period)) {
        if (start) resume();
    }
    ~Interval() {
        pause();
    }
    inline Interval& resume() {
        if (isPause) {
            id = scheduler.setInterval(cb, period);
            isPause = false;
        }
        return *this;
    }
    inline Interval& pause() {
        if (!isPause) {
            scheduler.clearInterval(id);
            isPause = true;
        }
        return *this;
    }
    Interval(const Interval&) = delete;
};

#endif // INTERVAL_HPP