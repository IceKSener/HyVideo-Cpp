#include "utils/Interval.hpp"

using namespace std;

IntervalScheduler Interval::scheduler;

void IntervalScheduler::run()  {
    unique_lock<mutex> lk(mtx_);
    while (!stopped_) {
        if (heap_.empty()) { cv_.wait(lk); continue; }

        auto now = Clock::now();
        if (heap_.top().when > now) {
            cv_.wait_until(lk, heap_.top().when);
            continue;
        }

        Task t = heap_.top(); heap_.pop();
        auto it = intervals_.find(t.id);
        if (it == intervals_.end()) continue;   // 已被 cancel

        Callback cb = it->second.cb;             // 拷贝，回调里可能改容器
        auto period = it->second.period;
        auto next = t.when + period;
        if (next <= Clock::now()) next = Clock::now() + period;

        lk.unlock();
        try { cb(); } catch (...) {}
        lk.lock();

        if (stopped_) break;
        if (intervals_.count(t.id)) heap_.push(Task{next, t.id});
    }
}

uint64_t IntervalScheduler::setInterval(Callback cb, chrono::milliseconds period)  {
    if (period.count() <= 0) period = chrono::milliseconds(1);
    lock_guard<mutex> lk(mtx_);
    uint64_t id = ++next_id_;
    intervals_[id] = Interval{move(cb), period};
    heap_.push(Task{Clock::now() + period, id});
    cv_.notify_one();
    return id;
}

void IntervalScheduler::clearInterval(uint64_t id) {
    lock_guard<mutex> lk(mtx_);
    intervals_.erase(id);
    cv_.notify_one();   // 让调度线程重新评估堆顶
}

void IntervalScheduler::clearAll() {
    lock_guard<mutex> lk(mtx_);
    intervals_.clear();
    cv_.notify_one();
}

void IntervalScheduler::stop()  {
    {
        lock_guard<mutex> lk(mtx_);
        stopped_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}