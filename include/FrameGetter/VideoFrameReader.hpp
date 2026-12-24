#ifndef VIDEOFRAMEREADER_HPP
#define VIDEOFRAMEREADER_HPP 1

#include "IFrameGetter.hpp"
#include "InputVideo.hpp"
#include "PacketReader.hpp"

#include <unordered_map>

class VideoFrameReader:public IFreamGetter{
public:
    /*
    * 创建视频的帧读取类
    * @param vd 输入的视频
    * @param manual 为true时需要手动添加Packet
    */
   // 当设置manual为true时，需要手动传入packet
    VideoFrameReader(InputVideo& vd, bool manual=false);
    VideoFrameReader(VideoFrameReader&& vfr);
    ~VideoFrameReader();
    // 添加Packet，不会unref传入的pkt
    VideoFrameReader& addPacket(const AVPacket *pkt);
    // 获取已经计算缓存的PTS索引
    const std::vector<int64_t>& getPtsTable() { return pts_table; }
    // 获取下一帧的帧号（可能为读不到的帧）
    int64_t getNextFrameNum() { return cur_fr; }
    // 创建完整PTS索引
    VideoFrameReader& makePtsTable(bool reset=true);
    // 跳过帧
    VideoFrameReader& skipFrames(int64_t fr_num);
    // 移动到对应帧
    VideoFrameReader& seekFrame(int64_t fr_num);
    // 读取视频下一帧，并动态扩展PTS索引，读不到（结束或需要Packet）则返回false
    bool nextFrame(HvFrame& fr) override;
    bool isEnd() override{ return is_end; }
private:
    bool is_end = false;
    AVCodecContext *ctx = nullptr;
    AVPacket *pkt = nullptr;
    HvFrame fr_inner;
    PacketReader *pkt_reader = nullptr;
    InputVideo &vd;
    const AVStream *vstream;
    std::vector<int64_t> pts_table; // 动态更新的PTS索引
    std::unordered_map<int64_t,int64_t> pts_rtable; // 动态更新的反向PTS索引
    // cur_fr永远小于等于pts_table.size()，当cur_fr==pts_table.size()时，说明当前帧的PTS还没有被记录到pts_table中
    int64_t cur_fr = 0;
    bool _nextFrame(HvFrame& fr);
};


#endif // VIDEOFRAMEREADER_HPP