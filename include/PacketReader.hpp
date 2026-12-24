#ifndef PACKETREADER_HPP
#define PACKETREADER_HPP 1

extern "C"{
    #include "libavformat/avformat.h"
}

#include "InputVideo.hpp"

class PacketReader{
private:
    AVPacket *pkt;
    AVFormatContext *fmt_ctx;
public:
    PacketReader(InputVideo& vd);
    PacketReader(PacketReader&& pr);
    ~PacketReader();
    //读取文件的下一个Packet，结束则返回nullptr
    AVPacket* NextPacket(AVPacket *pkt=nullptr);
    //读取视频的下一个Packet，结束则返回nullptr
    AVPacket* NextVideoPacket(AVPacket *pkt=nullptr);
    //移动视频读取时间到指定时间戳前
    bool seekTime(int64_t pts, int stream_index);
};


#endif // PACKETREADER_HPP