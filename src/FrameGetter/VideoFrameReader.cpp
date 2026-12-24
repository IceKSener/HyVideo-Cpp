#include "FrameGetter/VideoFrameReader.hpp"

#include "GlobalConfig.hpp"
#include "utils/Assert.hpp"

using namespace std;

VideoFrameReader::VideoFrameReader(InputVideo &vd, bool manual): vd(vd) {
    vd.openInput();
    if (!manual) pkt_reader = new PacketReader(vd);
    vstream = vd.getVS();
    auto& info = vd.getInfo();
    AssertP(ctx = avcodec_alloc_context3(info.codec));
    Assert(avcodec_parameters_to_context(ctx, vstream->codecpar));
    ctx->thread_count = GlobalConfig.cpu_num;
    Assert(avcodec_open2(ctx, info.codec, NULL));
    AssertP(pkt = av_packet_alloc());
    pts_table.reserve(info.num_frames);
}

VideoFrameReader::VideoFrameReader(VideoFrameReader &&vfr)
    : fr_inner(move(vfr.fr_inner))
    , pts_table(move(vfr.pts_table))
    , pts_rtable(move(vfr.pts_rtable))
    , vd(vd)
{
    is_end = vfr.is_end;
    vstream = vfr.vstream;
    cur_fr = vfr.cur_fr;
    pkt = vfr.pkt; vfr.pkt = nullptr;
    ctx = vfr.ctx; vfr.ctx = nullptr;
    pkt_reader = vfr.pkt_reader; vfr.pkt_reader = nullptr;
}

VideoFrameReader::~VideoFrameReader() {
    if (pkt) av_packet_free(&pkt);
    if (ctx) avcodec_free_context(&ctx);
    if (pkt_reader) delete pkt_reader;
}

VideoFrameReader &VideoFrameReader::addPacket(const AVPacket *pkt) {
    Assert(avcodec_send_packet(ctx, pkt));
    if(!pkt) is_end = true;
    return *this;
}

VideoFrameReader &VideoFrameReader::makePtsTable(bool reset) {
    if (!pkt_reader) {
        ThrowErr("不支持手动输入Packet的时间调整");
    }
    ctx->skip_idct = AVDISCARD_ALL;
    ctx->skip_loop_filter = AVDISCARD_ALL;

    if (cur_fr != pts_table.size()) {
        // 跳到最后一个可能的PTS
        pkt_reader->seekTime(pts_table.back(), vstream->index);
        avcodec_flush_buffers(ctx);
        _nextFrame(fr_inner);
        cur_fr = pts_rtable[fr_inner.fr->pts] + 1;
    }
    while (nextFrame(fr_inner));

    ctx->skip_idct = AVDISCARD_DEFAULT;
    ctx->skip_loop_filter = AVDISCARD_DEFAULT;

    if (reset) {
        cur_fr = 0;
        pkt_reader->seekTime(0, -1);
        avcodec_flush_buffers(ctx);
        is_end = false;
    }
    return *this;
}

VideoFrameReader& VideoFrameReader::skipFrames(int64_t fr_num) {
    if (!pkt_reader) {
        ThrowErr("不支持手动输入Packet的时间调整");
    }
    if (fr_num <= 0) return *this;
    if (fr_num <= 10) {
        // 短跳跃直接解码
        while(fr_num-- && nextFrame(fr_inner));
        return *this;
    } else {
        const int64_t final_fr = cur_fr + fr_num;
        // 先获取跳转到的前一帧时间戳
        if (final_fr > pts_table.size()) {
            ctx->skip_idct = AVDISCARD_ALL;
            ctx->skip_loop_filter = AVDISCARD_ALL;

            if (cur_fr != pts_table.size()) {
                // 跳到最后一个可能的PTS
                pkt_reader->seekTime(pts_table.back(), vstream->index);
                avcodec_flush_buffers(ctx);
                _nextFrame(fr_inner);
                cur_fr = pts_rtable[fr_inner.fr->pts] + 1;
            }
            while (cur_fr < final_fr) {
                if (!nextFrame(fr_inner)) break;
            }
            
            ctx->skip_idct = AVDISCARD_ALL;
            ctx->skip_loop_filter = AVDISCARD_ALL;
            if (pts_table.empty()) {
                avcodec_flush_buffers(ctx);
                return *this; // 视频读不到帧，异常
            }
        }
        // 再从最后关键帧开始解码跳过
        const int64_t prev_pts = pts_table[min<int64_t>(final_fr,pts_table.size())-1];
        pkt_reader->seekTime(prev_pts, vstream->index);
        avcodec_flush_buffers(ctx);
        _nextFrame(fr_inner);
        cur_fr = pts_rtable[fr_inner.fr->pts] + 1;
        while (fr_inner.fr->pts < prev_pts) {
            if (!nextFrame(fr_inner)) break;
        }
    }
    return *this;
}

VideoFrameReader& VideoFrameReader::seekFrame(int64_t fr_num) {
    if (!pkt_reader) {
        ThrowErr("不支持手动输入Packet的时间调整");
    }
    is_end = false;
    if (fr_num<=0 && cur_fr!=0) { // 重置且需要重置
        cur_fr = 0;
        pkt_reader->seekTime(0, vstream->index);
        avcodec_flush_buffers(ctx);
    } else if (fr_num < cur_fr) { // 向前跳转
        const int64_t prev_pts = pts_table[fr_num-1];
        pkt_reader->seekTime(prev_pts, vstream->index);
        avcodec_flush_buffers(ctx);
        _nextFrame(fr_inner);
        cur_fr = pts_rtable[fr_inner.fr->pts] + 1;
        while (fr_inner.fr->pts < prev_pts) {
            if (!nextFrame(fr_inner)) break;
        }
    } else {
        skipFrames(fr_num - cur_fr);
    }
    return *this;
}

bool VideoFrameReader::nextFrame(HvFrame& fr) {
    if (!_nextFrame(fr)) {
        if (is_end)
            vd.updateFrameNum(cur_fr);
        return false;
    }

    if(cur_fr == pts_table.size()) {
        pts_table.emplace_back(fr.fr->pts);
        pts_rtable[fr.fr->pts] = cur_fr;
    }
    ++cur_fr;
    return true;
}

bool VideoFrameReader::_nextFrame(HvFrame &fr) {
    int ret;
    while (true) {
        switch (ret = avcodec_receive_frame(ctx, fr_inner.fr)) {
        case AVERROR(EAGAIN):
            if (pkt_reader) {
                // 自动从PacketReader中取出packet
                if (pkt_reader->NextVideoPacket(pkt)) {
                    addPacket(pkt);
                    av_packet_unref(pkt);
                } 
                else if (!is_end) addPacket(nullptr);
                else return false;
                
                continue;
            }
            else return false; // 需要手动传入packet
        case 0:
            fr = move(fr_inner);
            fr.fr->time_base = vstream->time_base;
            return true;
        case AVERROR_EOF:
            return false;
        default:
            Assert(ret);
        }
    }
    return false;
}