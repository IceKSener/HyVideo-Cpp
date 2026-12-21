#include "PacketWriter.hpp"

#include "utils/Assert.hpp"
#include "GlobalConfig.hpp"

using namespace std;

PacketWriter::PacketWriter(OutputVideo &vd) {
    AssertP(pkt_buf = av_packet_alloc());
    AssertP(pkt_ref = av_packet_alloc());
    if (!vd.isInit()) vd.initOutput();
    AVStream *out_vstream = vd.getVS();
    auto& vd_info = vd.getInfo();
    fmt_ctx = vd.getFormatContext();

    // 创建编码器上下文
    AssertP(ctx = avcodec_alloc_context3(vd_info.codec));
    ctx->width = vd_info.width;
    ctx->height = vd_info.height;
    ctx->pix_fmt = vd_info.pix_fmt;
    ctx->time_base = vd_info.vs_timebase.num > 0
        ? vd_info.vs_timebase : AV_TIME_BASE_Q;
    ctx->framerate = vd_info.fps;
    ctx->thread_count = GlobalConfig.cpu_num;
    ctx->colorspace = vd_info.color_space;
    ctx->color_primaries = vd_info.color_primaries;
    ctx->color_trc = vd_info.color_trc;
    if (fmt_ctx->oformat->flags & AVFMT_GLOBALHEADER)
        ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (!GlobalConfig.verbose)
        ctx->log_level_offset = AV_LOG_WARNING-av_log_get_level();
    Assert(avcodec_open2(ctx, vd_info.codec, &vd.getOption()));
    // 将正确的数据写回视频流编码信息中
    Assert(avcodec_parameters_from_context(out_vstream->codecpar, ctx));
    vd.openOutput();
    out_timebase = vd_info.vs_timebase;
    out_vstream_index = out_vstream->index;
}

PacketWriter& PacketWriter::setMapping(const unordered_map<int,int> mapping) {
    if (!stream_mapping) stream_mapping = new unordered_map<int,int>;
    *stream_mapping = mapping;
    return *this;
}

PacketWriter::PacketWriter(PacketWriter &&pw)
    : fr_ref(move(pw.fr_ref))
    , fmt_ctx(pw.fmt_ctx)
    , out_timebase(pw.out_timebase)
    , out_vstream_index(pw.out_vstream_index)
{
    stream_mapping=pw.stream_mapping; pw.stream_mapping=nullptr;
    pkt_buf=pw.pkt_buf; pw.pkt_buf=nullptr;
    pkt_ref=pw.pkt_ref; pw.pkt_ref=nullptr;
    ctx=pw.ctx; pw.ctx=nullptr;
    is_end=pw.is_end; pw.is_end=true;
}

PacketWriter::~PacketWriter() {
    writeEnd();     // 出错导致程序退出时可能bug？
    if (ctx) avcodec_free_context(&ctx);
    if (pkt_buf) av_packet_free(&pkt_buf);
    if (pkt_ref) av_packet_free(&pkt_ref);
    if (stream_mapping) delete stream_mapping;
}

PacketWriter& PacketWriter::sendPacket(AVPacket *pkt, const AVRational* in_timebase){
    Assert(av_packet_ref(pkt_ref, pkt));
    if (stream_mapping) pkt_ref->stream_index = (*stream_mapping)[pkt_ref->stream_index];
    if (in_timebase) av_packet_rescale_ts(pkt_ref, *in_timebase, fmt_ctx->streams[pkt_ref->stream_index]->time_base);
    Assert(av_interleaved_write_frame(fmt_ctx, pkt_ref));
    return *this;
}

PacketWriter& PacketWriter::sendVSPacket(AVPacket *pkt) {
    pkt->stream_index = out_vstream_index;
    av_packet_rescale_ts(pkt, ctx->time_base, out_timebase);
    Assert(av_interleaved_write_frame(fmt_ctx, pkt));
    return *this;
}

PacketWriter& PacketWriter::sendVideoFrame(const HvFrame& fr) {
    // 将帧的时间基转为输出视频流的时间基
    fr_ref = fr;
    fr_ref.fr->pts = av_rescale_q(fr.fr->pts, fr.fr->time_base, ctx->time_base);
    fr_ref.fr->time_base = ctx->time_base;
    Assert(avcodec_send_frame(ctx, fr_ref.fr));

    int ret;
    while (true) {
        switch (ret = avcodec_receive_packet(ctx, pkt_buf)) {
            case 0:
                sendVSPacket(pkt_buf);
                break;
            case AVERROR(EAGAIN):
                return *this;
            case AVERROR_EOF:
                writeEnd();
                return *this;
            default:
                Assert(ret);
        }
    }
    return *this;
}

void PacketWriter::writeEnd() {
    if (is_end) return;
    is_end = true;
    Assert(avcodec_send_frame(ctx, NULL));
    int ret;
    while (true) {
        switch (ret = avcodec_receive_packet(ctx, pkt_buf)){
            case 0:
                sendVSPacket(pkt_buf);
                break;
            case AVERROR_EOF:
                Assert(av_write_trailer(fmt_ctx));
                return;
            default:
                Assert(ret);
        }
    }
    Assert(av_write_trailer(fmt_ctx));
    return;
}
