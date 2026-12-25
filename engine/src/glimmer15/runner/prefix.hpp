#pragma once
#include <array>
#include <stdexcept>

namespace glimmer {
// One slot near the latest question, one per 32K boundary. Store actual
// positions, since a continuation after a reply can start off a block boundary.
struct PrefixIndex {
    static constexpr int stride=32768, direct=-2;
    struct Hit { int count=0, slot=-1; };
    std::array<int,1048576/stride> ends{};
    bool live=false;

    // Packed A8 uses different kernels for 16-row decode and wide prefill.
    // Reprocess its generated suffix from a prompt checkpoint so the input
    // uses the same block boundaries as a cold pass.
    static bool can_reuse_decode(bool gguf,bool serial){return gguf&&!serial;}

    // A wide GGUF pass can replace several 16-row tail passes. Keep the
    // old path if padding would exceed the allocation or if folding the
    // tail would skip a checkpoint after an unaligned continuation.
    static int tail_width(int end,int last,int batch,int capacity,bool checkpoints){
        if(last<=48 || last>256 || last==batch)return 0;
        int width=last<=128?128:256;
        if(width>batch || width-last>capacity-end)return 0;
        if(checkpoints && (end-last)/stride!=(end-1)/stride)return 0;
        return width;
    }

    Hit choose(int common,int previous) const {
        if(live && previous && common==previous) return {common,direct};
        Hit best;
        for(int i=0;i<int(ends.size());++i)
            if(ends[i]>best.count && ends[i]<=common) best={ends[i],i};
        return best;
    }
    void cut(int valid){
        live=false;
        for(int& pos:ends) if(pos>valid) pos=0;
    }
    void clear(){cut(0);}
    void note(int i,int pos){
        if(i<0||i>=int(ends.size())||pos<1)throw std::invalid_argument("invalid checkpoint");
        ends[i]=pos;
    }
    // Draft projection needs no earlier draft rows. Skip rows that expire
    // before both the next checkpoint and the first proposal. A periodic
    // checkpoint may cross the boundary by up to one batch.
    static bool skip_draft(int end,int prompt,int batch,int window,bool retain){
        if(prompt-end<window)return false;
        if(!retain)return true;
        const int offset=end%stride;
        return prompt-end>=window+batch+128 && offset>=batch && offset<=stride-window;
    }
    int slot(int from,int end,int prompt,int batch) const {
        if(end/stride!=from/stride)return end/stride;
        // Leave enough uncached rows for common edits to the final question.
        return prompt-end>=128 && prompt-end<128+batch ? 0 : -1;
    }
};

// Use 512 rows for bulk work, then revert to the 256-row schedule near
// the end. Otherwise 257..511 remaining rows can take up to 31 launches
// of the 16-row tail. Keep the final prompt checkpoint at the same offset.
struct PrefillPlan {
    int width,chunks,halves,last;
    static PrefillPlan make(int length,int batch,bool adaptive,int cached,bool checkpoints){
        if(adaptive && batch==512 && checkpoints && cached%512)batch=256;
        int chunks=(length-1)/batch;
        int last=length-chunks*batch,halves=0;
        if(adaptive && batch==512){
            if(last>256 && (last<512 || checkpoints)){
                halves=1;
                last-=256;
            }
            // The checkpoint before a short final question lands in the
            // middle of the preceding full block. Keep those passes separate.
            if(checkpoints && !halves && last<128 && chunks>0){
                --chunks;
                halves=2;
            }
        }
        return {batch,chunks,halves,last};
    }
};
}
