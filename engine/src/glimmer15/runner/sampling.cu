#include "sampling.cuh"
#include <math_constants.h>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <algorithm>

namespace glimmer::sampling {
namespace {
constexpr int tile=256;
constexpr int rows=draft::M;

__global__ void init(int vocab,int *offsets,int *ids){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<=rows)offsets[i]=i*vocab;
    if(i<rows*vocab)ids[i]=i%vocab;
}

// Segmented radix sort is stable: equal logits keep ascending token ID.
// Keep the original target values separate from the draft head's scores.
cudaError_t sort(void *temp,size_t& bytes,const Workspace& w,int vocab,
                 const float* logits,cudaStream_t st){
    return cub::DeviceSegmentedRadixSort::SortPairsDescending(
        temp,bytes,logits,w.scores,w.ids,w.order,rows*vocab,rows,
        w.offsets,w.offsets+1,0,32,st);
}

// A token outside the first 64 of its own tile cannot be in the global
// top 64. Keep only these candidates at each level, preserving tie order.
constexpr int keep=64,items=4,group=tile*items;
__global__ void shortlist(const float *scores,const int *ids,int width,
                          float *out,int *order){
    using Sort=cub::BlockRadixSort<float,tile,items,int>;
    __shared__ typename Sort::TempStorage storage;
    const int row=blockIdx.y;
    float keys[items];
    int tokens[items];
    #pragma unroll
    for(int j=0;j<items;j++){
        int i=blockIdx.x*group+threadIdx.x*items+j;
        keys[j]=i<width?scores[row*width+i]:-CUDART_INF_F;
        tokens[j]=i<width?ids[row*width+i]:-1;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys,tokens);
    if(threadIdx.x<keep){
        int i=(row*gridDim.x+blockIdx.x)*keep+threadIdx.x;
        out[i]=keys[0];
        order[i]=tokens[0];
    }
}

// Each tile stores a local CDF. All rows use actual target logits after
// rounding and soft-capping, including the bonus row after the last guess.
__global__ void cdf(const float *scores,int width,int count,Params p,const int *greedy,double *sums){
    using Scan=cub::BlockScan<double,tile>;
    __shared__ typename Scan::TempStorage storage;
    const int row=blockIdx.y,i=blockIdx.x*tile+threadIdx.x;
    const double peak=scores[row*width+(greedy?greedy[row]:0)];
    double mass=0;
    if(i<count){
        const double score=scores[row*width+i];
        if(p.min_p==0||score>=peak+p.temperature*log(p.min_p))
            mass=exp((score-peak)/p.temperature);
    }
    Scan(storage).InclusiveSum(mass,mass);
    if(i<count)sums[row*count+i]=mass;
}

// Find the first token that reaches a mass (nucleus boundary), or exceeds
// it (random draw). Whole tiles can be skipped via their last entry.
template<bool strict>
__device__ int locate(const double *sums,int count,double mass,double& prefix){
    double before=0;
    for(int base=0;base<count;base+=tile){
        int lo=base,hi=min(base+tile,count)-1;
        double end=before+sums[hi];
        if((strict?end>mass:end>=mass)||hi==count-1){
            while(lo<hi){
                const int mid=(lo+hi)/2;
                double x=before+sums[mid];
                if(strict?x>mass:x>=mass)hi=mid;
                else lo=mid+1;
            }
            prefix=before+sums[lo];
            return lo;
        }
        before=end;
    }
    return count-1;
}

__global__ void choose(const int *order,int width,const double *sums,int count,
                       const double *draws,Params p,const draft::State *s,int *target){
    const int row=blockIdx.x;
    sums+=row*count;
    double total=0;
    for(int i=0;i<count;i+=tile)total+=sums[min(i+tile,count)-1];
    double cutoff;
    int last=locate<false>(sums,count,total*p.top_p,cutoff);
    const int position=s->pos-p.prompt+(p.depth?p.depth[row]:row);
    double draw=draws[position%(2*page)]*cutoff;
    double ignored;
    int pick=locate<true>(sums,last+1,draw,ignored);
    target[row]=order[row*width+pick];
}
}

cudaError_t initialize(Workspace& w,int vocab,cudaStream_t st){
    init<<<(rows*vocab+tile-1)/tile,tile,0,st>>>(vocab,w.offsets,w.ids);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess)return rc;
    size_t bytes=0;
    rc=sort(nullptr,bytes,w,vocab,nullptr,nullptr);
    w.bytes=std::max(bytes,sizeof(double)*rows*vocab);
    return rc;
}

cudaError_t sample(const Workspace& w,int vocab,Params params,const draft::State* state,
                   const float* logits,int* target,cudaStream_t st){
    const int count=params.top_k?params.top_k:vocab;
    if(count==1)return cudaSuccess; // The head already wrote the argmax.
    const float *scores=logits;
    const int *order=w.ids,*greedy=nullptr;
    int width=vocab;
    if(count==vocab&&params.top_p==1){
        // Keep token ID order, as in the serial sampler. No sorting needed.
        greedy=target;
    }else if(count<=keep&&vocab>=group){
        // The intermediate rows fit in the full-vocabulary output buffers.
        // For Muse the three levels have 12672, 832 and 64 scores per row.
        int offset=0;
        do{
            int blocks=(width+group-1)/group;
            shortlist<<<dim3(blocks,rows),tile,0,st>>>(scores,order,width,w.scores+offset,w.order+offset);
            scores=w.scores+offset;
            order=w.order+offset;
            width=blocks*keep;
            offset+=rows*width;
        }while(width>keep);
    }else{
        size_t bytes=w.bytes;
        auto rc=sort(w.temp,bytes,w,vocab,logits,st);
        if(rc!=cudaSuccess)return rc;
        scores=w.scores;
        order=w.order;
    }
    auto *sums=static_cast<double*>(w.temp);
    cdf<<<dim3((count+tile-1)/tile,rows),tile,0,st>>>(scores,width,count,params,greedy,sums);
    choose<<<rows,1,0,st>>>(order,width,sums,count,w.draws,params,state,target);
    return cudaGetLastError();
}
}
