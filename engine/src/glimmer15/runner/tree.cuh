#pragma once
#include "glimmer/draft/dflash_engine.hpp"
#include "glimmer/kernels/attn_int8.cuh"

namespace glimmer::draft {
using target::DraftTree;

static_assert(M==16);

// Each of 16 groups owns a parent and its 16 candidate edges. Pop the
// highest-probability path 15 times, exposing the new node's children.
__global__ void expand_tree(DraftTree *tree,const Candidate *pool,const float *scores,
                            int *ids,float inv_temperature) {
    constexpr unsigned all=0xffffffff;
    int i=threadIdx.x, parent=i/16, token=i%16;
    __shared__ int depth[16],rank[16],winner;
    __shared__ float weight[16];
    __shared__ unsigned long long best[8];
    if(!i){depth[0]=rank[0]=0;weight[0]=0;tree->parent[0]=-1;}
    __syncthreads();
    unsigned long long priority=0;
    for(int node=1;node<16;node++){
        if(parent==node-1){
            auto mask=0xffffu<<(i&16);
            float score=scores[depth[parent]*256+16*rank[parent]+token];
            float peak=score;
            for(int j=8;j;j/=2)peak=fmaxf(peak,__shfl_xor_sync(mask,peak,j,16));
            float delta=(peak-score)*inv_temperature;
            float mass=expf(-delta);
            for(int j=8;j;j/=2)mass+=__shfl_xor_sync(mask,mass,j,16);
            float cost=weight[parent]+delta+logf(mass);
            // Lower cost and then lower edge index wins.
            priority=(static_cast<unsigned long long>(~__float_as_uint(fmaxf(0.f,cost)))<<32)|(255-i);
        }
        auto top=priority;
        for(int j=16;j;j/=2)top=max(top,__shfl_xor_sync(all,top,j));
        if(!(i%32))best[i/32]=top;
        __syncthreads();
        if(!i){
            auto edge=best[0];
            #pragma unroll
            for(int j=1;j<8;j++)edge=max(edge,best[j]);
            winner=255-int(unsigned(edge));
            int from=winner/16;
            weight[node]=__uint_as_float(~unsigned(edge>>32));
            rank[node]=winner%16;
            depth[node]=depth[from]+1;
            tree->parent[node]=from;
            ids[node]=pool[depth[from]*16+rank[node]].id;
        }
        __syncthreads();
        if(i==winner)priority=0;
        __syncthreads();
    }
    if(i<16){
        tree->depth[i]=depth[i];
        for(int j=i;j>=0;j=tree->parent[j])tree->path[i][depth[j]]=j;
    }
}

__global__ void accept_tree(State* s,const int* ids,const int* target_ids,
                            RoundOutput* out,DraftTree* tree){
    RoundOutput result{};
    int node=0;
    while(node<M && s->remaining>0 && !s->stopped){
        tree->keep[result.count]=node;
        int next=target_ids[node];
        result.emitted_ids[result.count++]=next;
        s->anchor=next;
        if(--s->remaining==0||next==200001||next==200008){s->stopped=1;break;}
        int child=node+1;
        while(child<M&&(tree->parent[child]!=node||ids[child]!=next))child++;
        node=child;
    }
    s->committed_count=result.count;
    s->commit_k=result.count-1;
    s->pos+=result.count;
    result.pos=s->pos;
    result.stop_flag=s->stopped;
    *out=result;
}

// Parents always precede their children. One thread owns a column of
// the hidden state, so compacting a path in order is safe in place.
__global__ void commit_taps(const State* s,const DraftTree* tree,B* taps){
    int col=blockIdx.x*256+threadIdx.x;
    if(col>=H)return;
    B* column=taps+blockIdx.y*M*H+col;
    for(int i=1;i<s->committed_count;i++){
        int source=tree->keep[i];
        if(i!=source)column[i*H]=column[source*H];
    }
}
}
