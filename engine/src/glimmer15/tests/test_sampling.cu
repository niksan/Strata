// Run on one GPU without any model files. Compare target draws to the host
// sampler using the same RNG values, including wraparound of the draw buffer.
#include "runner/sampling.cuh"
#include "runner/request.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

using namespace glimmer;

namespace {
void check(cudaError_t result){
    if(result!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(result));
}
struct Buffers {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n){
        T* p;
        check(cudaMalloc(&p,n*sizeof(T)));
        ptrs.push_back(p);
        return p;
    }
    ~Buffers(){for(auto p:ptrs)cudaFree(p);}
};
}

int main(){
    constexpr int vocab=202048,rows=draft::M,n=rows*vocab;
    Buffers mem;
    sampling::Workspace w{};
    w.offsets=mem.alloc<int>(rows+1);
    w.ids=mem.alloc<int>(n);
    w.order=mem.alloc<int>(n);
    w.scores=mem.alloc<float>(n);
    w.draws=mem.alloc<double>(2*sampling::page);
    check(sampling::initialize(w,vocab,nullptr));
    w.temp=mem.alloc<char>(w.bytes);
    auto state=mem.alloc<draft::State>(1);
    auto logits=mem.alloc<float>(n);
    auto target=mem.alloc<int>(rows);
    auto depths=mem.alloc<int>(rows);
    const int depth[rows]={0,1,2,1,3,2,2,4,3,1,5,4,6,2,3,7};
    check(cudaMemcpy(depths,depth,sizeof(depth),cudaMemcpyHostToDevice));
    std::mt19937 gen(37);
    std::vector<float> scores(n);
    for(auto& x:scores)x=(int(gen()%513)-256)/32.f; // many exact ties
    int greedy[rows];
    for(int r=0;r<rows;r++){
        auto start=scores.begin()+r*vocab;
        if(r==0)std::fill(start,start+vocab,0.f);
        if(r==1)start[vocab-1]=18.f;
        greedy[r]=int(std::max_element(start,start+vocab)-start);
    }
    check(cudaMemcpy(logits,scores.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    auto test=[&](int pos,int k,double temp,double top_p,double min_p,bool tree=false){
        Options ref;
        ref.rng.seed(731+pos);
        ref.temperature=temp;
        ref.top_k=k;
        ref.top_p=top_p;
        ref.min_p=min_p;
        auto rng=ref.rng;
        std::vector<double> draws(2*sampling::page);
        int expected[rows],actual[rows];
        auto init=ref.rng;
        for(int r=0;r<rows;r++){
            draws[(pos+r)%draws.size()]=std::uniform_real_distribution<double>()(rng);
            auto first=scores.begin()+r*vocab;
            if(tree){
                // Siblings use the same draw with different target logits.
                ref.rng=init;
                for(int i=0;i<depth[r];i++)std::uniform_real_distribution<double>()(ref.rng);
            }
            expected[r]=ref.sample(std::vector<float>(first,first+vocab));
        }
        check(cudaMemcpy(w.draws,draws.data(),draws.size()*sizeof(double),cudaMemcpyHostToDevice));
        check(cudaMemcpy(target,greedy,sizeof(greedy),cudaMemcpyHostToDevice));
        sampling::Params p{32769,k,temp,top_p,min_p,tree?depths:nullptr};
        draft::State s{};
        s.pos=p.prompt+pos;
        check(cudaMemcpy(state,&s,sizeof(s),cudaMemcpyHostToDevice));
        check(sampling::sample(w,vocab,p,state,logits,target,nullptr));
        check(cudaMemcpy(actual,target,sizeof(actual),cudaMemcpyDeviceToHost));
        for(int r=0;r<rows;r++){
            if(expected[r]!=actual[r]){
                std::fprintf(stderr,"position %d row %d top_k %d: expected %d, got %d\n",
                             pos,r,k,expected[r],actual[r]);
                throw std::runtime_error("target sample mismatch");
            }
        }
    };
    test(0,1,1.,1.,0.);
    test(15,2,.6,.95,0.);
    test(107,32,.8,.90,.01);
    test(4091,64,1.,.95,0.);
    test(8191,65,1.,.95,1.);
    test(4093,64,1.,.95,0.,true);
    test(8189,64,1.,.95,0.,true);
    test(8189,257,0.6,.9,.01,true);
    test(8192,257,2.,.96,.3);
    test(8195,0,.95,.93,0.);
    test(12345,0,1.,1.,0.);
    test(198765,vocab,.1,1.,.001);
    std::puts("GPU target samples match CPU reference");
}
