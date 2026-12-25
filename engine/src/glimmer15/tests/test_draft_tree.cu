// GPU tests without model weights. Compare every branch with an independent
// linear attention call. Cover block, tile, sliding-window and split edges.
#include "runner/tree.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using namespace glimmer::target;
namespace d=glimmer::draft;
namespace {
void check(cudaError_t rc){
    if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));
}
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n=1){
        check(cudaMalloc(&p,n*sizeof(T)));
        check(cudaMemset(p,0,n*sizeof(T)));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer(){cudaFree(p);}
    void set(const T& x){check(cudaMemcpy(p,&x,sizeof(T),cudaMemcpyHostToDevice));}
    void put(const T* x,int n){check(cudaMemcpy(p,x,n*sizeof(T),cudaMemcpyHostToDevice));}
    void get(T* x,int n){check(cudaMemcpy(x,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};

void topology(){
    Buffer<DraftTree> tree;
    Buffer<int> ids(16),target(16);
    Buffer<float> scores(15*256);
    Buffer<d::Candidate> pool(15*16);
    Buffer<d::State> state;
    Buffer<d::RoundOutput> out;
    auto host=std::make_unique<DraftTree>();
    d::Candidate candidates[15*16];
    for(int i=0;i<15*16;i++)candidates[i]={0,100+i};
    pool.put(candidates,15*16);
    int input[16]={81},next[16]={};
    ids.put(input,16);
    d::expand_tree<<<1,256>>>(tree.p,pool.p,scores.p,ids.p,1.f);
    tree.get(host.get(),1);ids.get(input,16);
    require(input[0]==81 && host->depth[0]==0,"anchor");
    // All candidate logits tie. A root edge is more likely than a
    // two-edge path, and the lower candidate index wins each tie.
    for(int i=1;i<16;i++)
        require(host->parent[i]==0&&host->depth[i]==1&&input[i]==99+i,"root alternatives");
    next[0]=input[11];next[11]=200008;
    target.put(next,16);
    for(int budget:{1,20}){
        state.set(d::State{81,8191,0,budget,0,0});
        d::accept_tree<<<1,1>>>(state.p,ids.p,target.p,out.p,tree.p);
        d::RoundOutput result;out.get(&result,1);tree.get(host.get(),1);
        require(result.count==(budget==1?1:2)&&result.pos==8191+result.count&&
                result.emitted_ids[0]==input[11]&&result.stop_flag,"budget or stop token");
        if(budget>1)require(result.emitted_ids[1]==200008&&host->keep[1]==11,"accepted sibling");
    }
    // The accepted path is now [0,11]. Only its two hidden rows should
    // be used by the next draft, in the same order on all five layers.
    std::vector<d::B> taps(5*16*d::H);
    for(size_t i=0;i<taps.size();i++)taps[i]=d::B(float(i/d::H));
    Buffer<d::B> columns(taps.size());
    columns.put(taps.data(),taps.size());
    d::commit_taps<<<dim3(d::H/256,5),256>>>(state.p,tree.p,columns.p);
    columns.get(taps.data(),taps.size());
    for(int layer=0;layer<5;layer++)for(int col=0;col<d::H;col++){
        require(float(taps[(16*layer)*d::H+col])==16*layer,"first tap");
        require(float(taps[(16*layer+1)*d::H+col])==16*layer+11,"sibling tap");
    }
    std::vector<float> logits(15*256,-100.f);
    for(size_t i=0;i<logits.size();i+=16)logits[i]=0;
    scores.put(logits.data(),logits.size());
    d::expand_tree<<<1,256>>>(tree.p,pool.p,scores.p,ids.p,1.f);
    ids.get(input,16);tree.get(host.get(),1);
    for(int i=0;i<16;i++){
        require(host->depth[i]==i && host->parent[i]==i-1,"linear path");
        next[i]=i==15?78:input[i+1];
    }
    state.set(d::State{81,8191,0,40,0,0});target.put(next,16);
    d::accept_tree<<<1,1>>>(state.p,ids.p,target.p,out.p,tree.p);
    d::RoundOutput result;out.get(&result,1);
    require(result.count==16&&result.emitted_ids[15]==78&&!result.stop_flag,"bonus token");
}

constexpr int qwidth=32*128,kwidth=2*128;
struct Geometry {
    bool fast=false;
    Buffer<B> q{16*qwidth},gate{16*qwidth},key{16*kwidth},value{16*kwidth},out{16*qwidth};
    Buffer<KVBlock> kv{2*8256/32};
    Buffer<Mean> partial{16*32*40};
    Buffer<int> pos,error;
    Buffer<DraftTree> tree;
    std::vector<B> input;
    Geometry():input(16*(qwidth+kwidth)*2){
        std::mt19937 rng(37);std::normal_distribution<float> normal;
        for(auto& x:input)x=B(normal(rng));
    }
    void batch(int at,int rows,bool global,int split,const int* path,DraftTree* plan,bool compute){
        for(int i=0;i<rows;i++){
            int r=path?path[i]:i;
            auto place=[&](B* p,int width,int offset){
                check(cudaMemcpy(p+i*width,input.data()+offset+r*width,width*sizeof(B),cudaMemcpyHostToDevice));
            };
            place(q.p,qwidth,0);place(gate.p,qwidth,16*qwidth);
            place(key.p,kwidth,32*qwidth);place(value.p,kwidth,32*qwidth+16*kwidth);
        }
        pos.set(at);
        Attention a{kv.p,pos.p,error.p,32,8256,split,global};
        a.tree=plan;
        attention8(a,rows,q.p,key.p,value.p,gate.p,compute?out.p:nullptr,partial.p,16*32*40,nullptr,{},fast);
    }
    void compare(int at,bool global,int split){
        auto h=std::make_unique<DraftTree>();
        // Several siblings, with some shallow nodes allocated after deep ones.
        const int parent[16]={-1,0,1,1,2,0,3,4,0,6,9,7,10,2,12,14};
        for(int n=0;n<16;n++){
            h->parent[n]=parent[n];
            h->depth[n]=n?h->depth[parent[n]]+1:0;
            for(int j=n;j>=0;j=parent[j])h->path[n][h->depth[j]]=j;
        }
        tree.set(*h);
        // Only the most recent local window matters. Earlier global rows
        // are deterministic zeroes unless filled by an earlier test.
        for(int i=std::max(0,at-2048);i<at;i+=16)
            batch(i,std::min(16,at-i),global,split,nullptr,nullptr,false);
        batch(at,16,global,split,nullptr,tree.p,true);
        std::vector<B> branched(16*qwidth),linear(16*qwidth);
        out.get(branched.data(),branched.size());
        // Compact into the real cache at a boundary, then evaluate one
        // new row using the compacted prefix. A cold replay of the chosen
        // path plus this row must yield the exact same attention result.
        if(at==31 || at==63 || at==2559 || at==4095){
            const int count=h->depth[15]+1;
            std::copy_n(h->path[15],count,h->keep);
            tree.set(*h);
            Buffer<int> kept;kept.set(count);
            TreeLayers layers{};
            const int stride=2*std::max((at+16+31)/32,ring8/32);
            Buffer<KVBlock> scratch(52*stride);
            for(int i=0;i<52;i++)layers.kv[i]=scratch.p+i*stride;
            layers.kv[global?3:0]=kv.p;
            compact_tree_kv(layers,tree.p,pos.p,kept.p,nullptr);
            batch(at+count,1,global,split,nullptr,nullptr,true);
            std::vector<B> follow(qwidth);
            out.get(follow.data(),qwidth);
            h->path[15][count]=0;
            batch(at,count+1,global,split,h->path[15],nullptr,true);
            out.get(linear.data(),(count+1)*qwidth);
            require(!std::memcmp(follow.data(),&linear[count*qwidth],qwidth*sizeof(B)),
                    "wrong KV rows after branch compaction");
        }
        for(int n=0;n<16;n++){
            const int count=h->depth[n]+1;
            batch(at,count,global,split,h->path[n],nullptr,true);
            out.get(linear.data(),count*qwidth);
            if(std::memcmp(&branched[n*qwidth],&linear[(count-1)*qwidth],qwidth*sizeof(B))){
                std::fprintf(stderr,"position %d, global %d, split %d, node %d\n",at,global,split,n);
                throw std::runtime_error("sibling affected attention");
            }
        }
        int e;error.get(&e,1);require(!e,"attention error");
    }
};
}

int main()try{
    topology();
    Geometry g;
    for(bool fast:{false,true}){
        g.fast=fast;
        for(int pos:{0,17,31,49,63,64,65,255,2047,2050,2559,4095,4096,8191}){
            g.compare(pos,false,256);
            g.compare(pos,true,4096);
        }
    }
    std::puts("Both tree kernels match the linear reference, including KV compaction");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
