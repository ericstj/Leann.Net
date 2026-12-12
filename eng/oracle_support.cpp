// Test adapter only: algorithms are extracted at generation time from pinned upstream.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <vector>
#include <random>
#include <string>
#include <stdexcept>
#include <atomic>
#include <memory>
#include <cstring>
#include <functional>
#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
#include <xmmintrin.h>
#endif
#include <unordered_set>
#include <faiss/utils/Heap.h>
#define FAISS_THROW_IF_NOT(x) assert(x)
#define FAISS_ASSERT(x) assert(x)
#define FAISS_THROW_FMT(...) throw std::runtime_error("Invalid native adapter input")
#define FAISS_THROW_IF_NOT_FMT(x,...) assert(x)
#define HNSW_DEBUGF(...) ((void)0)
using ssize_t = intptr_t;
using omp_lock_t = int;
void omp_set_lock(omp_lock_t*) {}
void omp_unset_lock(omp_lock_t*) {}
namespace faiss {
struct RandomGenerator {
    std::mt19937 mt;
    explicit RandomGenerator(int64_t seed):mt((unsigned int)seed){}
    int rand_int(int maximum) { return mt() % maximum; }
    float rand_float() { return mt() / float(mt.max()); }
};
using idx_t = int64_t;
/* UPSTREAM_PQ */
struct IDSelector { virtual bool is_member(idx_t id) const { return id % 2 == 1; } };
struct SearchParameters { virtual ~SearchParameters() = default; const IDSelector* sel = nullptr; };
struct SearchParametersHNSW : SearchParameters {
    bool check_relative_distance = true;
    int efSearch = 4, beam_size = 1, batch_size = 0;
    float pq_pruning_ratio = 0, send_neigh_times_ratio = 0;
    bool local_prune = false;
};
struct IndexHNSW {};
struct HNSWStats {
    int n1=0,n2=0,ndis=0,nhops=0,n_ios=0,n_pq_calcs=0;
    std::map<int,int> node_visit_counts;
};
int fetch_disk_cache_counts = 0;
struct VisitedTable {
    std::vector<int> visited;
    int version=1;
    explicit VisitedTable(int n=0):visited(n){}
    bool get(int id) const { return id<visited.size() && visited[id]==version; }
    void set(int id) { if(id>=visited.size())visited.resize(id+1);visited[id]=version; }
    void advance() { version++; }
};
std::vector<std::vector<float>> vectors;
std::vector<std::string> text_ids;
std::vector<float> query;
bool recompute = false;
bool inner_product = false;
bool record_evaluations = false;
std::vector<int> evaluated_ids;
int dimensions = 2;
size_t embedding_count=0, batch_count=0;
std::vector<float> embed(int id) {
    std::vector<float> result(dimensions);
    uint32_t state=uint32_t(id+1)*747796405u+2891336453u;
    for(int d=0;d<dimensions;d++) {
        state=state*1664525u+1013904223u;
        float noise=float((state>>8)&65535u)/65535.0f;
        result[d]=float(((id%32)*17+d*13)%31)/8.0f+noise*0.25f;
    }
    return result;
}
float l2(const std::vector<float>& a, const std::vector<float>& b) {
    float sum=0; for (int i=0;i<a.size();i++) { float d=a[i]-b[i]; sum+=d*d; } return sum;
}
float distance(const std::vector<float>& a, const std::vector<float>& b) {
    if(!inner_product)return l2(a,b);
    float sum=0;for(int d=0;d<a.size();d++)sum-=a[d]*b[d];return sum;
}
struct DistanceComputer {
    void set_query(const float* values) { query.assign(values, values+dimensions); }
    const float* get_query() const { return query.data(); }
    float operator()(int id) { if(record_evaluations)evaluated_ids.push_back(id);if(recompute){embedding_count++;return distance(query,embed(text_ids.empty()?id:std::stoi(text_ids[id])));}return distance(query,vectors[id]); }
    float symmetric_dis(int a, int b) { return distance(vectors[a],vectors[b]); }
    void distances_batch(const std::vector<idx_t>& ids, std::vector<float>& out) {
        out.clear();if(!ids.empty())batch_count++;
        for (int id: ids) out.push_back((*this)(id));
    }
};
struct C { using T = float; };
template<class T> struct ResultHandler {
    int k; float threshold = INFINITY;
    std::vector<std::pair<float,int>> results;
    explicit ResultHandler(int k):k(k){}
    bool add_result(float d,int id) {
        results.push_back({d,id}); std::sort(results.begin(),results.end());
        if (results.size()>k) results.pop_back();
        threshold = results.size()==k ? results.back().first : INFINITY;
        return true;
    }
};
struct HNSW {
    using storage_idx_t = int32_t;
    using HC = CMax<float,int>;
    struct MinimaxHeap {
        int n,k,nvalid; std::vector<int> ids; std::vector<float> dis;
        explicit MinimaxHeap(int n):n(n),k(0),nvalid(0),ids(n),dis(n){}
        void push(int,float); int size() const; int pop_min(float*); int count_below(float);
    };
    struct NodeDistFarther {
        float d; int id; NodeDistFarther(float d,int id):d(d),id(id){}
        bool operator<(const NodeDistFarther& other) const { return d>other.d; }
    };
    struct NodeDistCloser {
        float d; int id; NodeDistCloser(float d,int id):d(d),id(id){}
        bool operator<(const NodeDistCloser& other) const { return d<other.d; }
    };
    static void shrink_neighbor_list(DistanceComputer&,std::priority_queue<NodeDistFarther>&,
                                    std::vector<NodeDistFarther>&,int,bool);
    bool check_relative_distance = true;
    int efSearch=4;
    std::vector<int> ems;
    bool construction_storage=false,compact_storage=false,disable_rng_during_add=false,disable_reverse_prune=false;
    int entry_point=-1,max_level=-1,efConstruction=80;
    RandomGenerator rng{12345};
    std::vector<int> levels, neighbors, cum_nneighbor_per_level, percentile_thresholds;
    std::vector<size_t> offsets{0};
    std::vector<uint64_t> compact_level_ptr,compact_node_offsets;
    std::vector<int> compact_neighbors_data;
    std::vector<double> assign_probas;
    std::vector<std::vector<int>> graph;
    std::shared_ptr<PQPrunerDataLoader> pq_data_loader;
    std::vector<uint8_t> pq_codes;
    size_t code_size = 0;
    size_t nb_neighbors(int level) const { return construction_storage ? cum_nneighbor_per_level[level+1]-cum_nneighbor_per_level[level] : 16; }
    size_t fetch_neighbors(int id,int level,std::vector<int>& out) const {
        if(compact_storage){
            size_t pointer=compact_node_offsets[id]+level;
            out.assign(compact_neighbors_data.begin()+compact_level_ptr[pointer],compact_neighbors_data.begin()+compact_level_ptr[pointer+1]);
            return out.size();
        }
        if(!construction_storage){out=graph[id];return out.size();}
        out.clear();size_t begin,end;neighbor_range(id,level,&begin,&end);
        for(size_t p=begin;p<end && neighbors[p]>=0;p++)out.push_back(neighbors[p]);return out.size();
    }
    void neighbor_range(int id,int level,size_t* begin,size_t* end) const {
        *begin=offsets[id]+cum_nneighbor_per_level[level];*end=offsets[id]+cum_nneighbor_per_level[level+1];
    }
    float get_threshold_for_percentile(float)const{return 0;}
    int random_level();
    void set_default_probas(int,float,int=-1);
    int cum_nb_neighbors(int)const;
    int prepare_level_tab(size_t,bool=false);
    void add_links_starting_from(DistanceComputer&,int,int,float,int,omp_lock_t*,VisitedTable&,bool);
    void add_with_locks(DistanceComputer&,int,int,std::vector<omp_lock_t>&,VisitedTable&,bool);
};
using MinimaxHeap = HNSW::MinimaxHeap;
using NodeDistCloser = HNSW::NodeDistCloser;
using NodeDistFarther = HNSW::NodeDistFarther;
using storage_idx_t = HNSW::storage_idx_t;
/* UPSTREAM_METHODS */
/* UPSTREAM_BUILD_METHODS */
}
#ifndef LEANN_BENCHMARK
template<class T> void array(const std::vector<T>& values) {
    std::cout << '['; bool first=true; for (auto v: values) { if(!first)std::cout<<','; first=false; std::cout<<v; } std::cout<<']';
}
int main() {
    using namespace faiss;
    HNSW h;
    for (int i=0;i<18;i++) {
        vectors.push_back({float(i)*0.7f,float((i*i+3*i)%11)*0.13f});
        std::set<int> row={(i+1)%18,(i+17)%18,(i+5)%18};
        h.graph.emplace_back(row.begin(),row.end());
    }
    std::cout.precision(9);
    std::cout<<"{\"vectors\":[";
    for(int i=0;i<18;i++){if(i)std::cout<<',';array(vectors[i]);}
    std::cout<<"],\"graph\":[";
    for(int i=0;i<18;i++){if(i)std::cout<<',';array(h.graph[i]);}
    DistanceComputer dc;
    auto corpus=vectors;
    vectors={{0,0},{1,0},{0.9f,0.05f},{-1.1f,0},{0,1.2f},{0,-1.3f},{2,2},{0.1f,2},{-1,-1}};
    std::cout<<"],\"pruneVectors\":[";
    for(int i=0;i<vectors.size();i++){if(i)std::cout<<',';array(vectors[i]);}
    std::cout<<"],\"pruneCases\":[";
    bool comma=false;
    for(int capacity:{1,3,4,8,16}) {
        std::priority_queue<HNSW::NodeDistCloser> input;
        for(int i=1;i<vectors.size();i++)input.emplace(l2(vectors[0],vectors[i]),i);
        shrink_neighbor_list(dc,input,capacity,false);
        std::vector<int> kept;while(!input.empty()){kept.push_back(input.top().id);input.pop();}
        std::sort(kept.begin(),kept.end());
        if(comma)std::cout<<',';comma=true;
        std::cout<<"{\"capacity\":"<<capacity<<",\"ids\":";array(kept);std::cout<<'}';
    }
    std::vector<int> degrees={1,2,8,3,3,7,9,10,10,2};
    std::cout<<"],\"degreeCensus\":";array(degrees);
    std::cout<<",\"degreeThreshold\":"<<degree_threshold(degrees);
    std::cout<<",\"heapPops\":[";
    MinimaxHeap queue(3);float unused;
    queue.push(0,1);queue.push(1,1);queue.push(2,0.5f);
    std::cout<<queue.pop_min(&unused)<<',';
    queue.push(3,0.8f);std::cout<<queue.pop_min(&unused)<<',';
    queue.push(4,0.9f);std::cout<<queue.pop_min(&unused)<<',';
    queue.push(5,0.9f);
    std::cout<<queue.pop_min(&unused)<<"],\"heapCountBelow\":"<<queue.count_below(0.9f);
    std::cout<<",\"heapCases\":[";
    bool heap_comma=false;
    for(int capacity:{1,3,8,64,97}) {
        if(heap_comma)std::cout<<',';heap_comma=true;
        MinimaxHeap heap(capacity);uint32_t state=123;
        std::cout<<"{\"capacity\":"<<capacity<<",\"events\":[";
        for(int step=0;step<300;step++) {
            if(step)std::cout<<',';
            if(step%5==4 && heap.size()>0) {
                float distance;int id=heap.pop_min(&distance);
                std::cout<<"{\"pop\":["<<id<<','<<distance<<']';
            } else {
                state=state*1664525u+1013904223u;float distance=float((state>>16)%19)*0.125f;
                heap.push(step,distance);std::cout<<"{\"push\":["<<step<<','<<distance<<']';
            }
            std::cout<<",\"below\":"<<heap.count_below(1.3125f)<<",\"any\":"<<(heap.size()>0?"true":"false")<<'}';
        }
        std::cout<<"]}";
    }
    std::cout<<']';
    vectors=corpus;
    std::cout<<",\"policyCases\":[";
    comma=false;
    for(bool enabled:{false,true}) for(int level:{0,1}) for(int degree:{2,10}) for(int bit:{0,1}) {
        int calls=0;
        int capacity=node_budget(enabled,level,degree,bit,calls);
        std::priority_queue<HNSW::NodeDistCloser> input;
        for(int i=1;i<vectors.size();i++)input.emplace(l2(vectors[0],vectors[i]),i);
        shrink_neighbor_list(dc,input,capacity,false);
        std::vector<int> kept;while(!input.empty()){kept.push_back(input.top().id);input.pop();}
        std::sort(kept.begin(),kept.end());
        if(comma)std::cout<<',';comma=true;
        std::cout<<"{\"enabled\":"<<(enabled?"true":"false")<<",\"level\":"<<level
                 <<",\"degree\":"<<degree<<",\"randomBit\":"<<bit<<",\"randomCalls\":"<<calls
                 <<",\"capacity\":"<<capacity<<",\"ids\":";array(kept);std::cout<<'}';
    }
    std::cout<<']';
    std::cout<<",\"searches\":[";
    bool first=true;
    for(float q: {1.19f,6.17f,10.43f}) for(int ef:{2,4,32}) for(int beam:{1,3}) for(bool filtered:{false,true}) for(int k:{2,7}) for(int batch:{0,6,32}) for(bool relative:{false,true}) {
        query={q,0.217f};
        SearchParametersHNSW params; params.efSearch=ef;params.beam_size=beam;
        params.batch_size=batch;
        params.check_relative_distance=relative;
        IDSelector selector; if(filtered)params.sel=&selector;
        MinimaxHeap candidates(std::max(ef,k));candidates.push(0,l2(query,vectors[0]));
        ResultHandler<C> result(k);VisitedTable visited(vectors.size());HNSWStats stats;
        search_from_candidates(h,dc,result,candidates,visited,stats,0,0,&params,nullptr);
        if(!first)std::cout<<',';first=false;
        std::cout<<"{\"query\":";array(query);
        std::cout<<",\"relativeDistance\":"<<(relative?"true":"false")<<",\"batchSize\":"<<batch<<",\"k\":"<<k<<",\"ef\":"<<ef<<",\"beam\":"<<beam<<",\"filtered\":"<<(filtered?"true":"false")<<",\"ids\":[";
        bool sep=false;for(auto p:result.results){if(sep)std::cout<<',';sep=true;std::cout<<p.second;}
        std::cout<<"],\"distances\":[";sep=false;
        for(auto p:result.results){if(sep)std::cout<<',';sep=true;std::cout<<p.first;}
        std::cout<<"]}";
    }
    std::cout<<"]}";
}
#endif
