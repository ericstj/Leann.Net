#include <chrono>
#include <fstream>
#include <iomanip>
#include <string>
#include <numeric>
#define NOMINMAX
#include <Windows.h>
#include <Psapi.h>
#pragma comment(lib,"Psapi.lib")
using namespace faiss;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
template<class T> void scalar(std::ostream& out,T value){out.write(reinterpret_cast<const char*>(&value),sizeof(T));}
template<class T> void binary_vector(std::ostream& out,const std::vector<T>& values){scalar(out,uint64_t(values.size()));out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));}
void save_compact(const std::string& path,const HNSW& h,int metric=1){
    std::ofstream out(path,std::ios::binary);
    scalar(out,uint32_t(0x664E4849));scalar(out,int32_t(dimensions));scalar(out,int64_t(h.levels.size()));
    scalar(out,int64_t(0));scalar(out,int64_t(0));scalar(out,true);scalar(out,int32_t(metric));
    binary_vector(out,h.assign_probas);binary_vector(out,h.cum_nneighbor_per_level);binary_vector(out,h.levels);
    scalar(out,true);
    std::vector<uint64_t> pointers,offsets{0};std::vector<int> neighbors;
    for(int n=0;n<h.levels.size();n++){
        for(int level=0;level<h.levels[n];level++){
            pointers.push_back(neighbors.size());std::vector<int> row;h.fetch_neighbors(n,level,row);
            neighbors.insert(neighbors.end(),row.begin(),row.end());
        }
        pointers.push_back(neighbors.size());offsets.push_back(pointers.size());
    }
    binary_vector(out,pointers);binary_vector(out,offsets);
    scalar(out,h.entry_point);scalar(out,h.max_level);scalar(out,h.efConstruction);scalar(out,int32_t(64));scalar(out,int32_t(1));
    scalar(out,uint32_t(0x6C6C756E));binary_vector(out,neighbors);
}
void save_original(const std::string& path,const HNSW& h){
    std::ofstream out(path,std::ios::binary);
    scalar(out,uint32_t(0x664E4849));scalar(out,int32_t(dimensions));scalar(out,int64_t(h.levels.size()));
    scalar(out,int64_t(0));scalar(out,int64_t(0));scalar(out,true);scalar(out,int32_t(1));
    binary_vector(out,h.assign_probas);binary_vector(out,h.cum_nneighbor_per_level);binary_vector(out,h.levels);
    scalar(out,false);
    std::vector<uint64_t> offsets{0};std::vector<int> neighbors;
    for(int n=0;n<h.levels.size();n++){
        for(int level=0;level<h.levels[n];level++){
            std::vector<int> row;h.fetch_neighbors(n,level,row);
            neighbors.insert(neighbors.end(),row.begin(),row.end());
            neighbors.insert(neighbors.end(),h.nb_neighbors(level)-row.size(),-1);
        }
        offsets.push_back(neighbors.size());
    }
    binary_vector(out,offsets);binary_vector(out,neighbors);
    scalar(out,h.entry_point);scalar(out,h.max_level);scalar(out,h.efConstruction);scalar(out,int32_t(64));scalar(out,int32_t(1));
    scalar(out,uint32_t(0x6C6C756E));
}
HNSW build(int count){
    recompute=false;vectors.clear();vectors.reserve(count);
    for(int i=0;i<count;i++)vectors.push_back(embed(std::stoi(text_ids[i])));
    HNSW h;h.construction_storage=true;h.set_default_probas(16,float(1.0/std::log(16.0)));
    h.prepare_level_tab(count);std::vector<int> order(count);std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return h.levels[a]>h.levels[b];});
    RandomGenerator insertion(789);DistanceComputer dc;VisitedTable visited(count);std::vector<omp_lock_t> locks(count);
    int first=0;
    while(first<count){
        int last=first+1;while(last<count && h.levels[order[last]]==h.levels[order[first]])last++;
        for(int j=first;j<last;j++)std::swap(order[j],order[j+insertion.rand_int(last-j)]);
        int top=h.levels[order[first]]-1;
        h.ems.assign(count,top==0?32:std::numeric_limits<int>::max());
        for(int j=first;j<last;j++){int id=order[j];dc.set_query(vectors[id].data());h.add_with_locks(dc,top,id,locks,visited,false);}
        first=last;
    }
    return h;
}
void compact(HNSW& h){
    h.compact_node_offsets={0};
    for(int n=0;n<h.levels.size();n++){
        for(int level=0;level<h.levels[n];level++){
            h.compact_level_ptr.push_back(h.compact_neighbors_data.size());
            std::vector<int> row;h.fetch_neighbors(n,level,row);
            h.compact_neighbors_data.insert(h.compact_neighbors_data.end(),row.begin(),row.end());
        }
        h.compact_level_ptr.push_back(h.compact_neighbors_data.size());
        h.compact_node_offsets.push_back(h.compact_level_ptr.size());
    }
    h.compact_storage=true;
    h.neighbors.clear();h.neighbors.shrink_to_fit();h.offsets.clear();h.offsets.shrink_to_fit();
}
std::vector<int> search(const HNSW& h,const std::vector<float>& q){
    DistanceComputer dc;dc.set_query(q.data());int nearest=h.entry_point;float distance=dc(nearest);
    for(int level=h.max_level;level>0;level--)greedy_update_nearest(h,dc,level,nearest,distance);
    SearchParametersHNSW params;params.efSearch=64;params.beam_size=1;
    MinimaxHeap candidates(64);candidates.push(nearest,distance);
    ResultHandler<C> result(10);VisitedTable visited(h.levels.size());HNSWStats stats;
    search_from_candidates(h,dc,result,candidates,visited,stats,0,0,&params,nullptr);
    std::vector<int> ids;for(auto item:result.results)ids.push_back(item.second);return ids;
}
int main(int argc,char** argv){
    if(argc!=4)return 2;int count=std::stoi(argv[1]);dimensions=std::stoi(argv[2]);std::string prefix=argv[3];
    for(int i=0;i<count;i++)text_ids.push_back(std::to_string(i));
    std::vector<double> buildTimes;HNSW h;
    for(int rep=-1;rep<3;rep++){auto start=Clock::now();auto graph=build(count);compact(graph);double ms=elapsed(start);if(rep>=0)buildTimes.push_back(ms);h=std::move(graph);}
    save_compact(prefix+".index",h);save_original(prefix+".original.index",h);
    // Drop construction embeddings before timing on-demand recomputation searches.
    vectors.clear();vectors.shrink_to_fit();recompute=true;
    std::vector<std::vector<float>> queries;for(int q=0;q<32;q++)queries.push_back(embed(count+q));
    for(int warm=0;warm<3;warm++)for(const auto& q:queries)search(h,q);
    std::vector<double> queryTimes;std::vector<std::vector<int>> results;
    embedding_count=0;batch_count=0;
    for(int rep=0;rep<5;rep++)for(int q=0;q<queries.size();q++){
        auto start=Clock::now();auto ids=search(h,queries[q]);queryTimes.push_back(elapsed(start));
        if(rep==0)results.push_back(ids);
    }
    size_t embeddings=embedding_count,batches=batch_count;
    PROCESS_MEMORY_COUNTERS memory{};memory.cb=sizeof(memory);
    GetProcessMemoryInfo(GetCurrentProcess(),&memory,sizeof(memory));
    double recall=0;
    for(int q=0;q<queries.size();q++){
        std::vector<std::pair<float,int>> exact;
        for(int i=0;i<count;i++)exact.push_back({l2(queries[q],embed(i)),i});
        std::partial_sort(exact.begin(),exact.begin()+10,exact.end());
        for(int id:results[q])for(int j=0;j<10;j++)if(id==exact[j].second)recall+=1.0/(queries.size()*10);
    }
    std::ofstream out(prefix+".native.json");out<<std::setprecision(12);
    auto print=[&](auto values){out<<'[';bool first=true;for(auto value:values){if(!first)out<<',';first=false;out<<value;}out<<']';};
    out<<"{\"buildMs\":";print(buildTimes);out<<",\"queryMs\":";print(queryTimes);
    out<<",\"embeddingsPerQuery\":"<<double(embeddings)/queryTimes.size()<<",\"batchesPerQuery\":"<<double(batches)/queryTimes.size()
       <<",\"workingSetBytes\":"<<memory.WorkingSetSize<<",\"recallAt10\":"<<recall<<",\"results\":[";
    for(int i=0;i<results.size();i++){if(i)out<<',';print(results[i]);}out<<"]}";
}
