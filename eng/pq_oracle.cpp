// Fixture adapter: PQ and traversal functions are extracted unchanged from the pinned fork.
template<class T> void array(const std::vector<T>& values) {
    std::cout << '['; bool first=true; for (auto v: values) { if(!first)std::cout<<','; first=false; std::cout<<+v; } std::cout<<']';
}
int main() {
    using namespace faiss;
    dimensions=3;inner_product=true;
    HNSW h;h.code_size=2;h.pq_data_loader=std::make_shared<PQPrunerDataLoader>();
    auto& pq=*h.pq_data_loader;
    pq.ndims=4;pq.n_chunks=2;pq.initialized=true;
    pq.centroid=new float[4]{0.1f,-0.2f,0.3f,0.05f};
    pq.chunk_offsets=new uint32_t[3]{0,1,4};pq.tables_tr=new float[4*256];
    std::vector<float> pivots;
    for(int row=0;row<256;row++)for(int d=0;d<4;d++) {
        float value=float((row*17+d*13)%41-20)/16;
        pivots.push_back(value);pq.tables_tr[d*256+row]=value;
    }
    for(int i=0;i<18;i++) {
        vectors.push_back({float(i)*0.7f,float((i*i+3*i)%11)*0.13f,float(i%5-2)*0.11f});
        std::set<int> row={(i+1)%18,(i+17)%18,(i+5)%18};h.graph.emplace_back(row.begin(),row.end());
        h.pq_codes.push_back(uint8_t((i*29)%256));h.pq_codes.push_back(uint8_t((i*29+71)%256));
    }
    h.levels.assign(18,1);
    // Equal codes exercise the source's (distance, ordinal) set ordering.
    h.pq_codes[2]=h.pq_codes[4];h.pq_codes[3]=h.pq_codes[5];
    std::cout.precision(9);
    std::cout<<"{\"vectors\":[";
    for(int i=0;i<18;i++){if(i)std::cout<<',';array(vectors[i]);}
    std::cout<<"],\"graph\":[";
    for(int i=0;i<18;i++){if(i)std::cout<<',';array(h.graph[i]);}
    std::cout<<"],\"centroid\":";array(std::vector<float>(pq.centroid,pq.centroid+4));
    std::cout<<",\"offsets\":[0,1,4],\"pivots\":";array(pivots);
    std::cout<<",\"codes\":";array(h.pq_codes);
    std::cout<<",\"searches\":[";
    bool first=true;
    for(auto q:std::vector<std::vector<float>>{{1.19f,0.217f,-0.5f},{6.17f,0.217f,0.3f},{0,0,0}})
    for(int ef:{2,8})for(int beam:{1,3})for(bool filtered:{false,true})for(int k:{3,7})
    for(int batch:{0,3})for(bool relative:{false,true})for(float ratio:{0.f,0.5f,1.f}) {
        query=q;SearchParametersHNSW params;params.efSearch=ef;params.beam_size=beam;
        params.batch_size=batch;params.check_relative_distance=relative;
        params.pq_pruning_ratio=ratio;params.send_neigh_times_ratio=1;
        IDSelector selector;if(filtered)params.sel=&selector;
        DistanceComputer dc;MinimaxHeap candidates(std::max(ef,k));
        record_evaluations=true;evaluated_ids.clear();candidates.push(0,dc(0));
        ResultHandler<C> result(k);VisitedTable visited(vectors.size());HNSWStats stats;
        search_from_candidates(h,dc,result,candidates,visited,stats,0,0,&params,nullptr);
        record_evaluations=false;
        if(!first)std::cout<<',';first=false;
        std::cout<<"{\"query\":";array(q);
        std::cout<<",\"relativeDistance\":"<<(relative?"true":"false")<<",\"batchSize\":"<<batch
                 <<",\"k\":"<<k<<",\"ef\":"<<ef<<",\"beam\":"<<beam<<",\"filtered\":"<<(filtered?"true":"false")
                 <<",\"ratio\":"<<ratio<<",\"evaluated\":";array(evaluated_ids);
        std::vector<int> ids;std::vector<float> distances;
        for(auto p:result.results){ids.push_back(p.second);distances.push_back(p.first);}
        std::cout<<",\"ids\":";array(ids);std::cout<<",\"distances\":";array(distances);
        std::cout<<",\"pqEvaluations\":"<<stats.n_pq_calcs<<'}';
    }
    std::cout<<"],\"lookups\":[";first=true;
    for(auto q:std::vector<std::vector<float>>{{1.19f,0.217f,-0.5f,0},{0,0,0,0}}) {
        std::vector<float> prepared(4),lookup(512),distances(18);
        pq.preprocess_query(q.data(),prepared.data());pq.populate_chunk_distances(prepared.data(),lookup.data());
        pq_distance_lookup(h.pq_codes.data(),18,2,lookup.data(),distances.data());
        if(!first)std::cout<<',';first=false;
        q.pop_back();std::cout<<"{\"query\":";array(q);std::cout<<",\"distances\":";array(distances);std::cout<<'}';
    }
    std::cout<<"]}";
}
