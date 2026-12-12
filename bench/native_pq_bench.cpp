// Supplied, deterministic prototype pivots exercise the real native PQ path; no trainer is timed.
void prepare_pq(HNSW& h,const std::string& prefix) {
    auto loader=std::make_shared<PQPrunerDataLoader>();h.pq_data_loader=loader;
    auto& pq=*loader;pq.ndims=dimensions+1;pq.n_chunks=8;pq.initialized=true;
    pq.centroid=new float[pq.ndims]();pq.tables_tr=new float[pq.ndims*256];
    pq.chunk_offsets=new uint32_t[9];for(int c=0;c<=8;c++)pq.chunk_offsets[c]=uint32_t(pq.ndims*c/8);
    double max_norm=0;
    for(const auto& v:vectors){double norm=0;for(float x:v)norm+=double(x)*x;max_norm=std::max(max_norm,std::sqrt(norm));}
    max_norm*=1.000001;
    auto transform=[&](const std::vector<float>& original) {
        std::vector<float> result(pq.ndims);double norm=0;
        for(int d=0;d<dimensions;d++){result[d]=float(original[d]/max_norm);norm+=double(result[d])*result[d];}
        result[dimensions]=float(std::sqrt(std::max(0.0,1.0-norm)));return result;
    };
    std::vector<float> pivots;
    for(int row=0;row<256;row++) {
        auto point=transform(vectors[row]);auto other=transform(vectors[(row+32)%vectors.size()]);
        for(int d=0;d<pq.ndims;d++){
            float mean=(point[d]+other[d])*0.5f;
            pivots.push_back(mean);pq.tables_tr[d*256+row]=mean;
        }
    }
    h.code_size=pq.n_chunks;h.pq_codes.resize(vectors.size()*pq.n_chunks);
    for(int n=0;n<vectors.size();n++) {
        auto point=transform(vectors[n]);
        for(int c=0;c<pq.n_chunks;c++) {
            int best=0;float best_distance=INFINITY;
            for(int row=0;row<256;row++) {
                float dist=0;for(int d=pq.chunk_offsets[c];d<pq.chunk_offsets[c+1];d++) {
                    double diff=double(pq.tables_tr[d*256+row])-point[d];dist+=float(diff*diff);
                }
                if(dist<best_distance){best_distance=dist;best=row;}
            }
            h.pq_codes[n*pq.n_chunks+c]=uint8_t(best);
        }
    }
    std::ofstream out(prefix+".pqdata.json");out<<std::setprecision(9);
    auto print=[&](auto values){out<<'[';bool first=true;for(auto value:values){if(!first)out<<',';first=false;out<<+value;}out<<']';};
    out<<"{\"centroid\":";print(std::vector<float>(pq.centroid,pq.centroid+pq.ndims));
    out<<",\"offsets\":";print(std::vector<uint32_t>(pq.chunk_offsets,pq.chunk_offsets+9));
    out<<",\"pivots\":";print(pivots);out<<",\"codes\":";print(h.pq_codes);out<<'}';
}
std::vector<int> search_pq(const HNSW& h,const std::vector<float>& q,float ratio) {
    DistanceComputer dc;dc.set_query(q.data());int nearest=h.entry_point;float dist=dc(nearest);
    for(int level=h.max_level;level>0;level--)greedy_update_nearest(h,dc,level,nearest,dist);
    SearchParametersHNSW params;params.efSearch=64;params.beam_size=1;
    if(ratio>=0){params.pq_pruning_ratio=ratio;params.send_neigh_times_ratio=1;}
    MinimaxHeap candidates(64);candidates.push(nearest,dist);
    ResultHandler<C> result(10);VisitedTable visited(h.levels.size());HNSWStats stats;
    search_from_candidates(h,dc,result,candidates,visited,stats,0,0,&params,nullptr);
    std::vector<int> ids;for(auto p:result.results)ids.push_back(p.second);return ids;
}
int main(int argc,char** argv) {
    if(argc!=4)return 2;int count=std::stoi(argv[1]);dimensions=std::stoi(argv[2]);std::string prefix=argv[3];
    inner_product=true;for(int i=0;i<count;i++)text_ids.push_back(std::to_string(i));
    auto h=build(count);compact(h);save_compact(prefix+".index",h,0);prepare_pq(h,prefix);
    vectors.clear();vectors.shrink_to_fit();recompute=true;
    std::vector<std::vector<float>> queries;std::vector<std::set<int>> truth;
    for(int q=0;q<32;q++) {
        queries.push_back(embed(count+q));std::vector<std::pair<float,int>> exact;
        for(int n=0;n<count;n++)exact.push_back({distance(queries.back(),embed(n)),n});
        std::partial_sort(exact.begin(),exact.begin()+10,exact.end());std::set<int> ids;
        for(int i=0;i<10;i++)ids.insert(exact[i].second);truth.push_back(ids);
    }
    std::ofstream out(prefix+".native-pq.json");out<<std::setprecision(12)<<"[";bool first=true;
    auto print=[&](auto values){out<<'[';bool comma=false;for(auto v:values){if(comma)out<<',';comma=true;out<<v;}out<<']';};
    for(float ratio:{-1.f,0.5f,0.9f}) {
        for(int warm=0;warm<3;warm++)for(const auto& q:queries)search_pq(h,q,ratio);
        embedding_count=0;batch_count=0;std::vector<double> timings;std::vector<std::vector<int>> results;
        for(int rep=0;rep<5;rep++)for(int q=0;q<32;q++) {
            auto start=Clock::now();auto ids=search_pq(h,queries[q],ratio);timings.push_back(elapsed(start));
            if(rep==0)results.push_back(ids);
        }
        double recall=0;for(int q=0;q<32;q++)for(int id:results[q])recall+=truth[q].count(id)/320.0;
        if(!first)out<<',';first=false;
        out<<"{\"ratio\":"<<ratio<<",\"queryMs\":";print(timings);
        out<<",\"embeddingsPerQuery\":"<<double(embedding_count)/timings.size()
           <<",\"batchesPerQuery\":"<<double(batch_count)/timings.size()<<",\"recallAt10\":"<<recall<<",\"results\":[";
        for(int q=0;q<32;q++){if(q)out<<',';print(results[q]);}out<<"]}";
    }
    out<<"]";
}
