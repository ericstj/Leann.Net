// Query-only adapter: load the same existing compact graph, without construction or exact scans.
template<class T> T read_scalar(std::istream& in) {
    T value;in.read(reinterpret_cast<char*>(&value),sizeof(T));return value;
}
template<class T> std::vector<T> read_vector(std::istream& in) {
    auto count=read_scalar<uint64_t>(in);
    if(count>100000000)throw std::runtime_error("Invalid fixture array length");
    std::vector<T> result(count);in.read(reinterpret_cast<char*>(result.data()),count*sizeof(T));return result;
}
HNSW load_compact(const std::string& path,int expected_count,int expected_dimensions) {
    std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::failbit|std::ios::badbit);
    if(read_scalar<uint32_t>(in)!=0x664E4849 || read_scalar<int32_t>(in)!=expected_dimensions ||
       read_scalar<int64_t>(in)!=expected_count)throw std::runtime_error("Wrong graph fixture header");
    read_scalar<int64_t>(in);read_scalar<int64_t>(in);read_scalar<bool>(in);
    inner_product=read_scalar<int32_t>(in)==0;
    HNSW h;h.assign_probas=read_vector<double>(in);h.cum_nneighbor_per_level=read_vector<int>(in);h.levels=read_vector<int>(in);
    if(!read_scalar<bool>(in))throw std::runtime_error("Expected a compact graph fixture");
    h.compact_level_ptr=read_vector<uint64_t>(in);h.compact_node_offsets=read_vector<uint64_t>(in);
    h.entry_point=read_scalar<int32_t>(in);h.max_level=read_scalar<int32_t>(in);h.efConstruction=read_scalar<int32_t>(in);
    read_scalar<int32_t>(in);read_scalar<int32_t>(in);
    if(read_scalar<uint32_t>(in)!=0x6C6C756E)throw std::runtime_error("Expected vector-free storage");
    h.compact_neighbors_data=read_vector<int>(in);h.compact_storage=true;h.construction_storage=true;
    return h;
}
void load_pq_auxiliary(HNSW& h,const std::string& path) {
    std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::failbit|std::ios::badbit);
    auto loader=std::make_shared<PQPrunerDataLoader>();auto& pq=*loader;
    pq.ndims=read_scalar<uint32_t>(in);pq.n_chunks=read_scalar<uint32_t>(in);
    pq.centroid=new float[pq.ndims];in.read(reinterpret_cast<char*>(pq.centroid),pq.ndims*sizeof(float));
    pq.chunk_offsets=new uint32_t[pq.n_chunks+1];in.read(reinterpret_cast<char*>(pq.chunk_offsets),(pq.n_chunks+1)*sizeof(uint32_t));
    pq.tables_tr=new float[pq.ndims*256];in.read(reinterpret_cast<char*>(pq.tables_tr),pq.ndims*256*sizeof(float));
    h.pq_codes=read_vector<uint8_t>(in);h.code_size=pq.n_chunks;pq.initialized=true;h.pq_data_loader=loader;
}
int main(int argc,char** argv) {
    if(argc!=8)return 2;
    int count=std::stoi(argv[1]);dimensions=std::stoi(argv[2]);std::string prefix=argv[3],output=argv[4];
    int warmups=std::stoi(argv[5]),passes=std::stoi(argv[6]);
    auto h=load_compact(prefix+".index",count,dimensions);
    if(inner_product)load_pq_auxiliary(h,argv[7]);
    for(int i=0;i<count;i++)text_ids.push_back(std::to_string(i));
    recompute=true;std::vector<std::vector<float>> queries;
    for(int q=0;q<32;q++)queries.push_back(embed(count+q));
    for(int warm=0;warm<warmups;warm++)for(const auto& q:queries)search(h,q);
    std::vector<double> timings(passes*32);std::vector<std::vector<int>> results(32);
    embedding_count=0;batch_count=0;int sample=0;auto phase=Clock::now();
    for(int rep=0;rep<passes;rep++)for(int q=0;q<32;q++) {
        auto start=Clock::now();auto ids=search(h,queries[q]);timings[sample++]=elapsed(start);
        if(rep==0)results[q]=std::move(ids);
    }
    double phase_ms=elapsed(phase);
    std::ofstream out(output);out<<std::setprecision(12);
    auto print=[&](auto values){out<<'[';bool first=true;for(auto value:values){if(!first)out<<',';first=false;out<<value;}out<<']';};
    out<<"{\"queryMs\":";print(timings);
    out<<",\"embeddingsPerQuery\":"<<double(embedding_count)/timings.size()
       <<",\"batchesPerQuery\":"<<double(batch_count)/timings.size()<<",\"queryPhaseMs\":"<<phase_ms<<",\"results\":[";
    for(int q=0;q<32;q++){if(q)out<<',';print(results[q]);}out<<"]}";
}
