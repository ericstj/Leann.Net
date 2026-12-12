r"""Run pinned upstream C++ pruning/search bodies and Python CSR converter.

Requires Python + numpy and an existing C++17 compiler. Run from the repo root:
python eng\generate_oracle.py --compiler cl
On Windows first enter a Visual Studio developer command prompt.
Only disabled PQ branches are removed from search; no active search statements
are translated. Support types live in oracle_support.cpp. No FAISS install needed.
"""
import argparse
import base64
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / '.upstream'
FAISS = UPSTREAM / 'packages/leann-backend-hnsw/third_party/faiss'
LEANN_COMMIT = '2eca0edb0a8d9be48ae9e9ce0dfde89841449f7d'
FAISS_COMMIT = 'f7082dc4e156adacc533518d30caf4276d6780a3'


def block(text, start):
    opening = text.index('{', start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end], end


def clean(text):
    return re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)


def function(text, signature):
    return block(text, text.index(signature))[0]


def native_source(support, enable_pq=False):
    for path, expected in [(UPSTREAM, LEANN_COMMIT), (FAISS, FAISS_COMMIT)]:
        actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != expected:
            raise RuntimeError(f'Wrong upstream revision: {actual}')
    hnsw = clean((FAISS / 'faiss/impl/HNSW.cpp').read_text())
    search = clean((FAISS / 'faiss/impl/HNSW_search.cpp').read_text())
    body = function(search, 'int search_from_candidates(')
    if not enable_pq:
        begin = body.index('float pq_select_ratio = 1;')
        end = body.index('std::vector<HNSW::storage_idx_t> neighbor_read_buffer;', begin)
        body = body[:begin] + 'float pq_select_ratio = 1;\n' + body[end:]
        begin = body.index('bool perform_pq_pruning =')
        end = body.index('neighbor_read_buffer.resize(max_deg_l0);', begin)
        body = body[:begin] + body[end:]
        begin = body.index('using PQCandidate =')
        end = body.index('C::T threshold =', begin)
        body = body[:begin] + body[end:]
        begin = body.index('if (perform_pq_pruning)')
        _, end = block(body, begin)
        else_start = body.index('else', end)
        else_body, else_end = block(body, else_start)
        body = body[:begin] + else_body[len('else'):] + body[else_end:]
    generated = support
    pq_header = clean((FAISS / 'faiss/impl/pq.h').read_text())
    pq_source = clean((FAISS / 'faiss/impl/pq.cpp').read_text())
    pq_methods = '\n'.join(function(pq_source, signature) for signature in [
        'PQPrunerDataLoader::PQPrunerDataLoader(', 'PQPrunerDataLoader::~PQPrunerDataLoader(',
        'size_t PQPrunerDataLoader::get_num_chunks(', 'size_t PQPrunerDataLoader::get_dims(',
        'bool PQPrunerDataLoader::is_initialized(', 'void PQPrunerDataLoader::preprocess_query(',
        'void PQPrunerDataLoader::populate_chunk_distances(', 'size_t aggregate_pq_codes(',
        'void pq_distance_lookup('])
    pq_declaration = block(pq_header, pq_header.index('class PQPrunerDataLoader'))[0] + ';\n'
    generated = generated.replace('/* UPSTREAM_PQ */', pq_declaration + pq_methods)
    visited_source = clean((FAISS / 'faiss/impl/AuxIndexStructures.h').read_text())
    visited = block(visited_source, visited_source.index('struct VisitedTable'))[0]
    generated = generated.replace(block(generated, generated.index('struct VisitedTable'))[0], visited)
    methods = '\n'.join(function(hnsw, s) for s in [
        'void HNSW::shrink_neighbor_list(',
        'void shrink_neighbor_list(',
        'void HNSW::MinimaxHeap::push(',
        'int HNSW::MinimaxHeap::size()',
        'int HNSW::MinimaxHeap::count_below('])
    baseline = hnsw[hnsw.index('#else', hnsw.index('#elif __AVX2__')):]
    methods += '\n' + function(baseline, 'int HNSW::MinimaxHeap::pop_min(')
    build = clean((FAISS / 'faiss/IndexHNSW.cpp').read_text())
    start = build.index('std::vector<int> sorted_degrees = degree_distribution;')
    end = build.index('fprintf(stderr, "Degree threshold:', start)
    methods += '\nint degree_threshold(std::vector<int> degree_distribution) { int degree_threshold;\n' + build[start:end] + '\nreturn degree_threshold; }\n'
    policy = block(build, build.index('if (pt_level == 0 && prune)'))[0]
    methods += '''
int node_budget(bool enabled, int pt_level, int degree, int bit, int& random_calls) {
    HNSW hnsw;
    hnsw.ems = {pt_level == 0 ? 64 : std::numeric_limits<int>::max()};
    int M = pt_level == 0 ? 64 : 32;
    int pt_id = 0, degree_threshold = 10;
    std::vector<int> degree_distribution = {degree};
    bool prune = enabled, degree_based_prune = true;
    struct ControlledRandom {
        int bit; int& calls;
        int rand_int(int) { calls++; return bit; }
        float rand_float() { calls++; return 0; }
    } rng2{bit, random_calls};
''' + policy + '\nreturn hnsw.ems[0]; }\n'
    generated = generated.replace('/* UPSTREAM_METHODS */', methods + '\n' + body)
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compiler', default='c++')
    args = parser.parse_args()
    work = ROOT / '.oracle-work'
    work.mkdir(exist_ok=True)
    generated = native_source((ROOT / 'eng/oracle_support.cpp').read_text())
    source = work / 'oracle.cpp'
    source.write_text(generated)
    exe = work / ('oracle.exe' if sys.platform == 'win32' else 'oracle')
    if Path(args.compiler).stem.lower() == 'cl':
        command = [args.compiler, '/nologo', '/EHsc', '/std:c++17', '/O2', f'/I{FAISS}', str(source), f'/Fe:{exe}', f'/Fo:{work / "oracle.obj"}']
    else:
        command = [args.compiler, '-std=c++17', '-O2', '-I', str(FAISS), str(source), '-o', str(exe)]
    subprocess.run(command, check=True)
    oracle = json.loads(subprocess.check_output([str(exe)], text=True))
    oracle['leannCommit'] = LEANN_COMMIT
    oracle['faissCommit'] = FAISS_COMMIT

    path = UPSTREAM / 'packages/leann-backend-hnsw/leann_backend_hnsw/convert_to_csr.py'
    spec = importlib.util.spec_from_file_location('upstream_csr', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    adjacency = oracle['graph']
    degree = max(map(len, adjacency)) + 2
    flat = [n for row in adjacency for n in row + [-1] * (degree - len(row))]
    meta = dict(index_fourcc=module.INDEX_HNSW_FLAT_FOURCC, d=2, ntotal=len(adjacency),
                dummy1=0, dummy2=0, is_trained=True, metric_type=1, entry_point=0,
                max_level=0, efConstruction=32, efSearch=8, dummy_upper_beam=1)
    input_path, output_path = work / 'original.index', work / 'compact.index'
    with input_path.open('wb') as stream:
        module.write_original_format(stream, meta, np.array([1.0], dtype=np.float64),
            np.array([0, degree], dtype=np.int32), np.ones(len(adjacency), dtype=np.int32),
            np.arange(len(adjacency) + 1, dtype=np.uint64) * degree,
            np.array(flat, dtype=np.int32), module.NULL_INDEX_FOURCC, b'')
    # Current FAISS writes storage_is_compact=false after levels; the Python
    # legacy writer above does not emit that native-format flag.
    original = input_path.read_bytes()
    flag_offset = 37 + 16 + 16 + 8 + 4 * len(adjacency)
    input_path.write_bytes(original[:flag_offset] + b'\0' + original[flag_offset:])
    with contextlib.redirect_stdout(io.StringIO()):
        assert module.convert_hnsw_graph_to_csr(str(input_path), str(output_path), True)
        compact = module._read_hnsw_structure_from_file(str(output_path))
    oracle['csr'] = dict(nodeOffsets=compact.compact_node_offsets_np.tolist(),
                         levelPointers=compact.compact_level_ptr.tolist(),
                         neighbors=compact.compact_neighbors_data)
    oracle['faissCompactBase64'] = base64.b64encode(output_path.read_bytes()).decode('ascii')
    output = ROOT / 'tests/Leann.Net.Tests/oracle.json'
    output.write_text(json.dumps(oracle, indent=2) + '\n')
    print(f'Wrote {output}: {len(oracle["searches"])} native search cases and native pruning + Python CSR.')


if __name__ == '__main__':
    main()
