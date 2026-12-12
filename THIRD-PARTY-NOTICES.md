# Third-party notices

Leann.Net is an unofficial managed port, not affiliated with or endorsed by LEANN
or Meta. The runtime graph/pruning/search algorithms derive from the following
MIT-licensed projects. The development oracle executes source from these exact
revisions. No model checkpoints are included, and these source licenses do not
license independently distributed model weights.

## LEANN

https://github.com/StarTrail-org/LEANN

Commit: `2eca0edb0a8d9be48ae9e9ce0dfde89841449f7d`

Source: `packages/leann-backend-hnsw/leann_backend_hnsw/hnsw_backend.py`,
`convert_to_csr.py` (node-major compact graph and embedding removal).

MIT License

Copyright (c) 2025 LEANN Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## LEANN's FAISS fork

https://github.com/yichuan-w/faiss

Submodule commit: `f7082dc4e156adacc533518d30caf4276d6780a3`

Source: `faiss/impl/HNSW.cpp`, `HNSW_search.cpp`, `HNSW_zmq.cpp`,
`faiss/impl/pq.cpp` and `pq.h` (PQ preprocessing, tables and selection),
`faiss/IndexHNSW.cpp`, and oracle compilation headers `faiss/utils/Heap.h`,
`ordered_key_value.h`, `faiss/impl/AuxIndexStructures.h` (executed visited table),
and `faiss/utils/random.cpp` (reference random-generator behavior). The performance
harness extracts the original serial construction, pruning, upper-layer greedy
descent and bounded search bodies; its distance/recomputation, result collection,
serial build driver and graph-storage adapters are explicitly scoped in
`bench/README.md`.
The PQ oracle and optional performance harness execute the complete original
PQ-enabled traversal and original normalization/lookup/code-aggregation bodies.
Supplied deterministic pivot/code fixtures initialize the native loader's public
arrays; no native binary loader or training implementation is copied or claimed.

MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
