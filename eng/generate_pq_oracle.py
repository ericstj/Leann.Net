r"""Execute unmodified pinned PQ preprocessing, lookup and complete PQ-enabled traversal.

Run inside the shared validation gate, from an existing C++ developer prompt:
python eng\generate_pq_oracle.py --compiler cl
Supplied deterministic pivots/codes use PQPrunerDataLoader's public in-memory
fields, the same transposed layout produced by its native binary file loader.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import generate_oracle as upstream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compiler', default='c++')
    args = parser.parse_args()
    work = upstream.ROOT / '.oracle-work'
    work.mkdir(exist_ok=True)
    source = work / 'pq_oracle.cpp'
    source.write_text('#define LEANN_BENCHMARK\n' + upstream.native_source(
        (upstream.ROOT / 'eng/oracle_support.cpp').read_text(), enable_pq=True)
        + '\n' + (upstream.ROOT / 'eng/pq_oracle.cpp').read_text())
    exe = work / ('pq_oracle.exe' if sys.platform == 'win32' else 'pq_oracle')
    if Path(args.compiler).stem.lower() == 'cl':
        command = [args.compiler, '/nologo', '/EHsc', '/std:c++17', '/O2', f'/I{upstream.FAISS}', str(source), f'/Fe:{exe}', f'/Fo:{work / "pq_oracle.obj"}']
    else:
        command = [args.compiler, '-std=c++17', '-O2', '-I', str(upstream.FAISS), str(source), '-o', str(exe)]
    subprocess.run(command, check=True)
    oracle = json.loads(subprocess.check_output([str(exe)], text=True))
    oracle.update(leannCommit=upstream.LEANN_COMMIT, faissCommit=upstream.FAISS_COMMIT)
    output = upstream.ROOT / 'tests/Leann.Net.Tests/pq-oracle.json'
    output.write_text(json.dumps(oracle, indent=2) + '\n')
    print(f'Wrote {output}: {len(oracle["searches"])} native PQ-enabled search cases.')


if __name__ == '__main__':
    main()
