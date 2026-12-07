"""Run CoACD in its own process: python -m scan2sim._coacd_job in.npz out.npz '<json params>'.

A separate interpreter started with stdin/stdout detached (see geometry.decompose) rather than
multiprocessing, because multiprocessing inherits the parent's stdin, which deadlocks on Windows when
the parent is an MCP stdio server with a thread blocked reading that pipe, and because any native
print from CoACD must never reach the MCP JSON-RPC stream.
"""

import json
import sys

import numpy as np


def main() -> None:
    src, dst, params = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    import coacd

    coacd.set_log_level("error")
    d = np.load(src)
    parts = coacd.run_coacd(coacd.Mesh(d["vertices"], d["faces"]), **params)
    arrays = {}
    for i, (v, f) in enumerate(parts):
        arrays[f"v{i}"] = np.asarray(v, dtype=np.float64)
        arrays[f"f{i}"] = np.asarray(f, dtype=np.int64)
    np.savez(dst, n=np.array(len(parts)), **arrays)


if __name__ == "__main__":
    main()
