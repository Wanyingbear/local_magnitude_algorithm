"""Cache only public RCSB search records, reference sequences and structure files."""
import gzip
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPH = "https://data.rcsb.org/graphql"
CLUSTERS = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-30.txt"
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
              status_forcelist=(429, 500, 502, 503, 504))))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path, obj):
    store(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(url, params=None):
    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=(12, 75))
            response.raise_for_status()
            return response
        except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
                requests.exceptions.Timeout):
            if attempt == 2:
                raise
            time.sleep(attempt+1)


def cluster_bytes():
    head = session.head(CLUSTERS, headers={"Accept-Encoding":"identity"}, timeout=25)
    head.raise_for_status()
    length, etag = int(head.headers["Content-Length"]), head.headers.get("ETag")
    cache = HERE.parent/"tmp"/"pdb_cluster_parts"/hashlib.sha256(str((length,etag)).encode()).hexdigest()[:16]
    step = 512 * 1024

    def part(start):
        end = min(start+step,length)-1
        path = cache/f"{start}.part"
        if path.is_file() and path.stat().st_size == end-start+1:
            return path.read_bytes()
        headers = {"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
        if etag:
            headers["If-Match"] = etag
        for attempt in range(3):
            try:
                resp = session.get(CLUSTERS, params={"start":start}, headers=headers, timeout=(12,55))
                resp.raise_for_status()
                if resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{end}/{length}":
                    raise ValueError(f"Invalid RCSB byte-range response: {resp.status_code}")
                if len(resp.content)!=end-start+1:
                    raise IOError("Incomplete RCSB byte range")
                store(path,resp.content)
                return resp.content
            except (requests.RequestException, IOError):
                if attempt == 2:
                    raise
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=6) as pool:
        return b"".join(pool.map(part,range(0,length,step)))


def structures_file(pdb):
    if len(pdb) != 4 or not pdb.isalnum():
        raise ValueError(f"Unexpected PDB identifier: {pdb}")
    path = SOURCE / "structures" / f"{pdb}.cif.gz"
    if not path.exists():
        data = get(f"https://files.rcsb.org/download/{pdb}.cif.gz").content
        if not gzip.decompress(data).lstrip().lower().startswith(f"data_{pdb.lower()}".encode()):
            raise ValueError(f"Invalid coordinate download for {pdb}")
        store(path, data)
    return path


def search_query():
    terms = [("rcsb_accession_info.initial_release_date", "greater_or_equal", "2025-01-01"),
             ("rcsb_accession_info.initial_release_date", "less_or_equal", "2025-12-31"),
             ("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
             ("rcsb_entry_info.resolution_combined", "less_or_equal", 2.0),
             ("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
             ("rcsb_entry_info.polymer_entity_count_protein", "equals", 1)]
    nodes = [dict(type="terminal", service="text", parameters=dict(attribute=a,operator=o,value=v))
             for a,o,v in terms]
    return dict(query=dict(type="group",logical_operator="and",nodes=nodes), return_type="entry",
                request_options=dict(return_all_hits=True, results_content_type=["experimental"]))


def main():
    query = search_query()
    catalog = SOURCE / "candidate_ids.json"
    if not catalog.exists():
        response = get(SEARCH, {"json": json.dumps(query, separators=(",",":"))}).json()
        ids = sorted(item["identifier"] for item in response["result_set"])
        if len(set(ids)) != response["total_count"]:
            raise ValueError("Incomplete PDB search response")
        write_json(SOURCE / "search_query.json", query)
        write_json(catalog, ids)
    print("Candidate entries:", len(read_json(catalog)), flush=True)

    development = sorted(read_json(HERE.parent/"data/datasets.json")["task1_proteins"])
    for start in range(0, len(development), 32):
        path = SOURCE / "reference" / f"batch_{start:03d}.json"
        if path.exists():
            continue
        batch = development[start:start+32]
        gql = ("{entries(entry_ids:" + json.dumps(batch) + "){rcsb_id polymer_entities"
               "{rcsb_id entity_poly{type pdbx_seq_one_letter_code_can}}}}")
        response = get(GRAPH, {"query":gql}).json()
        if response.get("errors") or not response.get("data",{}).get("entries"):
            raise ValueError(f"Reference sequence response failed: {response.get('errors')}")
        write_json(path, response["data"]["entries"])
    print("Cached development entry records", flush=True)
    clusters = SOURCE / "clusters-by-entity-30.txt.gz"
    if not clusters.exists():
        raw = cluster_bytes()
        if len(raw) < 1_000_000 or b"1ABA_" not in raw.upper():
            raise ValueError("Incomplete RCSB 30% cluster table")
        store(clusters, gzip.compress(raw, compresslevel=5, mtime=0))
    print("Cached 30% entity clusters", flush=True)


if __name__ == "__main__":
    main()
