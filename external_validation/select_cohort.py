"""Screen sequences and coordinates. Experimental B values are not used here."""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_catalog import HERE, SOURCE, CLUSTERS, read_json, sha, structures_file, write_json
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

NTEST = 20
STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


class Ineligible(Exception):
    """Candidate did not meet a prespecified eligibility criterion."""


def canonical(seq):
    letters = "".join(seq.split()).upper()
    if not letters.isalpha():
        raise ValueError("Invalid canonical amino-acid sequence")
    return "".join(c if c in "ACDEFGHIKLMNPQRSTVWYBZ" else "X" for c in letters)


def mmcif(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return MMCIF2Dict(stream)


def sequence_records():
    dev = set(read_json(HERE.parent/"data/datasets.json")["task1_proteins"])
    seen, refs, by_sequence = set(), set(), {}
    for path in sorted((SOURCE/"reference").glob("batch_*.json")):
        for entry in read_json(path):
            if not entry:
                continue
            for entity in entry["polymer_entities"]:
                pol = entity["entity_poly"]
                if not pol["type"].lower().startswith("polypeptide"):
                    continue
                seq = canonical(pol["pdbx_seq_one_letter_code_can"])
                seen.add(entry["rcsb_id"].upper())
                eid = entity["rcsb_id"].upper()
                refs.add(eid)
                by_sequence.setdefault(seq, []).append(eid)
    if seen != dev:
        raise ValueError(f"Reference sequences missing for {sorted(dev-seen)}")
    return dev, refs, {seq:",".join(sorted(ids)) for seq,ids in by_sequence.items()}


def relevant_clusters(ids):
    by_entity = {}
    with gzip.open(SOURCE/"clusters-by-entity-30.txt.gz", "rt", encoding="utf-8") as stream:
        for number,line in enumerate(stream, start=1):
            for member in line.upper().split():
                if len(member) > 5 and member[4] == "_" and member[:4] in ids:
                    by_entity[member] = number
    return by_entity


def records_for_entry(pdb, cif):
    if cif["_entry.id"][0].upper() != pdb:
        raise ValueError("Entry identifier mismatch")
    release = min(cif["_pdbx_audit_revision_history.revision_date"])
    methods = set(cif["_exptl.method"])
    resolutions = [float(x) for x in cif.get("_refine.ls_d_res_high", []) if x not in (".","?")]
    if release[:4] != "2025" or methods != {"X-RAY DIFFRACTION"} or not resolutions or min(resolutions)>2:
        raise Ineligible("release, diffraction method or resolution")
    polymers = dict(zip(cif["_entity_poly.entity_id"], cif["_entity_poly.type"]))
    chains = [(asym,entity) for asym,entity in zip(cif["_struct_asym.id"],cif["_struct_asym.entity_id"])
              if entity in polymers]
    if len(chains) != 1 or not polymers[chains[0][1]].lower().startswith("polypeptide(l)"):
        raise Ineligible("deposited polymer composition")
    asym, entity = chains[0]
    seq = canonical(cif["_entity_poly.pdbx_seq_one_letter_code_can"][cif["_entity_poly.entity_id"].index(entity)])
    if len(seq) < 80 or len(seq) > 500:
        raise Ineligible("sequence length cannot meet coverage and size criteria")

    # Take a single conformer per sequence position, using occupancy and identifiers only.
    fields = ("id group_PDB type_symbol label_atom_id label_comp_id label_asym_id label_seq_id "
              "label_alt_id auth_asym_id auth_seq_id pdbx_PDB_ins_code pdbx_PDB_model_num "
              "occupancy Cartn_x Cartn_y Cartn_z").split()
    atom = {k:cif["_atom_site."+k] for k in fields}
    first_model = min(int(v) for v in atom["pdbx_PDB_model_num"])
    choice = {}
    for i, name in enumerate(atom["label_atom_id"]):
        if (name != "CA" or atom["type_symbol"][i].upper() != "C" or atom["group_PDB"][i] != "ATOM"
                or atom["label_asym_id"][i] != asym or atom["label_comp_id"][i] not in STANDARD
                or int(atom["pdbx_PDB_model_num"][i]) != first_model):
            continue
        occ = float(atom["occupancy"][i])
        xyz = tuple(float(atom["Cartn_"+k][i]) for k in "xyz")
        if not occ>0 or not np.isfinite(xyz).all():
            continue
        position = int(atom["label_seq_id"][i])
        alt = atom["label_alt_id"][i]
        key = (-occ, 0 if alt in (".","?") else 1 if alt=="A" else 2, alt, i)
        if position not in choice or key < choice[position][0]:
            choice[position] = (key, [pdb,asym,position,atom["auth_asym_id"][i],atom["auth_seq_id"][i],
                                      atom["pdbx_PDB_ins_code"][i],atom["label_comp_id"][i],alt,
                                      int(atom["id"][i]),*xyz])
    sites = pd.DataFrame([v[1] for _,v in sorted(choice.items())],
                         columns="pdb chain seq_id auth_chain auth_seq_id ins_code residue alt atom_id x y z".split())
    if not 80 <= len(sites) <= 400 or len(sites)/len(seq) < .80:
        raise Ineligible("retained C-alpha count or sequence coverage")
    if sites[["x","y","z"]].duplicated().any():
        raise Ineligible("duplicate coordinates")
    meta = dict(pdb=pdb, chain=asym, entity=f"{pdb}_{entity}", released=release,
                resolution_A=min(resolutions), sequence_length=len(seq), residues=len(sites),
                coverage=len(sites)/len(seq), title=" ".join(cif["_struct.title"][0].split()))
    return seq, meta, sites


def screen(query, entry, references, aligner):
    result = []
    for target, label in references.items():
        if min(len(query),len(target)) < 40:
            continue
        alignment = next(iter(aligner.align(query, target)), None)
        if alignment is None:
            continue
        qa, ta = alignment.aligned
        paired = int((qa[:,1]-qa[:,0]).sum())
        matches = sum(x == y and x != "X" for (u,v),(s,t) in zip(qa,ta)
                      for x,y in zip(query[u:v],target[s:t]))
        identity = matches/paired
        coverage = paired/min(len(query),len(target))
        excluded = ((paired >= 40 and coverage >= .70 and identity >= .30)
                    or (paired >= 60 and identity >= .40))
        result.append(dict(pdb=entry, reference=label, paired=paired, matches=matches,
                           identity=identity, shorter_coverage=coverage, excluded=excluded))
    return result


def main():
    lock = HERE / "cohort_lock.json"
    if lock.exists():
        raise SystemExit("Cohort already frozen. Use the saved manifest.")
    all_ids = read_json(SOURCE/"candidate_ids.json")
    dev, ref_entities, reference_sequences = sequence_records()
    clusters = relevant_clusters(set(all_ids) | dev)
    dev_clusters = {clusters[k] for k in ref_entities if k in clusters}
    entry_clusters = {}
    for entity, number in clusters.items():
        entry_clusters.setdefault(entity[:4],set()).add(number)
    aligner = Align.PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                                   open_gap_score=-11, extend_gap_score=-1)
    ranked = sorted(all_ids, key=lambda p:sha256(("local-magnitude-external-v1|"+p).encode("ascii")).digest())
    selected, positions, audit, alignments = [], [], [], []
    test_sequences, test_clusters = {}, set()
    for rank,pdb in enumerate(ranked, 1):
        try:
            if pdb in dev:
                raise Ineligible("development PDB ID")
            if not entry_clusters.get(pdb,set()) - dev_clusters - test_clusters:
                raise Ineligible("absent or shared RCSB 30% entity cluster")
            path = structures_file(pdb)
            seq, meta, sites = records_for_entry(pdb, mmcif(path))
            cluster = clusters.get(meta["entity"])
            if cluster is None or cluster in dev_clusters or cluster in test_clusters:
                raise Ineligible("absent or shared RCSB 30% entity cluster")
            against_dev = screen(seq, pdb, reference_sequences, aligner)
            against_test = screen(seq, pdb, test_sequences, aligner)
            if any(row["excluded"] for row in against_dev + against_test):
                raise Ineligible("pairwise sequence identity and coverage")
            for group, comparisons in [("development",against_dev),("test",against_test)]:
                for row in comparisons:
                    row["compared_to"] = group
                alignments.extend(comparisons)
            broad = [r["identity"] for r in against_dev if r["paired"]>=40 and r["shorter_coverage"]>=.70]
            long = [r["identity"] for r in against_dev if r["paired"]>=60]
            selected.append(dict(**meta, cluster_line=cluster, rank=rank, structure_sha256=sha(path),
                                 max_dev_identity_covered=max(broad,default=np.nan),
                                 max_dev_identity_60_pairs=max(long,default=np.nan)))
            test_sequences[seq] = meta["entity"]
            test_clusters.add(cluster)
            positions.append(sites)
            reason = "selected"
            print(f"{len(selected):02d}/{NTEST} {pdb} {len(sites)} sites", flush=True)
        except Ineligible as exc:
            reason = str(exc)
        audit.append(dict(rank=rank, pdb=pdb, decision=reason))
        if len(selected) == NTEST:
            break
    if len(selected) != NTEST:
        raise RuntimeError("Eligible pool exhausted")
    pd.DataFrame(selected).to_csv(HERE/"cohort.csv",index=False)
    pd.concat(positions,ignore_index=True).to_csv(HERE/"test_sites.csv.gz",index=False)
    pd.DataFrame(audit).to_csv(HERE/"selection_log.csv",index=False)
    pd.DataFrame(alignments).to_csv(HERE/"sequence_audit.csv.gz",index=False)
    write_json(lock,dict(locked_utc=datetime.now(timezone.utc).isoformat(), candidate_ids=len(all_ids),
               inspected=len(audit), retained=len(selected), development_ids=len(dev),
               frozen_model_manifest_sha256=sha(HERE/"models/training.json"),
               reference_protein_entities=len(ref_entities), reference_unique_sequences=len(reference_sequences),
               reference_entities_in_clusters=len(ref_entities & set(clusters)), cluster_source=CLUSTERS,
               cluster_sha256=sha(SOURCE/"clusters-by-entity-30.txt.gz"),
               query_sha256=sha(SOURCE/"search_query.json"),
               reference_batch_sha256={p.name:sha(p) for p in sorted((SOURCE/"reference").glob("batch_*.json"))},
               input_sha256={f:sha(HERE/f) for f in ("protocol.md","cohort.csv","test_sites.csv.gz",
                                                      "selection_log.csv","sequence_audit.csv.gz")}))


if __name__ == "__main__":
    main()
