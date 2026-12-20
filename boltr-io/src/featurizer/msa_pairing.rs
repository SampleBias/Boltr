//! Port of `construct_paired_msa` + `prepare_msa_arrays` from
//! [`featurizerv2.py`](../../../boltz-reference/src/boltz/data/feature/featurizerv2.py).

use std::collections::{BTreeSet, HashMap, VecDeque};

use itertools::Itertools;
use ndarray::Array2;
use rand::seq::index::sample;
use rand::Rng;

use crate::a3m::{A3mMsa, A3mSequenceMeta};
use crate::structure_v2::StructureV2Tables;
use crate::tokenize::boltz2::TokenData;

/// Inner loop equivalent to `_prepare_msa_arrays_inner` (Numba) in Boltz.
pub fn prepare_msa_arrays_inner(
    token_asym_ids: &[i64],
    token_res_idxs: &[i64],
    token_asym_ids_idx: &[i64],
    pairing: &Array2<i64>,
    is_paired: &Array2<i64>,
    deletions: &HashMap<(i64, i64, i64), i64>,
    msa_sequences: &Array2<i64>,
    msa_residues: &Array2<i64>,
    gap_token: i64,
) -> (Array2<i64>, Array2<i64>, Array2<i64>) {
    let n_tokens = token_asym_ids.len();
    let n_pairs = pairing.nrows();
    let mut msa_data = Array2::from_elem((n_tokens, n_pairs), gap_token);
    let mut paired_data = Array2::zeros((n_tokens, n_pairs));
    let mut del_data = Array2::zeros((n_tokens, n_pairs));

    for token_idx in 0..n_tokens {
        let chain_id_idx = token_asym_ids_idx[token_idx] as usize;
        let chain_id = token_asym_ids[token_idx];
        let res_idx = token_res_idxs[token_idx];

        for pair_idx in 0..n_pairs {
            let seq_idx = pairing[[pair_idx, chain_id_idx]];
            paired_data[[token_idx, pair_idx]] = is_paired[[pair_idx, chain_id_idx]];

            if seq_idx != -1 {
                let res_start = msa_sequences[[chain_id_idx, seq_idx as usize]];
                let res_type = msa_residues[[chain_id_idx, (res_start + res_idx) as usize]];
                let k = (chain_id, seq_idx, res_idx);
                if let Some(&dv) = deletions.get(&k) {
                    del_data[[token_idx, pair_idx]] = dv;
                }
                msa_data[[token_idx, pair_idx]] = res_type;
            }
        }
    }

    (msa_data, del_data, paired_data)
}

fn chain_ids_unique_sorted(tokens: &[TokenData]) -> Vec<i32> {
    tokens
        .iter()
        .map(|t| t.asym_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn dummy_msa_for_chain(
    structure: &StructureV2Tables,
    chain: &crate::structure_v2::ChainRow,
) -> A3mMsa {
    let res_start = chain.res_idx as usize;
    let res_end = res_start + chain.res_num as usize;
    let residues: Vec<i32> = structure.residues[res_start..res_end]
        .iter()
        .map(|r| i32::from(r.res_type))
        .collect();
    let sequences = vec![A3mSequenceMeta {
        seq_idx: 0,
        taxonomy_id: -1,
        res_start: 0,
        res_end: residues.len(),
        del_start: 0,
        del_end: 0,
    }];
    A3mMsa {
        residues,
        deletions: vec![],
        sequences,
    }
}

fn prepare_msa_arrays(
    tokens: &[TokenData],
    pairing: &[HashMap<i32, i64>],
    is_paired: &[HashMap<i32, i64>],
    deletions: &HashMap<(i64, i64, i64), i64>,
    msa: &HashMap<i32, A3mMsa>,
    chain_ids: &[i32],
) -> (Array2<i64>, Array2<i64>, Array2<i64>) {
    let n_pairs = pairing.len();
    let chain_id_to_idx: HashMap<i32, usize> =
        chain_ids.iter().enumerate().map(|(i, &c)| (c, i)).collect();

    let token_asym_ids: Vec<i64> = tokens.iter().map(|t| i64::from(t.asym_id)).collect();
    let token_res_idxs: Vec<i64> = tokens.iter().map(|t| i64::from(t.res_idx)).collect();
    let token_asym_ids_idx: Vec<i64> = token_asym_ids
        .iter()
        .map(|&a| chain_id_to_idx[&(a as i32)] as i64)
        .collect();

    let mut pairing_arr = Array2::zeros((n_pairs, chain_ids.len()));
    for (i, row) in pairing.iter().enumerate() {
        for &cid in chain_ids {
            pairing_arr[[i, chain_id_to_idx[&cid]]] = row.get(&cid).copied().unwrap_or(-1);
        }
    }
    let mut is_paired_arr = Array2::zeros((n_pairs, chain_ids.len()));
    for (i, row) in is_paired.iter().enumerate() {
        for &cid in chain_ids {
            is_paired_arr[[i, chain_id_to_idx[&cid]]] = row.get(&cid).copied().unwrap_or(0);
        }
    }

    let max_seq_len = chain_ids
        .iter()
        .map(|c| msa[c].sequences.len())
        .max()
        .unwrap_or(0);
    let mut msa_sequences = Array2::from_elem((chain_ids.len(), max_seq_len), -1i64);
    for (ci, &chain_id) in chain_ids.iter().enumerate() {
        let cm = &msa[&chain_id];
        for (i, seq) in cm.sequences.iter().enumerate() {
            msa_sequences[[ci, i]] = i64::try_from(seq.res_start).unwrap_or(0);
        }
    }

    let max_residues_len = chain_ids
        .iter()
        .map(|c| msa[c].residues.len())
        .max()
        .unwrap_or(0);
    let mut msa_residues = Array2::from_elem((chain_ids.len(), max_residues_len), -1i64);
    for (ci, &chain_id) in chain_ids.iter().enumerate() {
        let residues = &msa[&chain_id].residues;
        for (j, &r) in residues.iter().enumerate() {
            msa_residues[[ci, j]] = i64::from(r);
        }
    }

    let gap = i64::from(crate::boltz_const::token_id("-").expect("gap token"));
    prepare_msa_arrays_inner(
        &token_asym_ids,
        &token_res_idxs,
        &token_asym_ids_idx,
        &pairing_arr,
        &is_paired_arr,
        deletions,
        &msa_sequences,
        &msa_residues,
        gap,
    )
}

/// Build paired MSA matrices `(n_tokens, n_pairs)` before the transpose in `process_msa_features`.
pub fn construct_paired_msa(
    tokens: &[TokenData],
    structure: &StructureV2Tables,
    msas: &HashMap<i32, A3mMsa>,
    rng: &mut impl Rng,
    max_seqs: usize,
    max_pairs: usize,
    max_total: usize,
    random_subset: bool,
) -> (Array2<i64>, Array2<i64>, Array2<i64>) {
    assert!(
        tokens.windows(2).all(|w| w[0].asym_id <= w[1].asym_id),
        "tokens must be sorted by asym_id (Boltz invariant)"
    );

    let chain_ids: Vec<i32> = chain_ids_unique_sorted(tokens);

    let mut msa_map: HashMap<i32, A3mMsa> = HashMap::new();
    for &chain_id in &chain_ids {
        let chain = structure
            .chains
            .iter()
            .find(|c| c.asym_id == chain_id)
            .expect("chain asym_id");

        let res_start = chain.res_idx as usize;
        let res_end = res_start + chain.res_num as usize;
        let residues_slice = &structure.residues[res_start..res_end];

        if let Some(user_msa) = msas.get(&chain_id) {
            let first = &user_msa.sequences[0];
            let msa_residues =
                &user_msa.residues[first.res_start..first.res_end.min(user_msa.residues.len())];
            let mut ok = residues_slice.len() == msa_residues.len();
            if ok {
                for (r, mr) in residues_slice.iter().zip(msa_residues.iter()) {
                    if r.res_type as i32 != *mr {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                msa_map.insert(chain_id, user_msa.clone());
            } else {
                msa_map.insert(chain_id, dummy_msa_for_chain(structure, chain));
            }
        } else {
            msa_map.insert(chain_id, dummy_msa_for_chain(structure, chain));
        }
    }

    // Boltz breaks ties in chain coverage by first occurrence in chain and input-row order.
    let mut group_indices = HashMap::new();
    let mut groups: Vec<Vec<(i32, i64)>> = Vec::new();
    for &chain_id in &chain_ids {
        for seq in &msa_map[&chain_id].sequences {
            if seq.taxonomy_id != -1 {
                let group = group_indices.entry(seq.taxonomy_id).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[*group].push((chain_id, i64::from(seq.seq_idx)));
            }
        }
    }
    groups.retain(|rows| rows.len() > 1);
    groups.sort_by_cached_key(|rows| {
        std::cmp::Reverse(rows.iter().map(|&(chain, _)| chain).dedup().count())
    });

    // Boltz 2.2.1 also makes paired homologues available for unpaired rows.
    let mut available: HashMap<i32, VecDeque<i64>> = chain_ids
        .iter()
        .map(|&chain| (chain, (1..msa_map[&chain].sequences.len() as i64).collect()))
        .collect();

    let mut is_paired: Vec<HashMap<i32, i64>> = Vec::new();
    let mut pairing: Vec<HashMap<i32, i64>> = Vec::new();

    let mut row_paired = HashMap::new();
    let mut row_pairing = HashMap::new();
    for &c in &chain_ids {
        row_paired.insert(c, 1);
        row_pairing.insert(c, 0);
    }
    is_paired.push(row_paired);
    pairing.push(row_pairing);

    for pairs in &groups {
        let mut chain_occurences: HashMap<i32, Vec<i64>> = HashMap::new();
        for &(chain_id, seq_idx) in pairs {
            chain_occurences.entry(chain_id).or_default().push(seq_idx);
        }
        let max_occurences = chain_occurences
            .values()
            .map(|v| v.len())
            .max()
            .unwrap_or(0);
        for i in 0..max_occurences {
            let mut row_pairing = HashMap::new();
            let mut row_is_paired = HashMap::new();
            for (&chain_id, seq_idxs) in &chain_occurences {
                let idx = i % seq_idxs.len();
                let seq_idx = seq_idxs[idx];
                row_pairing.insert(chain_id, seq_idx);
                row_is_paired.insert(chain_id, 1);
            }
            for &chain_id in &chain_ids {
                if !row_pairing.contains_key(&chain_id) {
                    row_is_paired.insert(chain_id, 0);
                    if let Some(av) = available.get_mut(&chain_id) {
                        if let Some(s) = av.pop_front() {
                            row_pairing.insert(chain_id, s);
                        } else {
                            row_pairing.insert(chain_id, -1);
                        }
                    } else {
                        row_pairing.insert(chain_id, -1);
                    }
                }
            }
            pairing.push(row_pairing);
            is_paired.push(row_is_paired);
            if pairing.len() >= max_pairs {
                break;
            }
        }
        if pairing.len() >= max_pairs {
            break;
        }
    }

    let max_left = chain_ids
        .iter()
        .map(|c| available[c].len())
        .max()
        .unwrap_or(0);
    let n_add = (max_total - pairing.len()).min(max_left);
    for _ in 0..n_add {
        let mut row_pairing = HashMap::new();
        let mut row_is_paired = HashMap::new();
        for &chain_id in &chain_ids {
            row_is_paired.insert(chain_id, 0);
            if let Some(av) = available.get_mut(&chain_id) {
                if let Some(s) = av.pop_front() {
                    row_pairing.insert(chain_id, s);
                } else {
                    row_pairing.insert(chain_id, -1);
                }
            } else {
                row_pairing.insert(chain_id, -1);
            }
        }
        pairing.push(row_pairing);
        is_paired.push(row_is_paired);
        if pairing.len() >= max_total {
            break;
        }
    }

    if random_subset && pairing.len() > max_seqs {
        let num_seqs = pairing.len();
        let need = max_seqs.saturating_sub(1);
        let pool = num_seqs.saturating_sub(1);
        if pool > 0 && need > 0 {
            let k = need.min(pool);
            let idxs = sample(rng, pool, k);
            let mut new_p = vec![pairing[0].clone()];
            let mut new_i = vec![is_paired[0].clone()];
            for i in idxs {
                let j = i + 1;
                new_p.push(pairing[j].clone());
                new_i.push(is_paired[j].clone());
            }
            pairing = new_p;
            is_paired = new_i;
        }
    } else if pairing.len() > max_seqs {
        pairing.truncate(max_seqs);
        is_paired.truncate(max_seqs);
    }

    let mut deletions: HashMap<(i64, i64, i64), i64> = HashMap::new();
    for (&chain_id, chain_msa) in &msa_map {
        let cid = i64::from(chain_id);
        // Boltz 2.2.1 applies each row's deletion offsets to the preceding slice.
        let mut remaining = chain_msa.deletions.as_slice();
        for seq in &chain_msa.sequences {
            let sidx = i64::from(seq.seq_idx);
            remaining =
                &remaining[seq.del_start.min(remaining.len())..seq.del_end.min(remaining.len())];
            for d in remaining {
                let res_idx = i64::from(d.0);
                let delv = i64::from(d.1);
                deletions.insert((cid, sidx, res_idx), delv);
            }
        }
    }

    prepare_msa_arrays(
        tokens, &pairing, &is_paired, &deletions, &msa_map, &chain_ids,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_inner_tiny_matches_manual() {
        let token_asym_ids = [0_i64, 0_i64];
        let token_res_idxs = [0_i64, 1_i64];
        let token_asym_ids_idx = [0_i64, 0_i64];
        let pairing = ndarray::arr2(&[[0_i64], [1_i64]]);
        let is_paired = ndarray::arr2(&[[1_i64], [0_i64]]);
        let deletions: HashMap<(i64, i64, i64), i64> = HashMap::new();
        let msa_sequences = ndarray::arr2(&[[0_i64, 1_i64]]);
        // Row 0 needs index res_start + res_idx for seq 1, token res_idx 1 => 1 + 1 = 2
        let msa_residues = ndarray::arr2(&[[5_i64, 6_i64, 7_i64]]);
        let (msa, del, paired) = prepare_msa_arrays_inner(
            &token_asym_ids,
            &token_res_idxs,
            &token_asym_ids_idx,
            &pairing,
            &is_paired,
            &deletions,
            &msa_sequences,
            &msa_residues,
            1,
        );
        assert_eq!(msa[[0, 0]], 5);
        assert_eq!(msa[[1, 0]], 6);
        assert_eq!(msa[[0, 1]], 6);
        assert_eq!(msa[[1, 1]], 7);
        assert_eq!(paired[[0, 0]], 1);
        assert_eq!(paired[[0, 1]], 0);
        assert_eq!(del.sum(), 0);
    }

    #[test]
    fn a3m_taxonomy_headers_enable_cross_chain_pairing() {
        use crate::a3m::parse_a3m_str;
        use crate::structure_v2::{AtomV2Row, ChainRow, ResidueRow, StructureV2Tables};
        use rand::SeedableRng;

        // Two 2-residue protein chains A (AC) and B (DE) sharing OX=9606 and TaxID=511145 hits.
        let msa_a = parse_a3m_str(
            ">query_A\nAC\n>UniRef100_A1 OS=Human OX=9606\nAD\n>UniRef90_A2 TaxID=511145\nAE\n>unpaired_A\nAF\n",
            None,
        )
        .unwrap();
        let msa_b = parse_a3m_str(
            ">query_B\nDE\n>UniRef100_B1 TaxID=511145\nDF\n>UniRef100_B2 OS=Human OX=9606\nDG\n>unpaired_B\nDH\n",
            None,
        )
        .unwrap();

        let tid = |c: char| crate::boltz_const::prot_letter_to_token_id(c).unwrap() as i8;
        let structure = StructureV2Tables {
            atoms: vec![AtomV2Row {
                name: "CA".to_string(),
                coords: [0.0, 0.0, 0.0],
                is_present: true,
                bfactor: 0.0,
                plddt: 0.0,
            }],
            residues: vec![
                ResidueRow {
                    name: "ALA".into(),
                    res_type: tid('A'),
                    res_idx: 0,
                    atom_idx: 0,
                    atom_num: 1,
                    atom_center: 0,
                    atom_disto: 0,
                    is_standard: true,
                    is_present: true,
                },
                ResidueRow {
                    name: "CYS".into(),
                    res_type: tid('C'),
                    res_idx: 1,
                    atom_idx: 0,
                    atom_num: 1,
                    atom_center: 0,
                    atom_disto: 0,
                    is_standard: true,
                    is_present: true,
                },
                ResidueRow {
                    name: "ASP".into(),
                    res_type: tid('D'),
                    res_idx: 0,
                    atom_idx: 0,
                    atom_num: 1,
                    atom_center: 0,
                    atom_disto: 0,
                    is_standard: true,
                    is_present: true,
                },
                ResidueRow {
                    name: "GLU".into(),
                    res_type: tid('E'),
                    res_idx: 1,
                    atom_idx: 0,
                    atom_num: 1,
                    atom_center: 0,
                    atom_disto: 0,
                    is_standard: true,
                    is_present: true,
                },
            ],
            chains: vec![
                ChainRow {
                    name: "A".into(),
                    mol_type: 0,
                    sym_id: 0,
                    asym_id: 0,
                    entity_id: 0,
                    atom_idx: 0,
                    atom_num: 1,
                    res_idx: 0,
                    res_num: 2,
                    cyclic_period: 0,
                },
                ChainRow {
                    name: "B".into(),
                    mol_type: 0,
                    sym_id: 0,
                    asym_id: 1,
                    entity_id: 1,
                    atom_idx: 0,
                    atom_num: 1,
                    res_idx: 2,
                    res_num: 2,
                    cyclic_period: 0,
                },
            ],
            chain_mask: vec![true, true],
            coords: vec![[0.0, 0.0, 0.0]],
            ensemble: vec![],
            ensemble_atom_coord_idx: 0,
            bonds: vec![],
        };
        let mk_tok =
            |idx: i32, asym_id: i32, entity_id: i32, res_idx: i32, res_type: i8| TokenData {
                token_idx: idx,
                atom_idx: 0,
                atom_num: 1,
                res_idx,
                res_type: i32::from(res_type),
                res_name: "ALA".into(),
                sym_id: 0,
                asym_id,
                entity_id,
                mol_type: 0,
                center_idx: 0,
                disto_idx: 0,
                center_coords: [0.0; 3],
                disto_coords: [0.0; 3],
                resolved_mask: true,
                disto_mask: true,
                modified: false,
                frame_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                frame_t: [0.0; 3],
                frame_mask: true,
                cyclic_period: 0,
                affinity_mask: false,
            };
        let tokens = vec![
            mk_tok(0, 0, 0, 0, tid('A')),
            mk_tok(1, 0, 0, 1, tid('C')),
            mk_tok(2, 1, 1, 0, tid('D')),
            mk_tok(3, 1, 1, 1, tid('E')),
        ];
        let mut msas = HashMap::new();
        msas.insert(0, msa_a);
        msas.insert(1, msa_b);

        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let (_msa, _del, paired) =
            construct_paired_msa(&tokens, &structure, &msas, &mut rng, 16, 8, 16, false);
        // `paired` has shape `(n_tokens, n_rows)`:
        // col 0 = query (paired), cols 1 & 2 = OX=9606 & TaxID=511145 cross-chain paired hits.
        assert_eq!(paired[[0, 0]], 1);
        assert_eq!(paired[[2, 0]], 1);
        assert_eq!(paired[[0, 1]], 1);
        assert_eq!(paired[[2, 1]], 1);
        assert_eq!(paired[[0, 2]], 1);
        assert_eq!(paired[[2, 2]], 1);
        // Remaining unpaired rows are marked 0.
        assert_eq!(paired[[0, 3]], 0);
        assert_eq!(paired[[2, 3]], 0);
    }
}
