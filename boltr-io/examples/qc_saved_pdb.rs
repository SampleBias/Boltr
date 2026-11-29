//! Evaluate saved protein predictions against their processed topology without running a predictor.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use boltr_io::{
    read_structure_v2_npz_path, relax_structure, sha256_file, validate_structure_qc, QcReport,
    QcThresholds, StructureV2Tables,
};
use serde_json::{json, Value};

fn checked_range(start: i32, size: i32, limit: usize) -> Result<Range<usize>> {
    let start = usize::try_from(start)?;
    let end = start
        .checked_add(usize::try_from(size)?)
        .context("invalid topology span")?;
    ensure!(end <= limit, "topology span out of bounds");
    Ok(start..end)
}

fn apply_pdb(s: &mut StructureV2Tables, pdb: &str) -> Result<Vec<usize>> {
    let mut expected = HashMap::new();
    let mut covered = HashSet::new();
    ensure!(s.chain_mask.len() == s.chains.len(), "invalid chain mask");
    for (chain, _) in s.chains.iter().zip(&s.chain_mask).filter(|(_, &on)| on) {
        ensure!(chain.mol_type == 0, "a protein-only topology is required");
        ensure!(
            chain.name.len() == 1 && chain.name.is_ascii(),
            "PDB chain IDs must be one ASCII character"
        );
        for r in checked_range(chain.res_idx, chain.res_num, s.residues.len())? {
            let residue = &s.residues[r];
            for i in checked_range(residue.atom_idx, residue.atom_num, s.atoms.len())? {
                let atom = &s.atoms[i];
                if !atom.is_present {
                    continue;
                }
                let key = (
                    chain.name.clone(),
                    residue.res_idx + 1,
                    residue.name.clone(),
                    atom.name.trim().to_owned(),
                );
                ensure!(
                    covered.insert(i) && expected.insert(key, i).is_none(),
                    "ambiguous topology atom {i}"
                );
            }
        }
    }
    let mut coords = Vec::new();
    let mut indices = Vec::new();
    let mut models = 0;
    for (row, line) in pdb.lines().enumerate() {
        if line.starts_with("MODEL ") {
            models += 1;
            ensure!(
                models == 1 && coords.is_empty(),
                "multiple PDB models are ambiguous"
            );
        }
        if !line.starts_with("ATOM  ") && !line.starts_with("HETATM") {
            continue;
        }
        ensure!(
            line.is_ascii() && line.len() >= 54,
            "malformed PDB atom line {}",
            row + 1
        );
        ensure!(
            &line[16..17] == " " && &line[26..27] == " ",
            "unsupported alternate location or insertion code on PDB line {}",
            row + 1
        );
        let key = (
            line[21..22].to_owned(),
            line[22..26].trim().parse::<i32>()?,
            line[17..20].trim().to_owned(),
            line[12..16].trim().to_owned(),
        );
        let index = expected
            .remove(&key)
            .with_context(|| format!("unexpected or duplicate PDB atom {key:?}"))?;
        let xyz = [
            line[30..38].trim().parse()?,
            line[38..46].trim().parse()?,
            line[46..54].trim().parse()?,
        ];
        ensure!(
            xyz.iter().all(|v: &f32| v.is_finite()),
            "nonfinite PDB coordinate for {key:?}"
        );
        indices.push(index);
        coords.push(xyz);
    }
    if let Some(missing) = expected.keys().next() {
        bail!(
            "{} required atoms missing from the PDB, including {missing:?}",
            expected.len()
        );
    }
    ensure!(!coords.is_empty(), "PDB has no mapped atoms");
    s.apply_predicted_atom_coords_by_atom_indices(&coords, &indices);
    Ok(indices)
}

fn summary(r: &QcReport) -> Value {
    json!({
        "passed": r.passed, "failure_reasons": r.fail_reasons, "coordinate_error": r.coordinate_error,
        "chains": r.chain_count, "residues": r.residue_count, "radius_of_gyration": r.radius_of_gyration,
        "issue_counts": {
            "missing_backbone_atoms": r.missing_backbone_atoms.len(),
            "failed_backbone_bonds": r.backbone_bond_distances.iter().filter(|d| !d.passed).count(),
            "failed_peptide_bonds": r.peptide_bond_distances.iter().filter(|d| !d.passed).count(),
            "failed_ca_ca_distances": r.ca_ca_distances.iter().filter(|d| !d.passed).count(),
            "chain_breaks": r.detected_chain_breaks.len(), "steric_clashes": r.steric_clashes.len(),
            "failed_omega_torsions": r.omega_torsions.iter().filter(|t| !t.passed).count()
        }
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [topology, pdb] = &args[..] else {
        bail!("usage: qc_saved_pdb PROCESSED_STRUCTURE.npz PREDICTION.pdb")
    };
    let mut s = read_structure_v2_npz_path(topology)?;
    let atoms = apply_pdb(&mut s, &std::fs::read_to_string(pdb)?)?;
    let thresholds = QcThresholds::default();
    let label = pdb.display().to_string();
    let before = validate_structure_qc(&s, &label, thresholds, false, false);
    let original: Vec<_> = atoms.iter().map(|&i| s.atoms[i].coords).collect();
    let outcome = (!before.passed && before.coordinate_error.is_none())
        .then(|| relax_structure(&mut s, thresholds));
    let attempted = outcome.as_ref().is_some_and(|r| r.attempted);
    let after = validate_structure_qc(&s, &label, thresholds, attempted, false);
    let squared: f64 = atoms
        .iter()
        .zip(original)
        .map(|(&i, old)| {
            s.atoms[i]
                .coords
                .iter()
                .zip(old)
                .map(|(&x, y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>()
        })
        .sum();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "topology":topology, "topology_sha256":sha256_file(topology)?, "pdb":pdb, "pdb_sha256":sha256_file(pdb)?,
            "atoms_mapped":atoms.len(), "before":summary(&before), "after":summary(&after),
            "relaxation_attempted":attempted, "relaxation_fixed":attempted && after.passed,
            "iterations":outcome.as_ref().map_or(0, |o|o.iterations),
            "max_displacement_angstrom":outcome.as_ref().map_or(0., |o|o.max_displacement),
            "rms_displacement_angstrom":(squared / atoms.len() as f64).sqrt()
        }))?
    );
    Ok(())
}

#[test]
fn identity_mapping_accepts_reordering_and_rejects_duplicate_or_missing_atoms() {
    let mut topology = boltr_io::structure_v2_single_ala();
    topology.chains[0].name = "A".into();
    for (atom, name) in topology.atoms.iter_mut().zip(["N", "CA", "C", "O", "CB"]) {
        atom.name = name.into();
    }
    let pdb = boltr_io::structure_v2_to_pdb(&topology, None);
    let mut rows: Vec<_> = pdb.lines().filter(|r| r.starts_with("ATOM")).collect();
    rows.reverse();
    assert_eq!(
        apply_pdb(&mut topology, &rows.join("\n")).unwrap(),
        vec![4, 3, 2, 1, 0]
    );
    rows.push(rows[0]);
    assert!(apply_pdb(&mut topology, &rows.join("\n")).is_err());
    assert!(apply_pdb(&mut topology, &rows[1..5].join("\n")).is_err());
}
