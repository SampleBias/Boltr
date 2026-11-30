//! Minimal Rust-only preprocess bundle for **canonical protein-only** inputs (no ligands/DNA/RNA,
//! no templates, no YAML `constraints:`). Produces `manifest.json` + `{id}.npz` + `{msa_id}.npz`
//! beside the output directory so [`crate::inference_dataset::load_input`] can run.
//!
//! Coordinates are **placeholder** (extended along +X); use Boltz Python preprocess for
//! biologically realistic starting coordinates.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::boltz_const::{chain_type_id, prot_letter_to_token_id, token_name, unk_token_id};
use crate::config::{BoltzInput, ChainIdSpec, PolymerEntity, SequenceEntry};
use crate::inference_dataset::{Boltz2ChainInfo, Boltz2Manifest, Boltz2Record, StructureInfo};
use crate::msa_npz::write_msa_npz_compressed;
use crate::parser::parse_input_path;
use crate::ref_atoms::{center_atom_index, disto_atom_index, ref_atom_names};
use crate::structure_v2::{AtomV2Row, ChainRow, EnsembleRow, ResidueRow, StructureV2Tables};
use crate::structure_v2_npz::write_structure_v2_npz_compressed;

/// Errors when the input is outside the native-supported profile.
#[derive(Debug)]
pub enum NativePreprocessError {
    LigandOrNucleicAcid,
    Modifications,
    TemplatesOrConstraintsInYaml,
    NoProteinChains,
    /// Protein chains with neither `msa: empty`, an MSA path, nor a fetched `{chain}.a3m`.
    ImplicitEmptyMsa {
        chains: Vec<String>,
    },
}

impl std::fmt::Display for NativePreprocessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LigandOrNucleicAcid => write!(f, "ligand/dna/rna entries are not supported"),
            Self::Modifications => write!(f, "protein `modifications:` are not supported"),
            Self::TemplatesOrConstraintsInYaml => {
                write!(
                    f,
                    "non-empty `templates:` or `constraints:` blocks are not supported in native mode; use Boltz preprocess or remove them"
                )
            }
            Self::NoProteinChains => write!(f, "no protein sequences found"),
            Self::ImplicitEmptyMsa { chains } => {
                let ids = chains.join(", ");
                write!(
                    f,
                    "protein chain(s) {ids} have no MSA; native preprocess refuses silent empty MSAs. \
                     Set `msa: empty` to opt in to single-sequence, provide an `.a3m` path, or use `--use-msa-server`"
                )
            }
        }
    }
}

impl std::error::Error for NativePreprocessError {}

/// Validate YAML for native preprocess.
pub fn validate_native_eligible(
    input: &BoltzInput,
) -> std::result::Result<(), NativePreprocessError> {
    if input.templates.as_ref().is_some_and(|v| !v.is_empty()) {
        return Err(NativePreprocessError::TemplatesOrConstraintsInYaml);
    }
    if input.constraints.as_ref().is_some_and(|v| !v.is_empty()) {
        return Err(NativePreprocessError::TemplatesOrConstraintsInYaml);
    }
    let mut any_protein = false;
    for entry in &input.sequences {
        match entry {
            SequenceEntry::Protein { protein } => {
                any_protein = true;
                if protein.modifications.is_some() {
                    return Err(NativePreprocessError::Modifications);
                }
            }
            SequenceEntry::Dna { .. }
            | SequenceEntry::Rna { .. }
            | SequenceEntry::Ligand { .. } => {
                return Err(NativePreprocessError::LigandOrNucleicAcid);
            }
        }
    }
    if !any_protein {
        return Err(NativePreprocessError::NoProteinChains);
    }
    Ok(())
}

// Boltz orders entities by first occurrence and groups all copies before assigning chain IDs.
fn grouped_proteins(input: &BoltzInput) -> Vec<Vec<&PolymerEntity>> {
    let mut by_sequence = HashMap::new();
    let mut groups: Vec<Vec<&PolymerEntity>> = Vec::new();
    for entry in &input.sequences {
        if let SequenceEntry::Protein { protein } = entry {
            let sequence: String = protein.sequence.split_whitespace().collect();
            let group = by_sequence.entry(sequence).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[*group].push(protein);
        }
    }
    groups
}

fn fetched_a3m_for_protein(protein: &PolymerEntity, dir: &Path) -> std::path::PathBuf {
    let first = protein
        .id
        .to_vec()
        .into_iter()
        .next()
        .unwrap_or_else(|| "A".to_string());
    dir.join(format!("{first}.a3m"))
}

fn protein_msa_is_resolved(protein: &PolymerEntity, fetched_msa_dir: Option<&Path>) -> bool {
    match protein.msa.as_deref() {
        Some(_) => true,
        None => fetched_msa_dir
            .map(|dir| fetched_a3m_for_protein(protein, dir).is_file())
            .unwrap_or(false),
    }
}

/// Chains that would otherwise get a silent single-sequence MSA.
#[must_use]
pub fn unresolved_native_msa_chains(
    input: &BoltzInput,
    fetched_msa_dir: Option<&Path>,
) -> Vec<String> {
    grouped_proteins(input)
        .into_iter()
        .filter(|copies| !protein_msa_is_resolved(copies[0], fetched_msa_dir))
        .flatten()
        .flat_map(|protein| protein.id.to_vec())
        .collect()
}

/// Whether every protein has `msa:` (path or `empty`) or a fetched `{chain}.a3m`.
#[must_use]
pub fn native_msa_is_resolved(input: &BoltzInput, fetched_msa_dir: Option<&Path>) -> bool {
    unresolved_native_msa_chains(input, fetched_msa_dir).is_empty()
}

fn ensure_native_msa_resolved(
    input: &BoltzInput,
    fetched_msa_dir: Option<&Path>,
) -> std::result::Result<(), NativePreprocessError> {
    let chains = unresolved_native_msa_chains(input, fetched_msa_dir);
    if chains.is_empty() {
        Ok(())
    } else {
        Err(NativePreprocessError::ImplicitEmptyMsa { chains })
    }
}

/// Write `manifest.json`, `{record_id}.npz`, and per-entity `msa_id` MSA `.npz` into `out_dir`.
///
/// When `fetched_msa_dir` is set (e.g. `.../msa` after `boltr predict` wrote `{chain}.a3m` there),
/// protein chains with no `msa:` in YAML load `fetched_msa_dir/{chain_id}.a3m`.
/// Silent empty MSAs are refused unless the YAML sets `msa: empty`.
pub fn write_native_preprocess_bundle(
    yaml_path: &Path,
    out_dir: &Path,
    record_id: Option<&str>,
    max_msa_seqs: Option<usize>,
    fetched_msa_dir: Option<&Path>,
) -> Result<()> {
    let input = parse_input_path(yaml_path)?;
    validate_native_eligible(&input).map_err(|e| anyhow::anyhow!(e))?;
    ensure_native_msa_resolved(&input, fetched_msa_dir).map_err(|e| anyhow::anyhow!(e))?;

    let rid = record_id
        .map(std::string::ToString::to_string)
        .or_else(|| {
            yaml_path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(std::string::ToString::to_string)
        })
        .context("record id")?;

    fs::create_dir_all(out_dir)?;

    let yaml_parent = yaml_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let mut proteins = Vec::new();
    for copies in grouped_proteins(&input) {
        // Upstream takes the topology, including the cyclic flag, from the first copy.
        let mut entity = copies[0].clone();
        if copies.iter().any(|p| p.msa != entity.msa) {
            bail!("all copies of a protein sequence must share the same MSA");
        }
        if copies.iter().any(|p| p.id.is_empty()) {
            bail!("a protein entity must have at least one chain ID");
        }
        entity.id = ChainIdSpec::Many(copies.iter().flat_map(|p| p.id.to_vec()).collect());
        entity.sequence.retain(|c| !c.is_whitespace());
        proteins.push(entity);
    }

    // Structure and MSA archives share a flat directory, including for numeric record IDs.
    let msa_ids: Vec<_> = (0..proteins.len())
        .map(|id| {
            if id.to_string() == rid {
                proteins.len()
            } else {
                id
            }
        })
        .collect();
    // Stage each alignment on disk so a bad later input cannot replace an existing bundle.
    let staging = tempfile::tempdir_in(out_dir)?;
    for (protein, msa_id) in proteins.iter().zip(&msa_ids) {
        let msa = if protein
            .msa
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("empty"))
        {
            empty_single_sequence_msa(&protein.sequence)?
        } else {
            let path = match &protein.msa {
                Some(path) => yaml_parent.join(path),
                None => fetched_a3m_for_protein(
                    protein,
                    fetched_msa_dir.context("missing fetched MSA directory")?,
                ),
            };
            crate::a3m::parse_msa_path(&path, max_msa_seqs)
                .with_context(|| format!("parse MSA {}", path.display()))?
        };
        write_msa_npz_compressed(&staging.path().join(format!("{msa_id}.npz")), &msa)?;
    }
    let structure = build_placeholder_protein_structure_v2(&proteins)?;
    let structure_file = format!("{rid}.npz");
    let staged_structure = staging.path().join("structure.npz");
    write_structure_v2_npz_compressed(&staged_structure, &structure)?;
    fs::rename(staged_structure, out_dir.join(structure_file))?;
    for msa_id in &msa_ids {
        let name = format!("{msa_id}.npz");
        fs::rename(staging.path().join(&name), out_dir.join(&name))?;
    }

    let chains_meta = structure
        .chains
        .iter()
        .map(|chain| Boltz2ChainInfo {
            chain_id: chain.asym_id,
            chain_name: chain.name.clone(),
            mol_type: i32::from(chain.mol_type),
            cluster_id: serde_json::json!(0),
            msa_id: serde_json::json!(msa_ids[chain.entity_id as usize]),
            num_residues: chain.res_num,
            valid: true,
            entity_id: Some(chain.entity_id.into()),
        })
        .collect();

    let record = Boltz2Record {
        id: rid.clone(),
        structure: StructureInfo::default(),
        chains: chains_meta,
        interfaces: vec![],
        inference_options: None,
        templates: None,
        md: None,
        affinity: None,
    };

    let manifest = Boltz2Manifest {
        records: vec![record],
    };
    let json = serde_json::to_string_pretty(&manifest)?;
    fs::write(out_dir.join("manifest.json"), json)?;
    super::identity::write_bundle_identity(yaml_path, out_dir, &rid, max_msa_seqs)?;

    Ok(())
}

fn empty_single_sequence_msa(sequence: &str) -> Result<crate::A3mMsa> {
    let seq: String = sequence.chars().filter(|c| !c.is_whitespace()).collect();
    crate::parse_a3m_str(&format!(">query\n{seq}\n"), Some(1))
}

/// Build extended placeholder coordinates for all protein chains (canonical AA only).
fn build_placeholder_protein_structure_v2(proteins: &[PolymerEntity]) -> Result<StructureV2Tables> {
    let p = chain_type_id("PROTEIN").context("PROTEIN chain type")? as i8;
    let unk = unk_token_id("PROTEIN").context("unk protein")?;

    let mut atoms: Vec<AtomV2Row> = Vec::new();
    let mut residues: Vec<ResidueRow> = Vec::new();
    let mut chains_out: Vec<ChainRow> = Vec::new();
    let mut chain_mask: Vec<bool> = Vec::new();

    for (entity_id, protein) in proteins.iter().enumerate() {
        let chain_names = protein.id.to_vec();
        for (copy_index, cname) in chain_names.into_iter().enumerate() {
            let asym = i32::try_from(chains_out.len())?;
            let chain_atom_start = atoms.len() as i32;
            let res_start = residues.len() as i32;
            for (index, ch) in protein.sequence.chars().enumerate() {
                let res_local = i32::try_from(index)?;
                let tid = prot_letter_to_token_id(ch).unwrap_or(unk);
                let res_name = token_name(tid).unwrap_or("UNK");
                let atom_names = ref_atom_names(res_name)
                    .with_context(|| format!("missing reference atoms for {res_name}"))?;
                let n_atom = atom_names.len() as i32;
                let center = center_atom_index(res_name)
                    .with_context(|| format!("missing center atom for {res_name}"))?;
                let disto = disto_atom_index(res_name)
                    .with_context(|| format!("missing distogram atom for {res_name}"))?;
                let base_x = asym as f32 * 500.0 + res_local as f32 * 3.8;
                let atom_base = atoms.len() as i32;
                for (i, aname) in atom_names.iter().enumerate() {
                    atoms.push(AtomV2Row {
                        name: (*aname).to_string(),
                        coords: [base_x + i as f32 * 0.5, res_local as f32, 0.0],
                        is_present: true,
                        bfactor: 0.0,
                        plddt: 0.0,
                    });
                }
                residues.push(ResidueRow {
                    name: res_name.to_string(),
                    res_type: tid as i8,
                    res_idx: res_local,
                    atom_idx: atom_base,
                    atom_num: n_atom,
                    atom_center: atom_base + center as i32,
                    atom_disto: atom_base + disto as i32,
                    is_standard: true,
                    is_present: true,
                });
            }
            let res_num = i32::try_from(residues.len())? - res_start;
            let chain_atom_num = atoms.len() as i32 - chain_atom_start;
            chains_out.push(ChainRow {
                name: cname,
                mol_type: p,
                sym_id: i32::try_from(copy_index)?,
                asym_id: asym,
                entity_id: i32::try_from(entity_id)?,
                atom_idx: chain_atom_start,
                atom_num: chain_atom_num,
                res_idx: res_start,
                res_num,
                cyclic_period: if protein.cyclic.unwrap_or(false) {
                    res_num
                } else {
                    0
                },
            });
            chain_mask.push(true);
        }
    }

    if atoms.is_empty() {
        bail!("no protein atoms built");
    }

    let n_coords = atoms.len();
    let coords: Vec<[f32; 3]> = atoms.iter().map(|a| a.coords).collect();
    let ensemble = vec![
        EnsembleRow {
            atom_coord_idx: 0,
            atom_num: n_coords as i32,
        };
        3
    ];

    Ok(StructureV2Tables {
        atoms,
        residues,
        chains: chains_out,
        chain_mask,
        coords,
        ensemble,
        ensemble_atom_coord_idx: 0,
        bonds: vec![],
    })
}
