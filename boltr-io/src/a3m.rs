//! A3M MSA parsing aligned with `boltz.data.parse.a3m.parse_a3m`.
//!
//! Reference: `boltz-reference/src/boltz/data/parse/a3m.py` and `boltz.data.const` token order.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use flate2::read::GzDecoder;

use crate::boltz_const;

/// Layout matches Boltz `MSASequence` dtype fields (indices into flat `residues` / `deletions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct A3mSequenceMeta {
    pub seq_idx: i32,
    pub taxonomy_id: i32,
    pub res_start: usize,
    pub res_end: usize,
    pub del_start: usize,
    pub del_end: usize,
}

/// Boltz-style MSA after A3M parse (extracts numeric taxonomy IDs from headers when present; `-1` otherwise).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A3mMsa {
    pub residues: Vec<i32>,
    pub deletions: Vec<(i32, i32)>,
    pub sequences: Vec<A3mSequenceMeta>,
}

impl A3mMsa {
    pub(crate) fn validate_rows(&self) -> Result<()> {
        let query = self
            .sequences
            .first()
            .context("MSA contains no query row")?;
        let width = query.res_end.saturating_sub(query.res_start);
        anyhow::ensure!(width > 0, "empty or invalid MSA query row");
        for (idx, row) in self.sequences.iter().enumerate() {
            anyhow::ensure!(
                usize::try_from(row.seq_idx).ok() == Some(idx)
                    && row.res_end <= self.residues.len()
                    && row.res_end.checked_sub(row.res_start) == Some(width)
                    && row.del_start <= row.del_end
                    && row.del_end <= self.deletions.len(),
                "invalid MSA sequence index, alignment width, or offsets in row {idx}"
            );
        }
        Ok(())
    }
}

/// Read a Boltz CSV or A3M alignment, including gzip-compressed A3M.
pub fn parse_msa_path(path: &Path, max_seqs: Option<usize>) -> Result<A3mMsa> {
    let msa = if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
    {
        crate::msa_csv::parse_csv_path(path, max_seqs)?
    } else {
        parse_a3m_path(path, max_seqs)?
    };
    msa.validate_rows()?;
    Ok(msa)
}

fn residue_char_to_id(c: char) -> Result<i32> {
    let u = c.to_ascii_uppercase();
    boltz_const::prot_letter_to_token_id(u)
        .ok_or_else(|| anyhow!("unknown A3M residue letter: {c:?}"))
}

/// Boltz A3M/CSV alignment row → flat residues + deletion pairs (shared by `parse_csv*`).
pub fn parse_alignment_sequence_line(line: &str) -> Result<(Vec<i32>, Vec<(i32, i32)>)> {
    let mut residue = Vec::new();
    let mut deletion = Vec::new();
    let mut count: i32 = 0;
    let mut res_idx: i32 = 0;

    for c in line.chars() {
        if c != '-' && c.is_lowercase() {
            count += 1;
            continue;
        }
        let tid = residue_char_to_id(c)?;
        residue.push(tid);
        if count > 0 {
            deletion.push((res_idx, count));
            count = 0;
        }
        res_idx += 1;
    }

    Ok((residue, deletion))
}

/// Deduplication key: remove gaps, uppercase (Boltz `visited` set).
pub fn msa_sequence_dedup_key(line: &str) -> String {
    line.chars()
        .filter(|&c| c != '-')
        .collect::<String>()
        .to_uppercase()
}

/// Extract a positive NCBI/UniRef numeric taxonomy ID from an A3M FASTA header line.
///
/// Recognizes explicit taxonomy annotations (`OX=`, `TaxID=`, `tax_id=`, `taxonomy=`, `taxon=`,
/// `taxid:`, `taxid|`) at token boundaries while ignoring accessions, bitscores, and numeric
/// ColabFold query labels (`>101`). Returns `-1` when no valid positive taxonomy ID is present.
pub fn extract_a3m_taxonomy_id(header: &str) -> i32 {
    let body = header.trim().strip_prefix('>').unwrap_or(header.trim());
    if body.is_empty() {
        return -1;
    }
    let bytes = body.as_bytes();
    const PREFIXES: &[&str] = &[
        "ox=",
        "taxid=",
        "tax_id=",
        "taxonomy=",
        "taxon=",
        "taxid:",
        "taxid|",
    ];

    let lower = body.to_ascii_lowercase();
    for prefix in PREFIXES {
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(prefix) {
            let start = search_from + rel;
            let at_boundary = start == 0
                || matches!(
                    bytes[start - 1],
                    b' ' | b'\t' | b'|' | b';' | b',' | b'/' | b'(' | b'['
                );
            let digits_start = start + prefix.len();
            if at_boundary && digits_start < bytes.len() {
                let digits_end = bytes[digits_start..]
                    .iter()
                    .take_while(|b| b.is_ascii_digit())
                    .count()
                    + digits_start;
                let ends_cleanly = digits_end > digits_start
                    && (digits_end == bytes.len()
                        || matches!(
                            bytes[digits_end],
                            b' ' | b'\t' | b'|' | b';' | b',' | b'/' | b')' | b']'
                        ));
                if ends_cleanly {
                    if let Ok(id) = body[digits_start..digits_end].parse::<i32>() {
                        if id > 0 {
                            return id;
                        }
                    }
                }
            }
            search_from = start + 1;
        }
    }
    -1
}

/// Parse A3M from any buffered line iterator (no `>` line consumed before start).
pub fn parse_a3m_lines<I>(lines: I, max_seqs: Option<usize>) -> Result<A3mMsa>
where
    I: Iterator<Item = std::io::Result<String>>,
{
    let mut visited: HashSet<String> = HashSet::new();
    let mut sequences = Vec::new();
    let mut residues: Vec<i32> = Vec::new();
    let mut deletions: Vec<(i32, i32)> = Vec::new();

    let mut seq_idx: i32 = 0;
    let mut expect_seq = false;
    let mut current_taxonomy_id: i32 = -1;

    for line in lines {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('>') {
            current_taxonomy_id = extract_a3m_taxonomy_id(line);
            expect_seq = true;
            continue;
        }
        if !expect_seq {
            continue;
        }
        expect_seq = false;

        let str_seq = msa_sequence_dedup_key(line);
        if !visited.insert(str_seq) {
            continue;
        }

        let (residue, deletion) = parse_alignment_sequence_line(line)?;

        let res_start = residues.len();
        let res_end = res_start + residue.len();
        let del_start = deletions.len();
        let del_end = del_start + deletion.len();

        sequences.push(A3mSequenceMeta {
            seq_idx,
            // Query sequence (row 0) is paired structurally by position, matching CSV/Boltz.
            taxonomy_id: if seq_idx == 0 {
                -1
            } else {
                current_taxonomy_id
            },
            res_start,
            res_end,
            del_start,
            del_end,
        });
        residues.extend(residue);
        deletions.extend(deletion);

        seq_idx += 1;
        if max_seqs.is_some_and(|m| (seq_idx as usize) >= m) {
            break;
        }
    }

    Ok(A3mMsa {
        residues,
        deletions,
        sequences,
    })
}

/// Read `.a3m` or `.a3m.gz` from disk (Boltz-compatible).
pub fn parse_a3m_path(path: &Path, max_seqs: Option<usize>) -> Result<A3mMsa> {
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));

    if is_gz {
        let f = File::open(path).with_context(|| path.display().to_string())?;
        let dec = GzDecoder::new(f);
        let r = BufReader::new(dec);
        parse_a3m_lines(r.lines(), max_seqs)
    } else {
        let f = File::open(path).with_context(|| path.display().to_string())?;
        let r = BufReader::new(f);
        parse_a3m_lines(r.lines(), max_seqs)
    }
}

/// Parse A3M from an in-memory string (tests / embedded fixtures).
pub fn parse_a3m_str(content: &str, max_seqs: Option<usize>) -> Result<A3mMsa> {
    parse_a3m_lines(content.lines().map(|l| Ok(l.to_string())), max_seqs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msa_file_dispatch_reads_plain_and_gzip_a3m() {
        use std::io::Write;
        let tmp = tempfile::tempdir().unwrap();
        let plain = tmp.path().join("input.a3m");
        let gzip = tmp.path().join("input.a3m.gz");
        let data = ">q\nAC\n>hit\nAdD\n";
        std::fs::write(&plain, data).unwrap();
        let mut gz = flate2::write::GzEncoder::new(
            File::create(&gzip).unwrap(),
            flate2::Compression::fast(),
        );
        gz.write_all(data.as_bytes()).unwrap();
        gz.finish().unwrap();
        let expected = parse_a3m_str(data, None).unwrap();
        for path in [plain, gzip] {
            assert_eq!(parse_msa_path(&path, None).unwrap(), expected);
        }
    }

    #[test]
    fn parses_simple_block_and_dedupes() {
        let raw = ">q\nACDEF\n>hit1\nACDEF\n>hit2\nAC-EK\n";
        let m = parse_a3m_str(raw, None).unwrap();
        assert_eq!(
            m.sequences.len(),
            2,
            "duplicate row dropped; query + AC-EK hit"
        );
        // Gaps (`-`) are stored as token `-` (id 1), same as Python.
        assert_eq!(m.residues.len(), 10);
    }

    #[test]
    fn lowercase_inserts_deletion_annotation() {
        let raw = ">q\nAbcDE\n";
        let m = parse_a3m_str(raw, None).unwrap();
        assert_eq!(m.sequences.len(), 1);
        assert_eq!(m.residues.len(), 3);
        assert_eq!(m.deletions, vec![(1_i32, 2_i32)]);
    }

    #[test]
    fn extracts_taxonomy_ids_from_uniref_and_ncbi_headers_without_false_positives() {
        assert_eq!(
            extract_a3m_taxonomy_id(
                ">UniRef100_P12345 Some protein OS=Homo sapiens OX=9606 GN=FOO"
            ),
            9606
        );
        assert_eq!(
            extract_a3m_taxonomy_id(">UniRef90_Q9Y261 Cluster TaxID=511145 RepID=ABC"),
            511145
        );
        assert_eq!(
            extract_a3m_taxonomy_id(">tr|A0A001|taxid|10090|desc"),
            10090
        );
        assert_eq!(extract_a3m_taxonomy_id(">hit;taxon=7227;len=50"), 7227);
        // Numeric ColabFold query labels and bitscores must NOT be misparsed as taxonomy IDs.
        assert_eq!(extract_a3m_taxonomy_id(">101"), -1);
        assert_eq!(
            extract_a3m_taxonomy_id(
                ">UniRef100_A0A133UX46\t147\t0.375\t1.579E-37\t10\t121\t127\t310\t415\t618"
            ),
            -1
        );
        assert_eq!(extract_a3m_taxonomy_id(">hit OX=0"), -1);
        assert_eq!(extract_a3m_taxonomy_id(">hit FOOBOX=9606"), -1);

        let raw = concat!(
            ">query OX=9606\nACDE\n",
            ">UniRef100_A OS=Human OX=9606\nACDF\n",
            ">UniRef90_B TaxID=511145\nACDG\n",
            ">UniRef100_C\t120\t0.5\nACDH\n",
        );
        let m = parse_a3m_str(raw, None).unwrap();
        assert_eq!(m.sequences.len(), 4);
        assert_eq!(m.sequences[0].taxonomy_id, -1); // query always -1
        assert_eq!(m.sequences[1].taxonomy_id, 9606);
        assert_eq!(m.sequences[2].taxonomy_id, 511145);
        assert_eq!(m.sequences[3].taxonomy_id, -1);
    }
}
