use std::collections::HashMap;

use super::geometry::distance;
use crate::structure_v2::AtomV2Row;

/// Visits qualifying pairs in global atom-index order so relaxation sums forces reproducibly.
/// The indices are sorted and unique, and their coordinates have passed the finite check.
pub(super) fn for_each_close_pair(
    atoms: &[AtomV2Row],
    indices: &[usize],
    cutoff: f32,
    mut visit: impl FnMut(usize, usize, f32),
) {
    if indices.len() <= 32 {
        for (pos, &i) in indices.iter().enumerate() {
            for &j in &indices[pos + 1..] {
                let d = distance(atoms[i].coords, atoms[j].coords);
                if d < cutoff {
                    visit(i, j, d);
                }
            }
        }
        return;
    }

    // Keep cells large enough to include separations whose squared f32 distance underflows.
    let width = f64::from(cutoff.max(f32::MIN_POSITIVE.sqrt()));
    let cell = |i: usize| {
        atoms[i]
            .coords
            .map(|x| (f64::from(x) / width).floor() as i64)
    };
    let mut cells = HashMap::<[i64; 3], Vec<usize>>::with_capacity(indices.len());
    for &i in indices {
        cells.entry(cell(i)).or_default().push(i);
    }

    let adjacent = |v: i64| v.saturating_sub(1)..=v.saturating_add(1);
    let mut neighbors = Vec::new();
    for &i in indices {
        let [x, y, z] = cell(i);
        for cx in adjacent(x) {
            for cy in adjacent(y) {
                for cz in adjacent(z) {
                    if let Some(bucket) = cells.get(&[cx, cy, cz]) {
                        for &j in &bucket[bucket.partition_point(|&j| j <= i)..] {
                            let d = distance(atoms[i].coords, atoms[j].coords);
                            if d < cutoff {
                                neighbors.push((j, d));
                            }
                        }
                    }
                }
            }
        }
        neighbors.sort_unstable_by_key(|&(j, _)| j);
        for (j, d) in neighbors.drain(..) {
            visit(i, j, d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_match_all_pairs_including_order_and_cutoff() {
        let mut coords: Vec<[f32; 3]> = (0..180)
            .map(|i| {
                [
                    (i % 19) as f32 * 0.31 - 3.0,
                    (i % 11) as f32 * -0.32,
                    (i % 7) as f32 * 0.27,
                ]
            })
            .collect();
        coords.extend([
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [f32::MAX; 3],
            [f32::MAX; 3],
            [-f32::MAX; 3],
            [1e-30, 0.0, 0.0],
        ]);
        let atoms: Vec<_> = coords
            .into_iter()
            .map(|coords| AtomV2Row {
                coords,
                name: "C".into(),
                is_present: true,
                bfactor: 0.0,
                plddt: 0.0,
            })
            .collect();
        let indices: Vec<_> = (0..atoms.len())
            .filter(|&i| i >= 180 || i % 5 != 0)
            .collect();
        for cutoff in [1.0, 1.05, 1e-32, 0.0, f32::INFINITY] {
            let mut expected = Vec::new();
            for (pos, &i) in indices.iter().enumerate() {
                for &j in &indices[pos + 1..] {
                    let d = distance(atoms[i].coords, atoms[j].coords);
                    if d < cutoff {
                        expected.push((i, j, d));
                    }
                }
            }
            let mut found = Vec::new();
            for_each_close_pair(&atoms, &indices, cutoff, |i, j, d| found.push((i, j, d)));
            assert_eq!(found, expected);
        }
    }
}
