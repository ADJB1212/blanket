use std::convert::Infallible;
use std::slice::ChunksExact;

use blanket_core::Image;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

use crate::metrics;

fn hash_chunks(packed: &[u8], width: usize) -> PyResult<ChunksExact<'_, u8>> {
    if width == 0 || !packed.len().is_multiple_of(width) {
        return Err(PyValueError::new_err("invalid packed hash width or buffer length"));
    }
    Ok(packed.chunks_exact(width))
}

fn hamming_distance(left: &[u8], right: &[u8]) -> usize {
    let (left_words, left_tail) = left.as_chunks::<8>();
    let (right_words, right_tail) = right.as_chunks::<8>();
    let words = left_words.iter().zip(right_words).map(|(&a, &b)| (u64::from_ne_bytes(a) ^ u64::from_ne_bytes(b)).count_ones() as usize);
    let tail = left_tail.iter().zip(right_tail).map(|(&a, &b)| (a ^ b).count_ones() as usize);
    words.chain(tail).sum()
}

fn use_early_exit(width: usize, limit: usize) -> bool {
    width > 8 && limit <= 64 && limit < width.saturating_mul(2)
}

#[inline]
fn distance_within<const EARLY_EXIT: bool>(left: &[u8], right: &[u8], limit: usize) -> Option<usize> {
    if !EARLY_EXIT {
        let distance = hamming_distance(left, right);
        return (distance <= limit).then_some(distance);
    }
    let (left_words, left_tail) = left.as_chunks::<8>();
    let (right_words, right_tail) = right.as_chunks::<8>();
    let mut distance = 0;
    for (&a, &b) in left_words.iter().zip(right_words) {
        distance += (u64::from_ne_bytes(a) ^ u64::from_ne_bytes(b)).count_ones() as usize;
        if distance > limit {
            return None;
        }
    }
    distance += left_tail.iter().zip(right_tail).map(|(&a, &b)| (a ^ b).count_ones() as usize).sum::<usize>();
    (distance <= limit).then_some(distance)
}

#[pyfunction]
pub(super) fn hash_nearest_neighbors(py: Python<'_>, query: &[u8], packed: &[u8], max_distance: usize) -> PyResult<Vec<(usize, usize)>> {
    let hashes = hash_chunks(packed, query.len())?;
    Ok(py.detach(|| {
        if max_distance == 0 {
            if let Ok(word) = <&[u8; 8]>::try_from(query) {
                return packed.as_chunks::<8>().0.iter().enumerate().filter(|&(_, hash)| hash == word).map(|(i, _)| (i, 0)).collect();
            }
            return hashes.enumerate().filter(|&(_, hash)| hash == query).map(|(i, _)| (i, 0)).collect();
        }
        if query.len() == 8 && hashes.len() >= 256 {
            let word = u64::from_ne_bytes(query.try_into().unwrap());
            nearest_words(word, packed.as_chunks::<8>().0, max_distance)
        } else if use_early_exit(query.len(), max_distance) {
            nearest_neighbors::<true>(query, hashes, max_distance)
        } else {
            nearest_neighbors::<false>(query, hashes, max_distance)
        }
    }))
}

fn nearest_words(query: u64, hashes: &[[u8; 8]], max_distance: usize) -> Vec<(usize, usize)> {
    // Appending positions in input order also resolves every distance tie.
    let mut buckets: [Vec<usize>; 65] = std::array::from_fn(|_| Vec::new());
    let mut count = 0;
    for (position, &hash) in hashes.iter().enumerate() {
        let distance = (query ^ u64::from_ne_bytes(hash)).count_ones() as usize;
        if distance <= max_distance {
            buckets[distance].push(position);
            count += 1;
        }
    }
    let mut matches = Vec::with_capacity(count);
    for (distance, bucket) in buckets.into_iter().enumerate() {
        matches.extend(bucket.into_iter().map(|position| (position, distance)));
    }
    matches
}

fn nearest_neighbors<const EARLY_EXIT: bool>(query: &[u8], hashes: ChunksExact<'_, u8>, max_distance: usize) -> Vec<(usize, usize)> {
    let mut matches: Vec<_> = hashes
        .enumerate()
        .filter_map(|(position, hash)| distance_within::<EARLY_EXIT>(query, hash, max_distance).map(|distance| (position, distance)))
        .collect();
    matches.sort_unstable_by_key(|&(position, distance)| (distance, position));
    matches
}

#[pyfunction]
pub(super) fn hash_group(py: Python<'_>, packed: &[u8], width: usize, max_distance: usize) -> PyResult<Vec<Vec<usize>>> {
    let hashes = hash_chunks(packed, width)?;
    Ok(py.detach(|| {
        if hashes.len() > 0 && max_distance >= width.saturating_mul(8) {
            return vec![(0..hashes.len()).collect()];
        }
        if max_distance == 0 {
            let mut groups = Vec::new();
            let mut indices = FxHashMap::default();
            indices.reserve(hashes.len().min(1024));
            for (position, hash) in hashes.enumerate() {
                let index = *indices.entry(hash).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[index].push(position);
            }
            return groups;
        }
        group_hashes(hashes, max_distance)
    }))
}

fn group_hashes<'a>(hashes: impl Iterator<Item = &'a [u8]>, max_distance: usize) -> Vec<Vec<usize>> {
    let capacity = hashes.size_hint().0.min(1024);
    let mut unique = Vec::with_capacity(capacity);
    let mut indices = FxHashMap::default();
    indices.reserve(capacity);
    let input_indices: Vec<_> = hashes
        .map(|hash| {
            *indices.entry(hash).or_insert_with(|| {
                let index = unique.len();
                unique.push(hash);
                index
            })
        })
        .collect();

    let mut group_by_hash: Vec<_> = (0..unique.len()).collect();
    drop(indices);
    if unique.first().is_some_and(|hash| hash.len() == 8) {
        let mut words: Vec<_> = unique.into_iter().map(|bytes| u64::from_ne_bytes(bytes.try_into().unwrap())).collect();
        if (1..=8).contains(&max_distance) && words.len() >= 256 {
            connect_words(&mut words, &mut group_by_hash, max_distance);
        } else {
            connect_word_pairs(&words, &mut group_by_hash, max_distance);
        }
    } else if max_distance > 0 && !unique.is_empty() {
        if use_early_exit(unique[0].len(), max_distance) {
            connect_hashes::<true>(&unique, &mut group_by_hash, max_distance);
        } else {
            connect_hashes::<false>(&unique, &mut group_by_hash, max_distance);
        }
    }

    collect_groups(&group_by_hash, input_indices.into_iter())
}

fn connect_word_pairs(words: &[u64], groups: &mut [usize], radius: usize) {
    connect((0..words.len()).rev().collect(), groups, |a, b| Ok::<_, Infallible>((words[a] ^ words[b]).count_ones() as usize <= radius)).unwrap();
}

fn connect_words(words: &mut [u64], groups: &mut [usize], radius: usize) {
    let varying = words.iter().fold(0, |mask, &word| mask | (word ^ words[0]));
    let width = varying.count_ones() as usize;
    if width <= radius {
        groups.fill(0);
        return;
    }
    // At most radius differences leave at least one of radius + 1 disjoint
    // bit ranges unchanged. Shortening a range only adds candidates.
    let parts = radius + 1;
    let bits = (width / parts).min(words.len().ilog2() as usize).min(16);
    // Dropping constant bits preserves distances and avoids empty partitions.
    if width < 64 {
        for word in words.iter_mut() {
            let mut mask = varying;
            let mut packed = 0;
            for i in 0..width {
                packed |= ((*word >> mask.trailing_zeros()) & 1) << i;
                mask &= mask - 1;
            }
            *word = packed;
        }
    }
    let buckets = 1 << bits;
    let bucket = |word: u64, part: usize| (word >> (part * width / parts)) as usize & (buckets - 1);
    let end = words.len();
    // Count potential pairs before allocating links. A few outliers can make
    // a nearly constant range look useful while leaving most keys identical.
    let budget = end.saturating_mul(if radius == 1 { 64 } else { end / 8 });
    let mut pairs = 0_usize;
    let mut counts = vec![0_usize; buckets];
    for part in 0..parts {
        counts.fill(0);
        for &word in words.iter() {
            let count = &mut counts[bucket(word, part)];
            pairs = pairs.saturating_add(*count);
            *count += 1;
            if pairs > budget {
                break;
            }
        }
        if pairs > budget {
            if radius == 1 {
                connect_single_bit(words, groups, width);
            } else {
                connect_word_pairs(words, groups, radius);
            }
            return;
        }
    }

    // Each partition stores the next indices followed by the bucket heads.
    let mut links = vec![end; (end + buckets) * parts];
    for (part, chain) in links.chunks_exact_mut(end + buckets).enumerate() {
        for (index, &word) in words.iter().enumerate() {
            chain[index] = std::mem::replace(&mut chain[end + bucket(word, part)], index);
        }
    }

    let mut frontier = Vec::new();
    for seed in 0..end {
        if groups[seed] != seed {
            continue;
        }
        frontier.push(seed);
        while let Some(current) = frontier.pop() {
            let word = words[current];
            for (part, chain) in links.chunks_exact_mut(end + buckets).enumerate() {
                let mut link = end + bucket(word, part);
                while chain[link] != end {
                    let candidate = chain[link];
                    if candidate > seed && groups[candidate] == candidate {
                        if (word ^ words[candidate]).count_ones() as usize > radius {
                            link = candidate;
                            continue;
                        }
                        groups[candidate] = seed;
                        frontier.push(candidate);
                    }
                    // Unlink assigned entries, including matches from other ranges.
                    chain[link] = chain[candidate];
                }
            }
        }
    }
}

fn connect_single_bit(words: &[u64], groups: &mut [usize], width: usize) {
    let mut remaining: FxHashMap<_, _> = words.iter().copied().zip(0..).collect();
    let mut frontier = Vec::new();
    for (seed, &word) in words.iter().enumerate() {
        if remaining.remove(&word).is_none() {
            continue;
        }
        frontier.push(word);
        while let Some(current) = frontier.pop() {
            for bit in 0..width {
                let neighbor = current ^ (1 << bit);
                if let Some(index) = remaining.remove(&neighbor) {
                    groups[index] = seed;
                    frontier.push(neighbor);
                }
            }
        }
    }
}

#[pyfunction]
pub(super) fn hash_cluster_images(
    py: Python<'_>, images: Vec<PyRef<'_, Image>>, packed: &[u8], max_distance: usize, metric: &str, min_score: f64,
) -> PyResult<Vec<Vec<usize>>> {
    let (hashes, tail) = packed.as_chunks::<8>();
    if !tail.is_empty() {
        return Err(PyValueError::new_err("invalid packed hash width or buffer length"));
    }
    if hashes.len() != images.len() {
        return Err(PyValueError::new_err("expected one 64-bit hash per image"));
    }
    let rasters: Vec<&Image> = images.iter().map(|image| &**image).collect();
    py.detach(|| {
        let mut by_size = FxHashMap::<_, Vec<_>>::default();
        for (index, &image) in rasters.iter().enumerate().rev() {
            metrics::validate_mode(image)?;
            metrics::validate_dimensions(image, metric)?;
            by_size.entry(image.size()).or_default().push(index);
        }
        let mut representatives: Vec<_> = (0..rasters.len()).collect();
        for remaining in by_size.into_values().filter(|group| group.len() > 1) {
            connect(remaining, &mut representatives, |current, candidate| -> PyResult<bool> {
                if (u64::from_ne_bytes(hashes[current]) ^ u64::from_ne_bytes(hashes[candidate])).count_ones() as usize > max_distance {
                    return Ok(false);
                }
                let a = rasters[current];
                let b = rasters[candidate];
                Ok(metrics::score(a, b, metric)? >= min_score && (metric != "ssimulacra2" || metrics::score(b, a, metric)? >= min_score))
            })?;
        }
        Ok(collect_groups(&representatives, 0..rasters.len()))
    })
}

fn collect_groups(representatives: &[usize], input_indices: impl Iterator<Item = usize>) -> Vec<Vec<usize>> {
    let mut groups = vec![Vec::new(); representatives.len()];
    for (position, index) in input_indices.enumerate() {
        groups[representatives[index]].push(position);
    }
    groups.retain(|group| !group.is_empty());
    groups
}

fn connect_hashes<const EARLY_EXIT: bool>(unique: &[&[u8]], group_by_hash: &mut [usize], max_distance: usize) {
    connect((0..unique.len()).rev().collect(), group_by_hash, |current, candidate| {
        Ok::<_, Infallible>(distance_within::<EARLY_EXIT>(unique[current], unique[candidate], max_distance).is_some())
    })
    .unwrap();
}

fn connect<E>(mut remaining: Vec<usize>, representatives: &mut [usize], mut matches: impl FnMut(usize, usize) -> Result<bool, E>) -> Result<(), E> {
    // Pop the earliest unassigned position as each component's representative.
    let mut frontier = Vec::new();
    while let Some(seed) = remaining.pop() {
        frontier.push(seed);
        while let Some(current) = frontier.pop() {
            let mut unmatched = 0;
            for index in 0..remaining.len() {
                let candidate = remaining[index];
                if matches(current, candidate)? {
                    representatives[candidate] = seed;
                    frontier.push(candidate);
                } else {
                    remaining[unmatched] = candidate;
                    unmatched += 1;
                }
            }
            if unmatched == 0 {
                return Ok(());
            }
            remaining.truncate(unmatched);
        }
    }
    Ok(())
}
