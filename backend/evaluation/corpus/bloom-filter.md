# Bloom Filter Configuration

## Structure

A membership filter allocates a bit array of m bits and uses k independent hash functions. Inserting a key sets k bits; a lookup checks the same k positions. The expected false-positive rate depends on bits per key and the number of hash functions, not on the absolute size of the array. Configuration is stored beside the segment so that readers never guess parameters from the current deployment defaults.

## Read path

A positive membership result is only a hint: the read path confirms every positive against the record index before returning data, while a negative result can skip the lookup entirely because the filter never emits false negatives. This contract lets the filter stay small even when the index is large. Callers must not treat a positive as proof of presence, and they must not cache a negative after the segment has been replaced.

## False positives

When observed false positives exceed five percent, operators can lower the rate without rebuilding the whole index by attaching a second filter with independent seeds and querying both filters before the record lookup. The combined check rejects a key unless both filters report a positive. A full rebuild remains the correct choice when the bits-per-key target itself changes, because layered filters consume additional memory and eventually erase the savings of the original array.

## Rebuilds

Filters are rebuilt from the segment index after a merge. A rebuild compares the reported key count against the index count and aborts if the difference exceeds one percent, which usually indicates a partially read input file. Rebuild progress is checkpointed every million keys so a restart does not begin from zero.

## Limits

The filter accelerates absence checks but does not reduce index storage. It cannot answer range queries, and it offers no ordering guarantees. Hash collisions are expected and are not an error condition; only the configured false-positive budget matters.
