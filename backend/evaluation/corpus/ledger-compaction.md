# Ledger Compaction Notes

## Segment layout

The ledger stores records in immutable append-only segments. Each sealed segment carries a monotonically increasing identifier, a footer with a CRC32C checksum, and a sparse index from record key to byte offset. Writers append only to the active segment. Readers consult a manifest that names the active segment and every sealed segment that participates in replay. A sealed segment is never modified, which keeps recovery predictable: replay walks sealed segments in order and stops when it reaches a sequence number already covered by the latest checkpoint.

## Compaction policy

A background compactor merges sealed segments when at least eight segments are eligible. It copies live records into a fresh segment, fsyncs the new file, and publishes a new manifest with an atomic swap before it unlinks any old file. A reader therefore sees either the old manifest or the new one, never a half-written combination. Compaction may remove a log segment only after every record in it has a newer version in the active segment and the segment is older than the twelve-hour grace window; the delay protects slow readers that resolved the previous manifest just before the swap.

## Deleted records

Deletion is logical. A delete request writes a tombstone that contains the key and a deletion sequence number. The compactor preserves tombstones for seventy-two hours and then drops them only if a full checkpoint has advanced past their deletion sequence. A tombstone survives ordinary segment merging because replay must know that a key was removed; if a tombstone disappeared too early, an older value in a not-yet-rewritten segment could become visible again and resurrect the deleted key.

## Operational limits

Compaction is throttled to forty megabytes per second and pauses whenever observed read latency exceeds eighty milliseconds. Each run emits a summary with bytes reclaimed, segments merged, and retained tombstone count. Repeated compaction failures usually indicate a capacity problem: a full disk blocks both the temporary output file and the manifest swap, so retrying immediately is rarely useful.

## Boundaries

Checksums detect torn writes but do not replace manifest ordering. Segment identifiers are counters, not cryptographic commitments. Audit retention belongs to a separate export pipeline, so audit requirements must not be inferred from either the twelve-hour or seventy-two-hour windows described above.
