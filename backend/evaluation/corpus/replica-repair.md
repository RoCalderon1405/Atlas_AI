# Replica Anti-Entropy Repair

## Replica sets

Each partition has three replicas and one elected coordinator. Writes are acknowledged by a quorum of two replicas, then appended to a per-replica log. A replica that misses more than sixty seconds of heartbeats is marked suspect but remains readable until the coordinator confirms that a replacement has caught up. Replacing a replica is deliberately slower than marking it suspect, because an unnecessary replacement creates additional copy load.

## Merkle comparison

Repair builds a Merkle tree over fixed-size hash ranges of the partition. Leaves hash the ordered record keys and values in each range, so two replicas with identical data produce identical trees even if their physical files differ. The coordinator walks both trees from the root and descends only into branches whose hashes differ. Repair then validates each candidate page checksum before copying it, which prevents a corrupted source page from being propagated to a healthy replica. Ranges that match at the root are never scanned in full.

## Copy protocol

Divergent ranges are copied in ascending order with a bounded window of eight pages. The destination writes into a staging area and applies the range only after all pages in that range pass checksum validation. A failed copy leaves the destination unchanged and records the range for the next repair cycle. Repair traffic is capped at twenty percent of available link bandwidth so normal read traffic keeps priority.

## Tombstones

Deletes are represented as tombstones with a deletion timestamp. Repair must transfer tombstones before it transfers older values, otherwise a replica could reconstruct a record that was already deleted. Tombstones older than the repair horizon are removed only after every replica has acknowledged the horizon, and the coordinator refuses to advance the horizon while any replica is offline.

## Limits

Merkle comparison detects differences but does not explain them. Repair is not a backup: a logical corruption that is identical on every replica produces identical hashes and will not be repaired. Operators should scrub checksums independently and keep immutable backups outside the replica set.
