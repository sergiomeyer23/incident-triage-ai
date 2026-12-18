# Database failover

If the primary postgres database is unreachable, first check whether the replica is healthy and replication lag is zero.

Promote the replica to primary only after confirming replication lag is zero. Promoting with lag loses committed transactions.

After promotion, point the application connection string at the new primary and restart the workers.

Never promote a replica while the old primary is still accepting writes. Split brain corrupts both copies.
