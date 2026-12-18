# Redis eviction

When redis memory is full and evictions spike, check which key pattern is growing before flushing anything.

Flush stale cache keys first, then raise maxmemory if the working set genuinely grew.

If evictions continue after raising maxmemory, look for a key leak: keys written without a TTL.
