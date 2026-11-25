# Fair-share Quota Scheduler

## Token buckets

Each tenant owns a token bucket whose capacity is sixty seconds of its configured request rate. The bucket refills continuously and requests spend one token per unit of estimated work. A request that cannot pay its full estimate waits in a per-tenant queue; it is never partially admitted. Buckets are local to the scheduler shard, and a tenant that moves between shards receives a fresh bucket only after the old shard acknowledges a final balance.

## Borrowing and debt

A tenant that exhausts its bucket may borrow up to two minutes of future refill from a shared reserve. Every borrowed token is recorded in the tenant ledger, and the debt is repaid from the next refills before the tenant may borrow again. If a tenant with outstanding debt suddenly increases traffic, the scheduler first spends the borrowed allowance at the normal refill rate and then moves that tenant's remaining requests into the scavenger class, behind every tenant whose balance is non-negative. The tenant cannot borrow a second time until its ledger has shown a zero balance for one complete refill interval.

## Fairness

Schedulers use weighted round-robin across tenants with positive balances. A tenant with a larger configured share receives more turns, but no tenant may hold the dispatch lock for more than two milliseconds. Requests from the scavenger class run only when no regular queue is ready, and the scheduler promotes a scavenger request if it has waited longer than five minutes to avoid indefinite starvation.

## Observability

Each decision emits the tenant identifier, bucket balance, debt, queue class, and estimated work. Dashboards aggregate admitted work per second rather than request count, because request cost varies with payload size. Alerts fire when any tenant remains in the scavenger class for more than fifteen minutes.

## Limits

The reserve is a safety valve, not a capacity promise. Borrowing does not increase the cluster's total throughput, and a tenant with persistent debt should be given a lower configured rate rather than a larger burst. Administrative overrides bypass the ledger and are therefore excluded from fairness reports.
