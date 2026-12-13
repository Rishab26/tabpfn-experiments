# TabPFN experiments

Entries for the Prior Labs advent challenges, one folder per door. Each folder is
self-contained: its own README, `Makefile`, pinned requirements, code and results.

| Door | Challenge | Entry | Question |
|---|---|---|---|
| 01 · 1 Dec | **Go Big with TabPFN-4**: put the 10M-row context to work | [`day-01-go-big-with-tabpfn-4/`](day-01-go-big-with-tabpfn-4/) | What do 10 million rows buy you? Hard-drive failures (Backblaze) and flight delays (US DOT), 100k → 10M rows, vs TabPFN-3.5 and LightGBM |

## Running an entry

```bash
cd day-01-go-big-with-tabpfn-4
make setup && make estimate && make all
```

See each folder's README for data sources, API keys and cost.
