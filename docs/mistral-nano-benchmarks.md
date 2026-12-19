# Mistral 5 Nano on two Arc Pro B70s

Measured 2026-12-19 on the LAI desktop GPUs from AI Box. These are direct
HTTP requests to the isolated full-VRAM NemoChonkXe2 server. The original
[stock and modified engine trials](findings.md#2026-12-19--mistral-5-nano-stock-and-full-vram-trials)
cover the build, model revision and host memory savings. The
[reproduction commands](../host-setup/README.md#mistral-context-and-concurrency-benchmarks)
leave the model registry and production routes unchanged.

## How much does context cost?

Each row starts with a new synthetic inventory containing three random
six-digit codes spread across the text. The second request appends a coding
task to the same conversation. First token includes streamed reasoning.
The follow-up rate is a client-side estimate over 512 generated tokens,
including reasoning. The server was already loaded. Results are a single
sample per size with two slots and a shared 1 GB KV pool.

| Prompt tokens | Codes in order | First token, uncached | Effective input tokens/s | First token, follow-up | Follow-up tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7,538 | 3/3 | 1.93 s | 3,905 | 98 ms | 84.3 |
| 15,723 | 3/3 | 3.98 s | 3,948 | 86 ms | 88.7 |
| 32,107 | 3/3 | 7.98 s | 4,021 | 103 ms | 86.5 |
| 64,875 | 3/3 | 17.02 s | 3,810 | 95 ms | 82.8 |
| 130,411 | 3/3 | 37.26 s | 3,499 | 108 ms | 83.4 |

Effective input speed divides prompt tokens by time to first token. It
includes tokenization, scheduling and the first decode step. Every initial
request reported zero cached tokens. Each follow-up reused the entire
original prompt and processed just 26 fresh tokens. A long prompt is most
expensive when the client rebuilds or invalidates the prefix. The direct
follow-ups arrived immediately, before other work could evict those tokens.
This test measures retrieval of marked values. It does not establish code
quality or reasoning accuracy across an entire repository.

## Concurrent requests

A single loaded model served up to 16 simultaneous HTTP clients. Its 16-slot
configuration used a 1 GB shared KV pool and the same 131,072-token per-request
limit. Each width ran two synchronized waves of 50-token coding prompts. All
86 responses hit the 512-token cap. These measure generation speed rather than
the number of completed coding tasks. No prefix tokens were reused.

The third wave at each width used independent 4,039-token inventories.
All 43 clients returned their own assigned code. No preemptions were reported.

| Clients | Combined tokens/s | Per-client decode tokens/s | Slowest first token, short | Wave duration | Recall | Slowest first token, 4K |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 89.9 | 91.5 | 111 ms | 5.70 s | 1/1 | 1.03 s |
| 2 | 135.3 | 68.7 | 148 ms | 7.57 s | 2/2 | 1.83 s |
| 4 | 237.6 | 60.4 | 173 ms | 8.62 s | 4/4 | 3.80 s |
| 8 | 379.7 | 48.4 | 246 ms | 10.79 s | 8/8 | 7.25 s |
| 12 | 465.3 | 39.5 | 280 ms | 13.21 s | 12/12 | 11.45 s |
| 16 | 490.4 | 31.2 | 353 ms | 16.71 s | 16/16 | 16.17 s |

Combined throughput averages the two waves, dividing generated tokens by
wall time from first client start to last completion in each wave. Per-client
decode is the median streaming rate after the first token. Wave duration is
the mean time for all clients to receive 512 tokens each. These definitions
explain why multiplying the median by the client count gives a slightly
different rate. Slowest first token is the maximum observed, not a percentile.

- **Interactive work.** Start at four active workers. At eight the server
  delivered 4.2 times the single-client throughput, but the slowest fresh 4K
  prompt took 7.25 seconds to start. Stagger large prompts and reserve room
  for the user and coordinator.
- **Background work.** Twelve clients achieved 95% of the 16-client throughput.
  Adding four more raised throughput by 5.4% while reducing median per-client
  decode by 21%. The last of 16 fresh 4K prompts waited over 16 seconds.
- **Capacity.** The 1 GB pool held 170,368 token positions in total. Dividing
  evenly gives 10,648 positions per client at 16 clients before allowing for
  output, page rounding and other active history. Budget using the sum of
  live histories and output reservations. Sixteen slots cannot each hold
  128K simultaneously.

Sampled peak system RAM rose by 4,062 MiB over idle. Per-card peak use was
27,737 and 29,800 MiB including display and other allocations. No IDE tasks,
compilation jobs or actual agent worktrees were launched by these requests.
