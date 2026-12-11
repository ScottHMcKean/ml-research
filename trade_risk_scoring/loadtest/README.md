# Load test: your computer to Model Serving

This tool sends requests from your computer to the scoring endpoint. It uses the
same path as a production client: it makes an XML manifest, parses it, and sends
the keys and raw values. The endpoint gets the online features.

## Run the load test

1. Go to the folder: `cd trade_risk_scoring/loadtest`.
2. Run a ramp from 1 to 20 TPS:
   `uv run loadtest.py --profile <profile> --catalog <catalog> --steps 1,5,11,20 --duration 30`.
3. Optional: run a batch test with 500 declarations for each request:
   `uv run loadtest.py --profile <profile> --catalog <catalog> --batch 500 --steps 1 --duration 15`.

## How the tool works

- The tool sends requests at a fixed rate. It does not wait for responses. Thus
  a queue shows as latency, not as a lower rate.
- The tool uses your Databricks CLI profile (OAuth). It does not keep a token.
- The keys come from test rows. All their entities are in the feature tables.
- `--unseen-frac 0.2` gives new keys to 20% of the rows. This tests new entities.
- The tool writes the latency of each request to `loadtest_results.csv`.
- The tool measures the TCP connect time first. This time is approximately one
  network round trip.

## Results

Date: 20261204. Model v6. Of the requests, 20% use new entities. Small CPU
endpoint, scale-to-zero on, client near the endpoint region.

| Target TPS | Actual | Errors | P50 ms | P95 ms | P99 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 0 | 142 | 149 | 154 |
| 5 | 5.0 | 0 | 138 | 144 | 148 |
| 11 | 11.0 | 0 | 137 | 147 | 455 |
| 20 | 19.9 | 0 | 137 | 147 | 448 |
| 1 x 500 per batch | approximately 528 declarations/s | 0 | 159 | 167 | 169 |

Model v6: the test AUC is 0.743 and the test AUPRC is 0.460. The fraud base rate is
21.6%. Model v5 had label leakage. Its test AUC was 0.640.

## Read the latency correctly

The tool measures latency on the client. The value includes the network round
trip, TLS, the feature lookup and the score.

Example: a client with a round trip of 360 ms measured a P50 of 394 ms at 1 TPS.
This value is the round trip plus the same short server time.

To measure the latency that your users get, run the tool in your network.

The slides are in `../deck/`.
