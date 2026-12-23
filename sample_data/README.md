# Sample data

Everything here is **fictional** and was written for this repository. Larkfield Robotics does not exist.

| File | Contents |
|---|---|
| `employee-handbook.pdf` | 6 pages: leave, illness, remote work, expenses |
| `r2-user-manual.pdf` | 7 pages: technical data, installation, safety, fault codes |
| `support-warranty-policy.pdf` | 4 pages: support plans, warranty, returns |
| `questions.json` | 47 questions: 40 answerable, 1 with conflicting sources, 6 that should be refused |
| `build_sample_data.py` | Creates the files above and checks each evidence quote against its page |
| `run_benchmark.py` | Runs the benchmark through the API |

The manual and the policy give different warranty periods **on purpose**, to test conflicting sources.

The questions were drafted with an AI assistant. The script checks that each quote is on its page; it
cannot check that a question is well written.
