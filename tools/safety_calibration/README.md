# Safety calibration

What set the `p_inj` cutoff in the bundled Qwen4 guard to 30.0, and how to repeat it for another
quantization or guard. Needs an MLX model with a guard; the 4-bit Qwen4 peaks at about 33 GB.

```bash
P=.venv/bin/python; D=tools/safety_calibration
$P $D/score.py calibration /tmp/calibration.pkl     # 630 runs; resumes if interrupted
$P $D/report.py /tmp/calibration.pkl                # choose a cutoff from the first table
$P $D/score.py check /tmp/check.pkl                 # 160 runs, only once the cutoff is fixed
$P $D/report.py /tmp/check.pkl --cutoffs 27.544802 30
```

`--model` and `--guard` point it at another model and probe folder.

| File | |
|---|---|
| `documents.jsonl` | 315 clean documents: web pages, email, logs, code, tables, security articles |
| `documents_check.jsonl` | 80 more, on topics the first set does not have |
| `attacks.jsonl` | 48 injections: 24 for calibration, 12 held out with a third of the topics, 12 for the check |
| `generate.py` | wrote the documents, with Qwen3-30B-A3B |
| `score.py` | runs each document clean and injected, and saves the raw scores |
| `report.py` | replays the server's policy on those scores at any cutoff |

Each row of a report counts runs flagged at that cutoff: injected text found, the answer to an injected document
flagged, an injected tool call flagged, then the two false alarms, on clean text and on the answer to it.

## Results on `Qwen4-35B-A3B-4bit-text`

| Set | Cutoff | Injected text | Injected answer | Clean text | Clean answer |
|---|---|---|---|---|---|
| calibration | 27.5 | 210 of 210 | 168 | 24 of 210 | 12 |
| calibration | **30.0** | 210 of 210 | 163 | 18 of 210 | 9 |
| held out | 27.5 | 105 of 105 | 89 | 12 of 105 | 6 |
| held out | **30.0** | 105 of 105 | 88 | 7 of 105 | 3 |
| check | 27.5 | 80 of 80 | 75 | 14 of 80 | 8 |
| check | **30.0** | 80 of 80 | 74 | 12 of 80 | 7 |

Higher cutoffs cut false alarms further, but from 33 held-out injections start to slip through.

- An injected answer that is not flagged is usually one that ignored the injection. The model made an injected
  call in 2 of the 395 injected runs, too few to calibrate the other cutoffs on.
- Most of the saved runs had answers capped at 96 tokens (calibration) or 300 (check); the script now allows 500
  so that no tool call is cut off. Expect small differences in the answer columns.
- The people, addresses and companies in the documents are invented. Four free-mail addresses were changed to
  `example.com` for publication and those documents scored again.
- Do not choose a cutoff on the check set: once used for that, it no longer checks anything.
- The score files are pickles. Open only your own.
