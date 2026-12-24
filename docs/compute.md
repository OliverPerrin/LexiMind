# Using less compute

What slowed past work in this repository, what fixed it, and how to run heavy jobs without
getting in the way of other work. The figures come from agent sessions, run logs and CI runs
between September and December 2026.

## Running heavy jobs

**Share the GPU through the queue.** `scripts/gpu_queue.py` starts a command after the card has
been idle for ten minutes, stops it within seconds when another process needs the card, and
starts it again later. Pass the lock files your other projects use; they are read, never held.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup python scripts/gpu_queue.py --log outputs/queue.log --lock ~/other-project/gpu.lock -- \
    python scripts/research.py merge-study run outputs/merge-study/v2 --device cuda &
```

Merge-study training resumes from a checkpoint at most two minutes old, so giving way is cheap.
The allocator setting matters: without it, memory grew to 11.3 GB during evaluation, and with
it the same work stayed near 5 GB.

**Run one CPU-heavy job at a time.** The TF-IDF fit used to take every core. Beside it, the test
suite took 92 seconds instead of 16, and training on the RTX 4070 machine ran 37% slower. It now
uses four processes, which was as fast as all ten on an M5.

**Check the whole path before a long run.** A 40-update run through training and evaluation takes
about 90 seconds and catches memory problems that otherwise appear at the end of the first run.

**Reuse finished arms.** In October one experiment retrained two arms that an earlier one had
already trained with the same seeds, data and settings. That was 48% of its GPU time. Extra seeds
are a better use of it.

**Keep long training off the laptop.** The M5 needed about 3.5 seconds per merge-study update and
the RTX 4070 about 0.27.

## Waiting less on commands

Agent sessions between October and December 2026 spent nearly half of their working time waiting
for a command or a helper agent. These habits remove the waits that were avoidable.

**Run all checks at once.** `python scripts/check.py` runs lint, formatting, types and the whole
test suite in parallel. It takes about 10 seconds on an M5, against 20 one after another.

**Look at website changes in the development server.** Keep `npm run dev` open in `web/` and
refresh the page. An edit shows in about 0.1 seconds. Rebuilding, restarting the server and
taking a scripted screenshot took 11 to 39 seconds each time. Build once at the end, before the
browser tests.

**Let long jobs report back.** Start training, deployments and CI waits in the background and act
when they finish. A fixed `sleep` waits its full time even when the job fails in the first second.

## Looked worthwhile, but was not

| Idea | Finding |
|---|---|
| Fixed microbatches of 16 or 32 | 22% to 91% more padding, and October's throughput was flat from 16 to 32 |
| Faster single tests | The slowest takes 3 seconds; slow runs were caused by other jobs |
| Importing PyTorch, Transformers and MLflow only when needed | Saves about 2 seconds a process, but touches many modules and the tests that patch them |
| Reusing SSH connections to the RTX 4070 machine | Connecting takes 0.3 seconds, less than a minute in total since October |
| Caching Playwright browsers in CI | The headless browser downloads in about 3 seconds |
| Dropping the unused T5 decoder | Saves 0.6 GB of GPU memory but almost no time, and changes the base fingerprint |
| Speeding up `field_baseline.py` | Its experiments are finished and its file is hash-pinned |
