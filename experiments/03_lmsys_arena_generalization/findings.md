# Does the learned router generalize beyond MT-Bench? (work in progress)

**Question.** Does the MiniLM+LogReg complexity classifier trained on MT-Bench generalize to real user conversations from LMSYS Chatbot Arena, or did it overfit to MT-Bench's narrow category structure?

**Status.** Script ran but did not finish cleanly: exit 1 (12.3s).

**What was tried.** Load ~1000 prompts from lmsys/lmsys-chat-1m (first turn only, English-filtered, dedup). Since Arena has no 'complexity' label, derive a proxy from the model-tier that won the pairwise comparison (GPT-4-class win -> harder, small-model win or tie -> easier) following RouteLLM's labeling strategy. Train MiniLM+LogReg on MT-Bench (as in exp 02), evaluate on the Arena proxy labels. Also train on Arena and evaluate on MT-Bench for the reverse direction. Report AUC in both directions plus a confusion-matrix breakdown by prompt length bucket.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.

```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Generating train split:   0%|          | 0/80 [00:00<?, ? examples/s]
Generating train split: 100%|██████████| 80/80 [00:00<00:00, 2076.23 examples/s]
ERROR: insufficient data: mtbench=80, arena=0
Traceback (most recent call last):
  File "/tmp/portfolio-agent/llm-inference-router/experiments/03_lmsys_arena_generalization/run_experiment.py", line 389, in <module>
    main()
  File "/tmp/portfolio-agent/llm-inference-router/experiments/03_lmsys_arena_generalization/run_experiment.py", line 310, in main
    raise RuntimeError(
RuntimeError: insufficient data: mtbench=80, arena=0
```
