# End-Term Project Guide

*Meta-Learning for Wireless Systems*

End-Term Submission Guide | GitHub Submission

---

## 1. What Are You Building?

You will build a neural network that learns how to adapt quickly to new wireless environments using only a few examples. Instead of training a new model from scratch every time the environment changes, your meta-trained model will generalize and adapt efficiently.

> **Goal:** Train a model across many wireless environments (tasks), so that at test time it can adapt to a brand-new unseen environment using only 5–10 labelled examples.

You will pick **ONE** wireless task to focus on:

- **Channel Estimation** — given some pilot signals, predict the channel (H)
- **Localization** — given channel measurements, predict where the user is
- **Signal Classification** — classify a received signal into its modulation type

---

## 2. Where and How to Submit

Push everything to your GitHub repository. Inside your project folder, create a folder called `end_term`. That is your submission folder.

Your folder must look like this:

```
your-project-folder/
└── end_term/
    ├── README.md          ← must have this
    ├── requirements.txt   ← list of Python packages
    ├── generate_data.py   ← script to create your dataset
    ├── train.py           ← trains your meta-learning model
    ├── test.py            ← runs the model on new tasks
    └── results/
        ├── plot_loss.png
        └── plot_comparison.png
```

> Keep the structure clean and flat. The goal is that anyone can clone the repo, run three commands, and reproduce your results.

---

## 3. Your README.md

The README is the primary reference for understanding and running your project. Write it clearly so anyone can follow it without prior context. It must include the following parts:

### Part 1 — What did you build?

2–3 sentences. Which task did you choose? Which meta-learning method? What does your model do?

### Part 2 — How to set it up

Give exact commands. Copy-paste friendly. Like this:

```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo/end_term
pip install -r requirements.txt
```

### Part 3 — How to generate data

```bash
python generate_data.py
```

Then explain in 2–3 sentences: What does this script create? How many tasks? What format?

### Part 4 — How to train

```bash
python train.py
```

Mention key settings: learning rate, number of tasks, number of shots.

### Part 5 — How to test

```bash
python test.py
```

Mention what output/numbers will be printed.

### Part 6 — Your results

A small table comparing your meta-learning model vs a basic model. Example:

| Method | 5-shot Error | 20-shot Error |
|---|---|---|
| Basic model (from scratch) | −7 dB | −13 dB |
| Your MAML model | −14 dB | −20 dB |

Replace with your actual numbers. Lower error = better for NMSE. Lower distance = better for localization.

---

## 4. What Code to Write

You only need three scripts. Here is what each one should do:

### generate_data.py — Make your dataset

Create synthetic wireless tasks using NumPy. A task = one wireless environment with different settings (SNR, number of paths, noise level).

> Each task must have:
> - `X_support` and `Y_support` → a few examples for adaptation (5–10 samples)
> - `X_query` and `Y_query` → more examples to evaluate on (50–100 samples)
>
> Make at least: **100 training tasks**, **20 test tasks**
>
> Save everything to a `.npy` or `.npz` file.

Example: for channel estimation, X = pilot observations, Y = true channel H. Vary SNR across tasks.

### train.py — Meta-train your model

This is the main script. Implement MAML (or Reptile — both are acceptable). Here is the idea in plain English:

> **MAML in plain English:**
>
> - Step 1: Start with a shared set of weights (θ)
> - Step 2: For each task in the batch:
>   - Do a few gradient steps on the support set → get adapted weights θ'
> - Step 3: Update θ so that starting from θ and doing those few steps gives good results on the query set
> - Step 4: Repeat for many iterations
>
> **Reptile (simpler alternative):**
>
> - Step 1: Start with θ
> - Step 2: For each task, run a few gradient steps → get θ'
> - Step 3: Nudge θ toward θ' (no second-order gradients needed!)

Also train a baseline model in the same script: a regular network trained from scratch on each test task's support set for 200 steps. You will compare this against your meta-learning model.

### test.py — Evaluate on new tasks

Load your trained model. For each of the 20 test tasks:

1. Take the support set and do 5 gradient steps (adaptation)
2. Evaluate on the query set
3. Record the error

Print the average error over all 20 test tasks. Also print the baseline average for comparison.

---

## 5. Two Plots You Must Make

Save both plots to the `results/` folder.

> **Plot 1 — Training Loss Curve**
>
> - X-axis: meta-training iteration
> - Y-axis: loss value
>
> Just show that your loss is going down. That means training is working.

> **Plot 2 — MAML vs Baseline Comparison**
>
> - X-axis: number of adaptation steps (or number of support shots: 5, 10, 20)
> - Y-axis: error (NMSE or position error)
>
> Show two lines: one for MAML, one for the baseline. MAML should reach lower error faster.

Use matplotlib. Make sure your plots have a title, axis labels, and a legend. That is all you need.

---

## 6. Suggested Work Plan

| Phase | What to do |
|---|---|
| Phase 1 | Set up environment, write `generate_data.py`, verify tasks load correctly |
| Phase 2 | Write and test the baseline model (train from scratch, measure error) |
| Phase 3 | Implement MAML or Reptile in `train.py`, get meta-training running |
| Phase 4 | Write `test.py`, generate both plots, fill in results table in README |
| Phase 5 | Clean up code, write README, push to GitHub, run through checklist |

> If you find MAML difficult to implement, Reptile is a valid alternative — it achieves similar results without requiring second-order gradients.

---

## 7. How You Will Be Graded

| What | Marks | Criteria |
|---|---|---|
| README is complete and clear | 25 | All 6 parts present, commands work |
| Data generation script works | 15 | `generate_data.py` runs without errors |
| Meta-learning model implemented | 30 | MAML or Reptile loop is correct |
| Results: MAML beats baseline | 20 | Plot 2 shows clear improvement |
| Both plots saved in `results/` | 10 | Labelled, readable, correct content |

> **Bonus (+10 marks):** Compare MAML and Reptile side by side in Plot 2

---

## 8. Tips and Things to Watch Out For

| ✓ DO | ✗ DON'T |
|---|---|
| Keep your neural network small — 3 layers, 64 neurons each is enough | Use the query set during adaptation — it is only for testing |
| Use Adam optimizer for both inner and outer loops | Use 100+ inner loop steps — 3 to 5 steps is the right amount |
| Print loss every 10 iterations so you know training is working | Push large data files to GitHub — generate them with the script |
| Test your data generation FIRST before touching the model | Hardcode file paths — use `os.path.join()` so it works on any machine |

If your meta-learning loss is not going down after 100 iterations, try: lowering the inner learning rate to `0.01`, or using Reptile instead of MAML.

---

## 9. Final Checklist Before Submitting

- [ ] `end_term/` folder is in the right place on GitHub
- [ ] `README.md` has all 6 parts
- [ ] `pip install -r requirements.txt` works
- [ ] `python generate_data.py` runs without errors
- [ ] `python train.py` runs and prints loss
- [ ] `python test.py` prints error for MAML and baseline
- [ ] `results/plot_loss.png` is saved
- [ ] `results/plot_comparison.png` is saved
- [ ] README has a results table with actual numbers
- [ ] No large files committed (`.npy` files > 50MB should be in `.gitignore`)

---

**Start with the data script, get it working, then build from there.**

*Reach out to your mentor team if you get stuck on any step.*
