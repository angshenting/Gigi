# Windows-native BBA runbook

Step-by-step for unblocking full-strength BEN measurement (the parked
"Move 4d compounding-ceiling" item from `discussion.md`). Run on native
Windows; WSL2 cannot load the `EPBot64.dll` .NET Framework assembly that
BBA depends on.

The deliverable is a *number*: `BenchmarkFull-BBA` — our `PimcAgent(NNAgent(run12))`
vs `BenAgent` running with `BEN-21GF-ACE.conf` (BBA bidding-rollout +
BEN-internal PIMC declaring/defending) at n=1000, seed=42. Today's
deployment number against pure-NN BEN is **−0.17 IMP/deal [−0.54, +0.20]**;
the new measurement establishes how much further we are from the *real*
deployment opponent and whether any future strength work is detectable.

## Phase 0 — Environment (4–6h, mostly install pain)

1. **Boot to native Windows.** Make sure you can see `D:\dev\Gigi`
   (or wherever the repo is) from a regular `cmd.exe` / `powershell`,
   not from WSL.

2. **Install uv** if you don't already have it. From PowerShell:
   ```powershell
   winget install --id=astral-sh.uv -e
   ```
   Or, if winget isn't available:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Verify: `uv --version` (should be 0.4 or newer). uv handles Python
   version installs itself — no separate Python install needed.

3. **Sync the project env.** The existing `pyproject.toml` already
   declares `pythonnet>=3.0.5`, `tensorflow-intel==2.18.0` (the
   Windows-specific TF wheel), `numpy==1.26.4`, and pins Python to 3.12.
   From the repo root:
   ```powershell
   uv sync
   ```
   uv downloads CPython 3.12 itself if not already on the box, creates
   `.venv\`, and installs every dep listed in `pyproject.toml`. Activate
   it for subsequent steps:
   ```powershell
   .\.venv\Scripts\activate
   ```

4. **Install torch (not in pyproject).** Eval scripts load checkpoints
   with PyTorch; CPU build is fine for evaluation:
   ```powershell
   uv pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
   *(If `import torch` later complains about a CUDA/cuDNN mismatch with
   TensorFlow, this CPU-only torch is the right pin — TF 2.18 + torch
   GPU on Windows can fight over CUDA versions.)*

5. **Unblock the EPBot DLL.** Windows quarantines DLLs downloaded from
   the internet. In an admin PowerShell:
   ```powershell
   Get-ChildItem -Path .\bin\*.dll | Unblock-File
   ```
   (`src/bba/BBA.py:78` mentions this — it's a real failure mode.)

6. **Smoke-test pythonnet alone:**
   ```cmd
   python -c "import clr; print(clr.__version__)"
   ```
   If this errors with `Failed to initialize CLR`, install
   `Microsoft .NET Framework 4.8` (most modern Windows boxes already have
   it) and retry.

## Phase 1 — Smoke tests (30 min)

7. **Run the scout script:**
   ```cmd
   python -m rlbridge.scripts.scout_bba
   ```
   Expected output:
   ```
   OK   pythonnet (clr) imported
   OK   EPBot DLL loaded; version=...
   OK   BBABotBid produced bid='1S' for ['PASS','1H']
   OK   DDS solver instantiated: DDSolver (mode=1)
   OK   BEN models + Sample loaded from BEN-21GF-ACE.conf
   OK   BotBid (real Sample) produced opening bid=...
   OK   ALL SMOKE TESTS PASSED — proceed to apples-to-apples baseline replay.
   ```
   If a step fails, the script tells you which one and prints the
   underlying exception. Don't proceed past a `FAIL` until it's green —
   each later step compounds on the earlier ones.

   **Known gotcha — EPBot + Windows uptime ≥ 25 days.** If
   `EPBot DLL loaded; version=...` instead throws
   `System.OverflowException ... at EPBot64.EPBot.Class_Initialize_Renamed()`,
   the cause is *Windows uptime*, not the DLL or the install. EPBot64
   (BBA 8738) calls `CInt(GetTickCount())` during init; `GetTickCount()`
   returns a `UInt32` that overflows `Int32` after ~24.85 days
   (2^31 ms). **Fix: reboot Windows.** EPBot then works for the next
   ~24 days. Worth filing upstream (lorserker/ben) — real fix is
   `Environment.TickCount64`.

## Phase 2 — Apples-to-apples baseline (~1h)

This guards against silently measuring on Windows what Linux measured
differently. Cross-platform RNG drift (numpy/torch on Win vs Linux) can
shift the −0.17 baseline; you want to know how much before adding BBA.

8. **Replay the Linux `nn_only` baseline on Windows:**
   ```cmd
   python -m rlbridge.scripts.evaluate_vs_ben ^
     --checkpoint checkpoints_run12\model_iter_000049.pt ^
     --games 200 --pimc --ben-pimc --seed 42 ^
     > eval_run12_iter49_bfull_n200_windows.log 2>&1
   ```
   Acceptance: 95% CI overlaps the original `−0.17 [−0.54, +0.20]` (Linux
   re-eval at n=1000). At n=200 the SE roughly doubles to ~0.40, so
   anywhere in `[−0.97, +0.63]` is a passing platform-parity check.
   If it lands outside that band by more than 0.5 IMP, stop and
   investigate before proceeding — you're measuring something different.

## Phase 3 — Full-strength BEN B-full (~2h)

9. **Verify `_MockSampler` doesn't shortcut the BBA path.** Today's
   `BenAgent` (`rlbridge/engine/ben_agent.py:404-415`) hands BotBid a
   `_MockSampler()` that returns dummy HCP/shape and zeros for sample
   counts. With `BEN-21GF-ACE.conf` the relevant flags
   (`use_bba_rollout`, `pimc_use_declaring`, `pimc_use_defending`) want
   real sampling. Add temporary `verbose=True` to `_make_bot_bid` and
   the BBABotBid construction site you find via:
   ```cmd
   grep -n "_bbabot_instance" src\botbidder.py
   ```
   Run ONE deal with `evaluate_vs_ben.py --games 1` and confirm the log
   contains EPBot version printout and BBA convention loading. If it
   doesn't, the mock is short-circuiting BBA — **stop and fix
   `_MockSampler` to use the real `Sample` helper** before continuing.

10. **Run B-full at n=200 first** (smoke at the new config):
    ```cmd
    python -m rlbridge.scripts.evaluate_vs_ben ^
      --checkpoint checkpoints_run12\model_iter_000049.pt ^
      --games 200 --pimc --ben-pimc --seed 42 ^
      --ben-conf src\config\BEN-21GF-ACE.conf ^
      > eval_run12_iter49_bfull_n200_bba.log 2>&1
    ```
    Sanity: expect the IMP gap to be more negative than the `nn_only`
    baseline (BBA is stronger). If it's *more positive*, BBA isn't
    actually being invoked; revisit step 9.

11. **Run the real measurement at n=1000:**
    ```cmd
    python -m rlbridge.scripts.evaluate_vs_ben ^
      --checkpoint checkpoints_run12\model_iter_000049.pt ^
      --games 1000 --pimc --ben-pimc --seed 42 ^
      --ben-conf src\config\BEN-21GF-ACE.conf ^
      > eval_run12_iter49_bfull_n1000_bba.log 2>&1
    ```

## Decision gate

The number from step 11 establishes the *real* deployment delta.
Interpretation matrix:

- **−0.17 ± 0.30 IMP** (CI-overlapping with the nn_only baseline): BBA
  rollout doesn't add measurable strength to BEN at this measurement
  resolution. Surprising; means our `nn_only` baseline already
  approximates full-strength BEN. The compounding-ceiling problem
  in `discussion.md` line 1307 is partially relaxed — we *can* keep
  using `nn_only.conf` as the eval target.

- **−0.5 to −1.5 IMP**: BBA adds the expected ~0.5-1 IMP of strength.
  This is the "true" number; future strength work is now measurable
  against this target with SE ~0.18 at n=1000.

- **More negative than −2.0 IMP**: BBA dominates; gap to recover is
  larger than any single near-term lever. Pivot decision: either
  invest in environment rollback (Move 4c follow-up) to unblock PPO,
  or accept and document the absolute deployment ceiling.

## What this delivers

A single number — the IMP delta vs full-strength BEN — that tells us
whether (a) the existing player is closer to deployment-strength than
we thought (best case, makes the −0.17 baseline ~the real number), or
(b) there is a meaningful gap that future levers could close, and now
we have an instrument to measure them with.

Either outcome closes the open question raised by Move 4d's compounding
ceiling and lets us make the next strategy call from data instead of
inference.
