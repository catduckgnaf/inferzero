# Coding standards

How inferzero's code is written. The rules that every change must pass are in [AGENTS.md](../AGENTS.md) and
[CONTRIBUTING.md](../CONTRIBUTING.md) section 2. This page adds how the code looks and where things go, so a pull
request reads like the rest of the engine. When a file does something differently, follow the file.

## C++ (the engine, `zero/`, `src/`, `tools/`)

- **C++20.** Built with MSVC on Windows (`build.ps1`) and g++ on Linux (`build.sh`). Both must build every change.
- **2 spaces, no tabs, lines up to 120 characters,** comments included. `tests\test_style.ps1` checks the lines a
  branch adds (not the ones it only moves); what cannot be wrapped is listed in `tests/style_exceptions.txt`.
- **The Engine class is split into parts:** `zero/engine_*.h` files included inside the class body (`engine.h`'s map
  in AGENTS.md). A new model or feature gets a part of its own, not more lines in `engine.h`.
- **Where code goes:**
  - code only for discrete cards or XMX in `zero/xe2/` and kernel files of its own; a GPU kind's measured defaults in
    `zero/xe2/engine_xe2.h`, a section per kind (until the shared layer's per-kind catalogs replace it);
  - multi-GPU code in `zero/mgpu/` and `zero/kernels/tp.cl`;
  - the iGPU path stays bit-identical when such code is added.
- **Messages on stderr go through the log** (`src/log.h`): `LOG_ERR` / `LOG_WRN` / `LOG_INF` / `LOG_DBG`, never
  `fprintf(stderr)`. A line another program reads (`progress:`) goes through `zlog::raw`.
- **Errors:** a refused shape or option throws `std::runtime_error` with a message saying what was refused and why. A
  Level Zero call goes through `CL_CHECK` / `ZE_CHECK`. Never launch a kernel on a buffer that may be missing or too
  small: check first (`decode_w8` is the example).
- **No work on the hot path that isn't needed:** no string building or map lookups per launch. A plan is computed once
  per weight and shape class and kept on the weight.

## Names say what a thing holds

- **A file's, folder's or function's name says what it holds,** and its contents stay inside that name (the user,
  2026-11-30). A part that grows past its name is split or renamed when the change happens, not left with a
  comment explaining the mismatch.
- **One kind of thing a file:** one GPU kind's defaults, one model family's layers, one kernel family. A file that mixes
  kinds (every GPU's defaults in a folder named for one) is the shared GEMM layer's to split (design-shared-gemm.md
  section 6).

## Switches

- **Every behaviour a user may want to change is an `ARC_*` environment variable, read once:**
  `static const int e = getenv("ARC_X") ? atoi(getenv("ARC_X")) : -1;`, with −1 meaning "the default for this GPU kind".
- **A new form is opt-in** until a card measures a gain. Only then does it become that GPU kind's default, in
  `zero/xe2/engine_xe2.h`, with the measurement in the comment next to it.
- **Every new switch is listed:** run `scripts\gen-switch-list.ps1` (it writes `src/arc_switches.h`;
  `tests/test_switch_list.ps1` checks it). A switch a user may set goes into `scripts/options.tsv` too.
- **A switch that changes the numbers says so** in its comment and the CHANGELOG, with its KL.

## Kernels (`zero/kernels/*.cl`, OpenCL C)

- **Compiled through OpenCL, run through Level Zero** (`zero/clrt.h`). A kernel file builds from its part and the parts
  before it (`KernelParts`), so a change in one part reaches the kernels after it.
- **Work-group sizes:**
  - a kernel launched without a local size (`run(..., nullptr)`) gets the driver's suggestion, shrunk until it divides
    the grid, so it must not depend on `get_local_size()` beyond size-agnostic loops;
  - a kernel whose local memory is laid out per sub-group gets an explicit size.
- **Barriers in the same control flow for every work-item:** never inside a branch some work-items skip. A hung
  kernel on an iGPU freezes the screen (lessons, section 12).
- **No register spills on any GPU family, as each family's driver counts them.** The engine's warning ("kernel X
  spills N bytes per thread") is the driver's own count, and it is the gate: the laptop's driver for Xe-LPG, the kit's
  spill scan from contributors for the others. ocloc's offline count is only a first filter: its compiler and options
  differ from what users run, and users' drivers report spills on every family ([spills.md](spills.md)).
- **Exactness:**
  - a fused kernel claimed bit-identical to its unfused chain must be, checked by `tools/gemm_check`;
  - `-cl-mad-enable` turns a multiply and an add from two kernels into one fma, so a fused add reads its stored operand
    back (lessons, sections 12-13).
- **New GEMM work goes to the shared GEMM layer's design** ([design-shared-gemm.md](design-shared-gemm.md)): a new
  kernel is a strategy or a fusion rule chosen per GPU kind, never one more parallel path.

## Comments

- **Say why, not what:** the reason, the measurement that set a value (the card, the model, the numbers), and the issue
  or audit that asked for it, e.g. `(4 B60s ran out of memory at 49.1 GiB a GPU, 47 ran; PR #100)`.
- **A short comment inside a statement goes in parentheses:** `// (the last stage's GPU, ...)`.
- **The top of each file says what it holds and why.**
- **A comment the change makes wrong is updated in the same change.**

## Scripts

- **No Python anywhere:** tools in C++, PowerShell or bash.
- **PowerShell works the same in Windows PowerShell 5.1 and PowerShell 7** (`tests/test_ps_compat.ps1`). Watch 5.1's
  traps:
  - a filtered list of one item unrolls;
  - `ConvertFrom-Json` sends an array as one object;
  - variable names ignore case;
  - a second `-match` resets `$Matches`;
  - `$ErrorActionPreference = "Stop"` ends on a child's stderr.
- **Text files:** written as UTF-8 without a BOM, with `\n` line ends
  (`[IO.File]::WriteAllText($p, $s, (New-Object Text.UTF8Encoding $false))`), and read with `-Encoding UTF8`.
- **Bash** for Linux (`.sh` beside its `.ps1`, the two kept the same), with no heredocs in what we run.
- **Temporary files go to a temp folder,** never into the repository. Every GPU test runs through
  `bench/gpu_guard.ps1` / `.sh`.

## Tests and proof

- **A change that should keep the numbers keeps them bit for bit:** `runz --dump-logits` before and after,
  `tests/gemm_golden.ps1`.
- **A change that moves them** stays within KL 0.015 against the f32 reference (`tools/ref_forward.cpp`,
  `runz --kl-ref`), over a few hundred positions, with the max reported.
- **Speed is measured in alternated runs** (A B B A) after a warm-up, never against a table.
- **A test that checked nothing must fail,** never pass by skipping.

## Docs and commits

- **Docs are Markdown in plain English,** short sentences, lines up to 120 characters.
- **Every speed or accuracy change** gets a row in `docs/before-after.md` (measured the same way before and after) and
  a CHANGELOG entry.
- **One topic per pull request,** described as [pull-requests.md](pull-requests.md) asks.
