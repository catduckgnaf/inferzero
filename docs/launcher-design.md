# The launchers' redesign: one entry per model, its options as switches

## Two levels (built 2026-12-03, plan item 3's launcher pass)

The user, 2026-12-02: "regular users will have problems setting inferzero if its like this even with complete options
in the launcher". Both launchers now have two levels:

- **The main path asks only for the model.** The rest is picked: Fit auto, the chunk, the GPU order and split, the
  decoded weights kept, the drafting and images, the best measured settings for this PC. (Since 2026-12-25 the context,
  the prompt chunk and, with two GPUs or more, the GPUs are on the main path too, each with its default: "Choosing the
  GPUs from a list" below.)
- **A plain summary** of what Start will do, under the model:
  - Windows: the GPU, the context, the memory, "Uses X GiB of RAM to make prompts faster (change in Advanced)" and
    what was picked;
  - Linux: the same lines, except the memory, which the bash launcher cannot estimate; the ready line says it.
- **After the start**, where to open the chat and the API's addresses (OpenAI `/v1`, Anthropic `/v1/messages`,
  Ollama). Windows says them under the summary and in the Running server tab, Linux in its "ready" lines.
- **Advanced**, closed by default, holds every other option:
  - the switches of the sections below, Fit among them;
  - the context, Decoded weights kept (automatic, off = `--budget 0`, or GB), API only (#102), the GPUs, the GPU order
    (#120) and, on Windows, the layer shares;
  - on Windows, also the fields that were there before (port, network, presets, speech, logging).

Each user-facing change since the last pass, and where it is offered:

| Change | Windows | Linux | Stays a switch because |
|---|---|---|---|
| Fit (auto / speed / context, item 3 C) | Advanced, a switch with its tip | Advanced, a switch | |
| The resident W8 figure | summary, Running server tab, Selected model tab | ready line | |
| Decoded weights off (`--budget 0`) | Advanced > Decoded weights kept > off (`-BudgetGb 0`) | Advanced > Decoded weights kept; `--budget off` | |
| A large `--ctx` through the memory tiers | Advanced > Context; the fit line says which tier | Advanced > Context steps to 512K; `--ctx N` | |
| Inkling 2's chunk on iGPUs (4,096) | automatic; Advanced > Prompt chunk (512 = the old path) | automatic; `--chunk N` | `ARC_INK_CHUNK_AUTO=0`: the old path's failsafe; `--chunk 512` does the same |
| API only (#102) | Advanced > API only; the summary says "API only" | Advanced > API only; `--no-webui` | |
| GPU order (#120) | Advanced > GPU order (`-GpuOrder`) | `--gpu-order` (the tip says it) | |
| Layer split shares (`--tensor-split`) | Advanced > Layer shares (`-TensorSplit`) | `-- --tensor-split a,b` | |
| Attention by kv-head over 3+ GPUs (#112) | a switch, greyed below 2 GPUs or for dense models | the same | |
| The tool-call check's share (#111) | none: on by default, nothing to choose | none | `ARC_TOOL_PREFIX=0`: a failsafe for one release |

`/health` reports the choices on a running server: `model`, `n_ctx`, `fit`, `gpus`, `split` (when split), `webui`
and the decoded weights kept (`w8_resident_bytes`, `w8_in`). It is used by the checks below and by the Linux ready line.

**The checks, from the menu to a running server.** The Windows launcher's self-test
(`zero-launcher.ps1 -SelfTest x.png`):

- it selects a model and sets switches and fields as by hand (`ARC_SELFTEST_MODEL`, `_OPTS`, `_FIELDS`);
- with `ARC_SELFTEST_START=1` it presses Start;
- it prints the server log's start lines, `/health`, one chat answer, `GET /` and the running panel's addresses;
- then it stops the server.

The Linux menu's choices reach the server command and its environment (`tests/test_zero_launcher.sh`).

Run on the laptop (Core Ultra 5 125H), 2026-12-03, each case from the launcher to a running server and stopped again:

| Case | Windows (PowerShell 7 and 5.1, the window) | Linux (WSL, `zero-launcher.sh`) | `/health` and the rest |
|---|---|---|---|
| Default, nothing chosen | 9B: Start only | 4B: `--model 4b` | W8 resident (6.61 / 3.41 GiB said in the start line), `fit` auto, chat answered, `GET /` 200 |
| Decoded weights off | 9B, Advanced > off | 9B, `--budget off` | `w8_resident_bytes` 0, "just-in-time weights" in the start line |
| Fit speed / context | 4B, the Fit switch on / off | 4B, `--opt fit=on` / `off` | `fit` speed / context |
| API only | 4B, Advanced > API only | 4B, `--no-webui` | `webui` false, `GET /` 404, chat answered; Windows greys Open web UI |
| A 262K context | Inkling 2 Mini, Advanced > Context 262144 (the fit line: more than the GPU holds) | the same, with `--gpu-order 0` | `n_ctx` 262144, chunk 4096; its 24 tokens were reasoning |
| The full-screen menu | | 4B: Advanced opened, Decoded weights kept off, API only on, Enter | `--budget 0` and `--no-webui` reached the server |

The laptop has one GPU, so the split options were checked with `zero-server start ... -DryRun`. `-Gpus 2 -GpuOrder 1,0`
gives `--gpus 2` and `ARC_GPU_ORDER=1,0`. `-SplitLayer -TensorSplit 3,1` gives `--split layer --tensor-split 3,1`. The
35B with `-Gpus 3 -Opt kv_split` gives `ARC_TP_ATT_KVSPLIT=1`. `-GpuOrder 1,x` is refused with the expected form.

**Built 2026-11-22** (QUEUE row 15, step 3), with the user's three decisions below taken as recommended: one row
per file with Drafting and Images as switches, the full-screen arrow-key menu on Linux, Advanced collapsed. Where the
build differs from this proposal:

- **Options go in as `-Opt` / `--opt`,** not as variant ids. zero-server matches `-Model` against the list's main
  entries only, and `-Opt` also keeps the choice in `options.json`. The server reads the same setting either way, and
  the Windows fit bar uses the variant's own context when one is on. Variant ids stay for Pi and API clients
  (step 4).
- **The switches that don't apply are folded** into one line, "Show the N that don't apply to this model or PC".
  Clicking it shows each with its reason. With all of them shown, the panel scrolled on a laptop screen.
- **The tip under the switches** has a fixed height of three lines; the tooltip holds all of it. The cost on its
  last line is cut at the first bracket or semicolon, since the catalog's cost column goes on with measurements.
- **The PC's words** are shortened in the reasons ("needs Arc A-series or Arc 140T"). On Linux they come from
  `lspci`; there a PC reason only warns on the command line and never refuses, since the names are a guess.
- **Linux has no fit bar:** the bash launcher has no memory estimate without `serverz --list-models`, which takes
  minutes the first time.
- **The rules' code:** `scripts/launcher-switches.ps1` (Windows) and `zero-launcher.sh`'s `sw_*` functions, both
  checked against `tests/launcher_switch_cases.tsv`.

A proposal for QUEUE row 15, step 3, to look at before the launchers are rewritten. It is built on the data that is
already in place: `scripts/options.tsv` (each option's tip, what it needs or can't be combined with, which models and
PCs it fits) and `serverz --list-models` (each model's variants, each with its own context).

The user's asks this follows: model options shown as part of a model, a tooltip on every option, which options need
or exclude each other, options that can or can't be chosen, ease of use, Windows and Linux.

## Choosing the GPUs from a list (design and built, 2026-12-25)

**The code:** `scripts/launcher-gpus.ps1` (the window's block) and `scripts/launcher-gpus.sh` (the Linux menu and prompt)
hold the same rules; the list is `serverz --list-gpus --json` (`tools/server_gpus.h`), the lines `serverz --plan-gpus`
([plan-for.md](plan-for.md)), the saved choices `gpu-choice.tsv` (path, PCI addresses with the main card first, split).
Until a plan is there, the line compares the free memory with the model's size. Tests: `tests/test_launcher_gpus.ps1`
and `.sh`, with saved lists of 1, 2 and 4 GPUs.

The user found today's way hard to use: a card is chosen by typing its number into Advanced > GPU order. In its place,
on PCs with two or more GPUs, both launchers show this under the model:

```
Context:       [ Automatic v ]      Prompt chunk: [ Automatic v ]

Run on:   [x] Arc Pro B70   32 GB   31 GB free   PCIe 5.0 x16   all on the GPU
          [ ] Arc Pro B60   24 GB   23 GB free   PCIe 4.0 x4    5 GB in RAM, slower
          [ ] Arc Pro B60   24 GB    3 GB free   PCIe 5.0 x8    too little free memory
          128K context, chunks of 4,096: all on the GPU
```

(The numbers are examples.)

- **Context and prompt chunk stand above the GPUs** (the user, 2026-12-25: they come first "because it affects how much
  VRAM splits to memory tier"). They are chosen first; the GPUs are then judged for those values.
- **Both start on Automatic:** each card is then shown with the context and chunk it would get by itself. With a value
  set, that value holds, and the card's line says what no longer fits on it.
- **Each card says where the model would be:** "all on the GPU", "N GB in RAM, slower", "part on the SSD, much slower",
  or that it cannot run. A change of context, chunk, slots, drafting or images works the lines out again.
- **The same calculation as the load's,** not one of the launcher's own: `serverz --plan-gpus` with the start's own
  options (docs/plan-for.md). It runs in the background: the last lines stay, greyed, until the new ones are there (on
  Linux the estimate shows meanwhile).

- **The GPUs have no Automatic** (the user, 2026-12-25: "run on not automatic, the possible automatic is for ctx and
  chunk"). The user ticks the cards. The list opens with the cards used last for this model ticked, or the first time
  with the one card a start uses today. With nothing ticked, Start is grey and says "Choose a GPU".
- **A start without the window or the menu** (a script, `zero-server start`) uses the cards it uses today.
- **With one GPU the list is not shown;** context and prompt chunk are.
- **A card is shown by its name, memory, free memory and PCIe speed** (the user: "PCIe speeds should appear beside GPU
  selection"). "slow link" where it matters for a split. A card that cannot run the model is grey, with the reason.
  - Where only the memory in use now stands in the way (another program holds the card), it says "not now" with the
    reason. Start stays on, and Windows asks again every 10 seconds while the window is in front.
- **Two alike cards** get what tells them apart: "(slot 1)", "(slot 2)" in the order of their PCI addresses.
- **With two or more ticked, the user chooses the split and the main card,** both in the open, not in Advanced (the
  user, 2026-12-25: "for tensor split and layer split, user need to chose which GPU for main and slave"):

```
Run on:   [x] Arc Pro B70   32 GB   31 GB free   PCIe 5.0 x16   (•) main
          [x] Arc Pro B60   24 GB   23 GB free   PCIe 4.0 x4    ( ) main    2nd
          [x] Arc Pro B60   24 GB   23 GB free   PCIe 5.0 x8    ( ) main    3rd
Split:    (•) Tensor split: every card works on every token
          ( ) Layer split: each card holds some of the layers
```

  - The first card ticked is the main one until the user picks another. The others follow in the order they were
    ticked, and the list shows that order ("2nd", "3rd"). Unticking and ticking again puts a card last.
  - Both splits take the same choice: main first, then the others, as `-MainGpu` with `-Gpus a,b` does today.
  - Tensor split is selected at first, as today. A split that the model or the cards cannot run is grey, with the
    reason. Each has one line that says when it suits: alike cards on fast links, or unlike cards and slow links.
  - Main card, order and split are saved with the choice, per model.
- **The last line sums it up** for the ticked cards together, before the start.
- **In Advanced stay:** the port, the layer shares, the order as text (`-GpuOrder`, `--gpu-order`).
- **The choice is saved per model by PCI address,** as numbers change when a card is added. A saved card that is
  gone is left out, with a line that says so; if none is left, the first-time choice is ticked.
- **Linux:** the same list in the full-screen menu, arrow keys and Space. The plain prompt asks one question, with
  the ticked cards as Enter.

**Where the values come from:** `serverz --list-gpus --json` (`tools/server_gpus.h`): number, name, PCI address, total
and free memory, PCIe link. It also serves the launchers of a PC whose driver lists cards in another order.
- **PCIe on Linux:** `/sys/bus/pci` (`src/pcie_link.h`). The GPU's own entry and the port just above it say 2.5 GT/s
  x1 on a B580 and an A770: the card's inner link. The card's link to the computer is the topmost bridge on the card.
  The computer's own port is an Intel bridge too, on an Intel computer: it is told apart by having no PCI device above
  it (checked on the test box, 2026-12-24). A card behind more bridges than its own two (a switch on the board, a
  Thunderbolt or M.2 adapter) says "link not known": its narrowest link may be another one. A card at rest may report a lower generation: `max_link_*` is shown.
- **PCIe on Windows:** the generation and lanes are not read yet; an earlier start's measured GB/s
  (`time_host_links`, `zero/clrt.h`, kept in `gpu_order.txt`) is shown in their place, else "link not known".
- An integrated GPU says "built in".
- **With a split** each ticked card says what it holds ("holds 12 GB": weights, context and buffers, from the plan), and
  "slow link" in a tensor split on less than about 12 GB/s. The model table's "Fits" and "Auto context" are for the
  ticked cards: the selected model from its plan, the others by an estimate.

## Choosing the mode (built 2026-12-25)

A model with more than one mode (serverz `--list-models`, `"modes"`: Qwen4, Flash Next, NemoChonk) has a **Mode** row
above the context: Fast, Balanced, Precise. Nothing is chosen for the user (the user, 2026-12-25): Start reads "Choose
a mode" until there is a choice, which is kept for that model (`~/.inferzero/mode-choice.tsv` on Windows, the fourth
word of `launcher-models` on Linux). Starts that have nobody to ask (a service, Docker, `--yes`) take the model's
default and say so. The rules are in `scripts/modes.ps1`, the row in `scripts/launcher-modes.ps1`. The switches of
before (`--fast`, `--precise`, `--faster-precise`, `--precise-f16` and zero-server's) are refused with the new name;
an old preset or a running server's saved options are read in the new words.

## What changes for the user

1. **One row per model file.** Today the Windows list has up to six rows for one file (MTP + images, MTP, images,
   standard, MTP block only, DFlash2 only). These become switches of that one model.
2. **The model's options sit next to it,** as switches with a short tip each. An option that doesn't apply is shown
   greyed with the reason, never hidden.
3. **Options that exclude each other are one choice,** shown as a row of buttons where only one can be on.
4. **A fit bar** shows whether the model, its context and its options fit the GPU, and updates as switches change.
5. **"Changed from the defaults"** lists what you turned on or off, with a Reset button.

## Windows (WinForms)

```
+- inferzero ------------------------------------------------------------------------------------+
| Models                                  | Qwen3.8 27B GSQ IQ3_S                    13.2 GB file   |
|-----------------------------------------|-----------------------------------------------------|
| > Qwen3.8 27B GSQ IQ3_S    13.2 GB  fits |  Drafting       [ Off | MTP | MTP + DFlash2 ]  (i)  |
|   Qwen3.8 27B QSA Q4_K_M   16.8 GB  fits |  Images         [x] on                           (i)  |
|   Qwen3.8 Flash Next IQ3_S 52.1 GB  RAM  |                                                       |
|   Qwen3.5 4B Q4_K_XL        2.9 GB  fits |  Speed and accuracy                                   |
|                                         |   [x] Fast drafts (common tokens)                (i)  |
|                                         |   [ ] Copy drafting                              (i)  |
|                                         |   [ ] More precise prompt reading                (i)  |
|                                         |   [-] Attention: sparse   for QSA models only    (i)  |
|                                         |                                                       |
|                                         |  Context  (*) auto  ( ) [ 32768 ]                     |
|                                         |  GPU  [#########################.......] 13.9 / 16.0 GiB |
|                                         |        weights 10.9 | context 1.7 | buffers 1.3        |
|                                         |                                                       |
|                                         |  Changed from the defaults: Fast drafts     [Reset]   |
|                                         |  > Advanced (port, network, slots, presets, ...)      |
|-----------------------------------------+-----------------------------------------------------|
| Server: off                                                      [ Start ]  [ Open web UI ]  |
+-----------------------------------------------------------------------------------------------+
```

- **Left:** the models, one row each, with size and whether it fits ("fits", "RAM" for a MoE model whose experts
  stream from RAM, "too big").
- **Right:** the selected model's switches.
  - A choose-one group, such as Drafting, is a segmented control.
  - A plain option is a check box.
  - `[-]` is greyed, with its reason written next to it.
- **The fit bar** is split into weights, context and buffers, against this GPU's memory. It turns amber above 90 %
  and red when it won't fit, with the reason under it ("a smaller context, or Images off").
- **Advanced** is collapsed by default. It holds today's fields: port, network access, slots, presets, budget.

### The tooltip of an option

Each switch has a tooltip, and the same text shows under the switch while it has the keyboard focus:

```
Fast drafts (common tokens)
With MTP drafting: each draft looks only at the 32,768 most common tokens, which makes drafting faster for English
and code. Every draft is still checked against the full vocabulary, so the text stays the same. Chinese text drafts
less well.
Needs: Drafting on (MTP).          Same output.          Costs: 69 MB of GPU memory.
```

- The first lines are the catalog's `tip`.
- The last line comes from its other columns:
  - `relates` in words: "Needs ...", "Goes with ...", "Not with ...". It reads "Works on its own" when empty.
  - "Same output" or "Output checked against full precision".
  - The cost.

### Greyed, with the reason

The reason is always one short line, and the most specific one wins:

| Why it doesn't apply | The line shown |
|---|---|
| its parent is off (`needs:`) | `[-] Copy drafting  turn Drafting on first` |
| it excludes a chosen one (`not:`) | `[-] Multi-GPU sums  not with Multi-GPU by layers` |
| the model doesn't take it (`applies` model words) | `[-] Attention: sparse  for QSA models only` |
| this PC doesn't take it (`applies` PC words) | `[-] More precise prompt reading  needs an Arc GPU with XMX or the 140T` |
| one GPU only (`needs:gpus2`) | `[-] Multi-GPU by layers  needs 2 or more GPUs` |

A greyed switch can't be clicked, but its tooltip still explains it. Turning the parent on enables it at once.

### Choose-one groups

| Group | Choices | Shown for |
|---|---|---|
| Drafting | Off, MTP, MTP + DFlash2, DFlash2; Off, DSpark for Inkling 2 | models with an MTP block or a drafter (Inkling 2: its `dspark-*.gguf` found, issue #119) |
| Attention | the model's default, Sparse, Full | QSA models (the QSA 27B, Flash Next) |
| Multi-GPU | One GPU, Split by tensors, Split by layers | PCs with 2 or more GPUs |
| Images | on / off (a check box) | models with an image projector |

The groups come from the catalog's `or:` relations and from the model list's flags.

## Linux (bash, 80 columns)

```
 inferzero  Qwen3.8 27B GSQ IQ3_S  13.2 GB                       GPU 13.9 / 16.0 GiB
 -------------------------------------------------------------------------------
   Models                          Options for the selected model
 > Qwen3.8 27B GSQ IQ3_S    fits     Drafting   (MTP + DFlash2)   [Off|MTP|MTP+DF]
   Qwen3.8 27B QSA Q4_K_M   fits     Images     [x]
   Qwen3.8 Flash Next       RAM      [x] Fast drafts (common tokens)
   Qwen3.5 4B Q4_K_XL       fits     [ ] Copy drafting
                                     [ ] More precise prompt reading
                                     [-] Attention: sparse   for QSA models only
                                     Context    auto
 -------------------------------------------------------------------------------
 Fast drafts: each draft looks only at the 32,768 most common tokens; the text
 stays the same. Needs: Drafting on (MTP). Same output. 69 MB.
 Changed from the defaults: Fast drafts
 -------------------------------------------------------------------------------
 up/down move  tab models/options  space switch  enter start  r reset  ? help  q quit
```

- **Keys:** arrows move, Tab switches between the model list and its options, Space toggles a switch or steps a
  choose-one group, Enter starts the server. Number keys still work for the model list, as today.
- **The line under the lists** is the tip of the focused switch, wrapped to 80 columns.
- **Without colour** (`NO_COLOR`, a dumb terminal, or output not to a terminal), the same screen in plain text:
  `[x]` / `[ ]` / `[-]` and `>` carry the state, never colour alone.
- **Non-interactive use is unchanged:** `--model`, `--opt`, `--no-opt`, `--options`, `--install-service`. An option
  that doesn't apply is refused there with the same reason line, for example "--opt copy_draft: turn --mtp on first".

## Rules both launchers share

- **One source:** the switches, tips, greying and groups all come from `scripts/options.tsv` and
  `serverz --list-models`. Neither launcher keeps its own list of options.
- **What a switch does when you Start:** a variant option starts the model under its variant id
  (`qwen3.8-27b-mtp-fastdraft`, which the server loads with that option, step 2). Other options go in as today, as
  an environment variable or a flag. Choices are kept in `~/.inferzero/options.json` as now, so earlier choices still
  apply.
- **Defaults stay the engine's:** a switch left alone stays "default", so a later release's better default reaches
  you. "Changed from the defaults" lists only what you changed.
- **Accessibility:** every control reachable by keyboard, each with a name a screen reader reads (its title plus its
  state, for example "Fast drafts, on"), and layouts that hold at 150 % and 200 % display scaling.
- **Tests:** `tests/test_launcher_options.ps1` already checks the catalog. Step 3 adds a check that every switch the
  launchers draw has a tip, and that each greying rule gives the expected line for a set of models and PCs.

## Not in this step

- **Pi's `/model` list:** step 4, once the launchers show variants as switches. Pi then gets one entry per model with
  its variants.
- **New options:** any added later appear in both launchers by adding a catalog row, with no launcher code.

## Decisions for the user

1. **The current six rows per file:** fold them into one model row with the Drafting and Images switches, as above?
2. **Linux:** a full-screen menu with arrow keys, or keep today's numbered prompts and add the options screen's
   switches and tips there?
3. **Advanced collapsed by default?** Port, network access, slots, presets and budget would move under it.

## The automatic preset: "Automatic (best measured)" (built 2026-11-22)

The launchers' default preset applies `scripts/best-setups.tsv`: settings measured faster than the engine's
defaults on some kind of PC and model, each with its evidence. Adding a row needs no code change.

- **A row's columns:**
  - `pc`: the PC words it needs, all of them (`scripts/pc-kinds.ps1`; `igpu-ptl` is Panther Lake's B370 / B390);
  - `models`: the catalog shortcuts it is for, or `*`;
  - `os`: `windows`, `linux` or `any`;
  - `needs`: `gpus2same` (two or more discrete cards of one PCI device ID, the PC word `multi-same`: tensor parallel takes no other mix) or `notfit` (the model's weights partly in host
    memory);
  - `settings`: in zero-server's names (`Opt=<options.tsv id>`, `Npu=on`, `Gpus=all`, `NoMtp`);
  - `why`, `evidence`, `confidence`.
- **What goes in:** only settings that beat the defaults in measured runs, with an accuracy cost within the KL
  limits and no extra memory unless there is free room. Settings that depend on the text or on the number of users
  (DFlash2 by language, `--copy-draft`, `--slots`) stay out.
- **Windows launcher:**
  - the preset list starts with "Automatic (best measured)", then "(none: the engine's defaults)", then the saved
    presets;
  - on each model, Automatic sets what its rows say on every setting not changed by hand, and shows each reason
    ("best measured: ...") beside the switch and in "Changed from the defaults";
  - choosing another model, Reset or another preset undoes what it set.
- **Linux launcher:** the same rows when a catalog model starts, each named in a "best measured:" line; `--no-auto`
  leaves them out. A row whose needs it cannot tell (`notfit`) is left out there.
