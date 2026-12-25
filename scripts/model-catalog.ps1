# The models setup and the launcher offer: each one's repository and files (image projectors included), its size,
# the RAM it wants, a line for people choosing one, and Install-ArcModel, which downloads it into the Hugging Face
# cache (scripts\hf-get.ps1: no Python) with a Gemma drafter copied next to its model. 35b-gsq (converted by
# bin\convert_gsq.exe) is setup's own step. Dot-sourced by setup.ps1, get-models.ps1 and the launcher.
. (Join-Path $PSScriptRoot "hf-get.ps1")
$ArcModels = @(
  [pscustomobject]@{ key = "4b"; name = "Qwen3.5 4B (fastest; MTP, reads images)"; repo = "unsloth/Qwen3.5-4B-MTP-GGUF"; gb = 3.7; ram = 16
    plain = "Small and fast: everyday chat, summaries, pictures. Runs on any laptop with 16 GB."
    files = @("Qwen3.5-4B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf") },
  [pscustomobject]@{ key = "9b"; name = "Qwen3.5 9B (MTP, reads images)"; repo = "unsloth/Qwen3.5-9B-MTP-GGUF"; gb = 7.1; ram = 16
    plain = "Better answers than 4B, a bit slower. 16 GB laptops."
    files = @("Qwen3.5-9B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf") },
  [pscustomobject]@{ key = "35b"; name = "Qwen3.6 35B-A3B (fast mixture of experts; MTP, reads images)"; repo = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"; gb = 19.1; ram = 32
    plain = "The best all-rounder on a 32 GB laptop: smart and still quick (most of it stays on the SSD)."
    files = @("Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "mmproj-F16.gguf") },
  [pscustomobject]@{ key = "27b"; name = "Qwen3.8 27B (best answers, slowest; MTP, reads images)"; repo = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"; gb = 13.1; ram = 32
    plain = "The most careful answers (code, reasoning), but slow. 32 GB laptops."
    files = @("Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf", "mmproj-Qwen3.8-27B-BF16.gguf") },
  # (two GGUF parts in the repository's UD-IQ4_XS folder, the projector one level up, where the server finds it too; the
  #  first start writes an 18 GB expert file, which `disk` counts)
  [pscustomobject]@{ key = "qwen4"; name = "Qwen4 35B-A3B (experimental; MTP, reads images)"; repo = "unsloth/Qwen4-35B-A3B-GGUF"; gb = 32.9; disk = 51; ram = 32
    plain = "Newer than Qwen3.6 35B and about the same speed on a laptop; support is still experimental. 32 GB laptops, ~51 GB of disk."
    files = @("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", "mmproj-BF16.gguf") },
  # (its DSpark drafter from the same repository: scripts\dspark.ps1 finds it; the first start writes a 15 GB expert file)
  [pscustomobject]@{ key = "inkling"; name = "Inkling 2 Mini (mixture of experts; text only; drafter)"; repo = "unsloth/Inkling-2-Mini-GGUF"; gb = 16.2; disk = 31; ram = 32
    plain = "A mixture of experts for text (it reads no pictures here). 32 GB laptops, ~31 GB of disk."
    files = @("Inkling-2-Mini-UD-IQ4_XS.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf") },
  # (its DFlash2 drafter and image projector from the same repository, beside the model: the server finds both itself)
  [pscustomobject]@{ key = "glimmer"; name = "Muse Glimmer 1.5 30B (new; drafter, reads images)"
    repo = "unsloth/Muse-Glimmer-1.5-30B-GGUF"; gb = 20.7; ram = 32
    plain = "A dense 28B model: careful answers, pictures, a drafter for speed. New here: checked on the laptop, " +
      "not yet on every card. 32 GB laptops."
    files = @("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf", "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
      "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf") },
  # (its drafter and image projector from the same repository, beside the model; the first start writes a 23 GB expert
  #  file. Its licence is Mistral's own, docs/models.md: said where the model is offered)
  [pscustomobject]@{ key = "nemochonk"; name = "NemoChonk Nano 95B-A7B (new; Mistral's licence; drafter, reads images)"
    repo = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"; gb = 33.7; disk = 58; ram = 32
    plain = "Mistral's mixture of 512 experts; it always reasons. New here. Its own licence: free to use, but " +
      "companies above US$1 billion revenue and model hosting services need Mistral's. ~58 GB of disk."
    files = @("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
      "mmproj-F16.gguf") },
  # (the first start writes a 17 GB expert file, which `disk` counts)
  [pscustomobject]@{ key = "nemotron"; name = "Nemotron Cascade 3 30B-A3B (new; mixture of experts; text only)"
    repo = "mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF"; gb = 18.0; disk = 35; ram = 32
    plain = "NVIDIA's mixture of experts for code and tools; its memory use grows little with a long context. " +
      "New here, text only. 32 GB laptops, ~35 GB of disk."
    files = @("Nemotron-Labs-Cascade-3-30B-A3B.i1-IQ4_XS.gguf") },
  # (its DFlash2 drafter from its authors' repository, put beside the model, where the server finds it)
  [pscustomobject]@{ key = "nb3b"; name = "Nanbeige4.3 3B (small and new; text only; drafter)"
    repo = "Xylolabs/Nanbeige4.3-3B-GGUF"; gb = 4.4; ram = 16
    plain = "A small model that thinks before it answers and calls tools; text only. 16 GB laptops."
    files = @("Nanbeige4.3-3B-Q6_K.gguf", "Nanbeige4.3-3B-Dflash2-Q8_0.gguf")
    drafter = @{ repo = "Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF"; file = "Nanbeige4.3-3B-Dflash2-Q8_0.gguf" } },
  # (its DSpark drafter from a repository of its own, put beside the model, where the server finds it)
  [pscustomobject]@{ key = "spark"; name = "Spark-X2.6 4B (small and new; text only; drafter)"
    repo = "XHToken/Spark-X2.6-4B-GGUF"; gb = 4.8; ram = 16
    plain = "A small model for agents: tool calls, thinking at two strengths; text only. 16 GB laptops."
    files = @("Spark-X2.6-4B-Q4_K_M.gguf", "Spark-X2.6-4B-DSpark.gguf")
    drafter = @{ repo = "XHToken/Spark-X2.6-4B-DSpark-GGUF"; file = "Spark-X2.6-4B-DSpark.gguf" } },
  # (two GGUF parts in the repository's IQ3_S folder; the first start writes its 56 GB expert file, so `disk` counts
  #  both; serverz --pack then makes a package and the parts can go to a backup disk. Its image projector: bartowski's
  #  f16, put next to the parts, where the server looks for it)
  [pscustomobject]@{ key = "flash"; name = "Qwen3.8 Flash Next (512 experts on the SSD; reads images)"; repo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"; gb = 84.5; disk = 141; ram = 32
    plain = "A very large mixture of experts (52 GB of experts read from the SSD): strong answers at ~6-7 words a second. 32 GB laptops, a fast SSD with ~140 GB free."
    files = @("IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf", "mmproj-Qwen3.8-Flash-Next-f16.gguf")
    extra = @{ repo = "bartowski/Qwen3.8-Flash-Next-GGUF"; file = "mmproj-Qwen3.8-Flash-Next-f16.gguf"; into = "IQ3_S" } },
  # Google's QAT Q4_0 release has no drafter: Unsloth's copy of the assistant drafter is put next to the model
  [pscustomobject]@{ key = "g12"; name = "Gemma 4 12B (reads images; drafter)"; repo = "google/gemma-4-12B-it-qat-q4_0-gguf"; gb = 7.4; ram = 32
    plain = "Google's Gemma: good with pictures and documents, many languages."
    files = @("gemma-4-12b-it-qat-q4_0.gguf", "mmproj-gemma-4-12b-it-qat-q4_0.gguf", "mtp-gemma-4-12B-it.gguf")
    drafter = @{ repo = "unsloth/gemma-4-12B-it-qat-GGUF"; file = "mtp-gemma-4-12B-it.gguf" } },
  # (31B: 17.7 GB, part of it in host memory on a 32 GB laptop: ~20K tokens of context, ~3 tok/s; Engine::plan_tight)
  [pscustomobject]@{ key = "g31"; name = "Gemma 4 31B (Google's largest dense Gemma; slow; drafter)"; repo = "google/gemma-4-31B-it-qat-q4_0-gguf"; gb = 19.1; ram = 32
    plain = "Google's biggest Gemma: careful answers, many languages, but ~3 words a second. 32 GB laptops."
    files = @("gemma-4-31B_q4_0-it.gguf", "gemma-4-31B-it-mmproj.gguf", "mtp-gemma-4-31B-it.gguf")
    drafter = @{ repo = "unsloth/gemma-4-31B-it-qat-GGUF"; file = "mtp-gemma-4-31B-it.gguf" } },
  # (its projector: images and audio, also for transcripts with -Whisper)
  [pscustomobject]@{ key = "e4b"; name = "Gemma 4 E4B (images, audio; drafter)"; repo = "google/gemma-4-E4B-it-qat-q4_0-gguf"; gb = 6.2; ram = 16
    plain = "Google's small Gemma: hears audio and sees pictures. 16 GB laptops."
    files = @("gemma-4-E4B_q4_0-it.gguf", "gemma-4-E4B-it-mmproj.gguf", "mtp-gemma-4-E4B-it.gguf")
    drafter = @{ repo = "unsloth/gemma-4-E4B-it-qat-GGUF"; file = "mtp-gemma-4-E4B-it.gguf" } },
  # speech to text (zero-server -Whisper auto): Whisper large-v3, and Qwen3-ASR, the default speech model
  [pscustomobject]@{ key = "whisper"; name = "Whisper large-v3 (speech to text: words' times, live text)"; repo = "Systran/faster-whisper-large-v3"; gb = 3.1; ram = 16; speech = $true
    plain = "Speech to text with every word's time (subtitles, live text while you talk)."
    files = @("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json") },
  [pscustomobject]@{ key = "asr"; name = "Qwen3-ASR 1.7B (speech to text: the default model)"; repo = "unslothai/Qwen3-ASR-1.7B-GGUF"; gb = 2.4; ram = 16; speech = $true
    plain = "Speech to text for recordings and meetings (Indonesian and English mixed, noisy rooms)."
    files = @("Qwen3-ASR-1.7B-Q8_0.gguf", "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf") }
)
# whether a model's files are all in the cache already
function Test-ArcModel($m, [string]$Hub = (Get-HfHub)) {
  $snaps = Join-Path $Hub ("models--" + ($m.repo -replace "/", "--") + "\snapshots")
  if (-not (Test-Path $snaps)) { return $false }
  foreach ($f in $m.files) { if (-not (Get-ChildItem $snaps -Recurse -Filter (Split-Path $f -Leaf) -ErrorAction SilentlyContinue)) { return $false } }
  return $true
}
# downloads a model's files (and a Gemma drafter into the model's folder, where the engine looks for it); returns
# its snapshot folder
function Install-ArcModel($m) {
  [string[]]$own = $m.files
  if ($m.drafter) { $own = @($own | Where-Object { $_ -ne $m.drafter.file }) }
  if ($m.extra) { $own = @($own | Where-Object { $_ -ne $m.extra.file }) }
  $snap = Get-HfFiles $m.repo $own
  if ($m.drafter) {
    $dsnap = Get-HfFiles $m.drafter.repo @($m.drafter.file)
    Copy-Item (Join-Path $dsnap $m.drafter.file) (Join-Path $snap $m.drafter.file) -Force
  }
  if ($m.extra) {  # (a file from another repository, copied into the model's folder: `into`, relative to its snapshot)
    $xsnap = Get-HfFiles $m.extra.repo @($m.extra.file)
    $dir = Join-Path $snap ($m.extra.into -replace "/", "\")
    New-Item -ItemType Directory -Force $dir | Out-Null
    Copy-Item (Join-Path $xsnap $m.extra.file) (Join-Path $dir (Split-Path $m.extra.file -Leaf)) -Force
  }
  return $snap
}
