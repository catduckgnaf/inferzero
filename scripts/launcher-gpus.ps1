# Choosing the GPUs from a list (docs/launcher-design.md, "Choosing the GPUs from a list"). Dot-sourced by
# zero-launcher.ps1; tests\test_launcher_gpus.ps1 checks the rules. Windows PowerShell 5.1 or 7.
# The cards come from serverz --list-gpus --json, a choice is a list of PCI addresses with the main card first (a
# card's number changes when another is added, its address does not), and Start passes it as -Gpus and -GpuOrder.

# ---- the rules (no window)

# a card's name as people say it, two alike ones told apart by their slots, in the order of their PCI addresses
function Get-GpuLabels($gpus) {
  $names = @{}; $labels = @{}
  foreach ($g in @($gpus)) { $names[$g.pci] = ("$($g.name)" -replace '\((R|TM)\)', '' -replace '^Intel\s+',
    '' -replace '\s+', ' ' -replace '(\d) Graphics$', '$1').Trim() }
  foreach ($g in @($gpus)) {
    $n = $names[$g.pci]
    $same = @(@($gpus) | Where-Object { $names[$_.pci] -eq $n } | ForEach-Object { "$($_.pci)" } | Sort-Object)
    $labels[$g.pci] = $n + $(if ($same.Count -gt 1) { " (slot $([array]::IndexOf($same, "$($g.pci)") + 1))" } else {
      "" })
  }
  return $labels
}
# a card's memory as it is sold: the driver keeps a part back (a 16 GB A770 gives 15.6 GiB)
function Get-GpuSize($g) {
  $gb = [double]$g.total_bytes / 1GB
  if (-not $g.integrated) { foreach ($s in 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128) {
    if ($gb -le $s -and $gb -ge 0.87 * $s) { return "$s GB" } } }
  return "{0:N0} GB" -f $gb
}
# "29 of 32 GB free"; the size alone where the driver does not say what is free
# (of the size as it is sold too: a card with nothing on it is "12 of 12", not "11 of 12")
function Get-GpuFree($g) {
  $size = Get-GpuSize $g
  if (-not $g.free_bytes) { return $size }
  $gb = [math]::Floor([double]$g.free_bytes / [double]$g.total_bytes * [int]("$size" -replace '\D', '') + 0.05)
  return "{0:N0} of {1} free" -f $gb, $size
}
# the PCIe link: its generation and lanes where they can be read, else the speed an earlier start measured
function Get-GpuLink($g) {
  if ($g.integrated) { return "built in" }
  if ([int]$g.pcie_width -gt 0) {
    $gen = [math]::Max([int]$g.pcie_gen, [int]$g.pcie_max_gen)  # (a card at rest may lower its link)
    return "PCIe $gen.0 x$([int]$g.pcie_width)"
  }
  if ([double]$g.to_gpu_gbps -gt 0) { return "PCIe {0:N0} GB/s" -f [double]$g.to_gpu_gbps }
  return "link not known"
}
# about the GB/s a link carries (0: not known)
function Get-GpuLinkSpeed($g) {
  if ([double]$g.to_gpu_gbps -gt 0) { return [double]$g.to_gpu_gbps }
  if ([int]$g.pcie_width -le 0) { return 0.0 }
  $gen = [math]::Max([int]$g.pcie_gen, [int]$g.pcie_max_gen)
  return [int]$g.pcie_width * 0.985 * [math]::Pow(2, $gen - 3)
}
# (below PCIe 4.0 x8's 15.8 GB/s a tensor split's sums wait for the link)
function Test-GpuSlowLink($g) { $v = Get-GpuLinkSpeed $g; return -not $g.integrated -and $v -gt 0 -and $v -lt 12 }

function Get-OrderWord([int]$i) { switch ($i) { 1 { "main" } 2 { "2nd" } 3 { "3rd" } default { "${i}th" } } }
# a card ticked goes last, unticked leaves; the main card is the first of the list
function Set-GpuTick($sel, [string]$pci, [bool]$on) {
  $s = @(@($sel) | Where-Object { $_ -and $_ -ne $pci })
  if ($on) { if (@($sel) -contains $pci) { return , @($sel) }; $s += $pci }
  return , $s
}
function Set-GpuMain($sel, [string]$pci) { return , @(@($pci) + @(@($sel) | Where-Object { $_ -and $_ -ne $pci })) }

# the chip a tensor split needs alike (zero/gemm/kind.h same_tp_die): the B580, B570, B60 and B50 are one, the B65 and
# B70 another; every other card its own device ID
function Get-GpuDie([string]$id) {
  if ($id -match '^0xe2[01].$') { return "bmg-g21" }
  if ($id -match '^0xe22.$') { return "bmg-g31" }
  return $id
}
# why each split cannot run on the ticked cards ("": it can). $layerWhy: the switch's own reason for this model
function Get-SplitReasons($gpus, $sel, [string]$layerWhy) {
  $c = @(@($sel) | ForEach-Object { $p = $_; @($gpus) | Where-Object { $_.pci -eq $p } })
  $r = @{ tensor = ""; layer = $layerWhy }
  if (@($c | ForEach-Object { "$($_.driver)/$(Get-GpuDie $_.id)" } | Select-Object -Unique).Count -gt 1) {
    $r.tensor = "needs cards with the same chip" }
  return $r
}
# the split that runs: the one asked for where it can, else the other; "" when neither can or one card is ticked
function Get-Split($reasons, $sel, [string]$want) {
  if (@($sel).Count -lt 2) { return "" }
  $other = $(if ($want -eq "layer") { "tensor" } else { "layer" })
  if ($want -ne "layer") { $want = "tensor" }
  if (-not $reasons[$want]) { return $want }
  if (-not $reasons[$other]) { return $other }
  return ""
}

# the cards by number, as -GpuOrder takes them, and back
function Get-GpuOrderText($gpus, $sel) {
  return (@(@($sel) | ForEach-Object {
    $p = $_; @($gpus) | Where-Object { $_.pci -eq $p } | ForEach-Object { [int]$_.number } }) -join ",")
}
function Get-GpusByOrder($gpus, [string]$order, [int]$count, [int]$start) {
  $all = @(@($gpus) | Sort-Object { [int]$_.number })
  $n = @("$order" -split ',' | Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ })
  if (-not $n.Count) { $n = @($start) }
  # (a count above the cards named: the others follow, those of the main card's model first, as the engine takes them)
  $main = @($all | Where-Object { [int]$_.number -eq $n[0] })[0]
  if ($main) { $n += @($all | Sort-Object { $(if ($_.id -eq $main.id) { 0 } else { 1 }) }, { [bool]$_.integrated }, {
    [int]$_.number } | ForEach-Object { [int]$_.number }) }
  $out = @()
  foreach ($k in $n) {
    if ($out.Count -ge [math]::Max(1, $count)) { break }
    $g = @($all | Where-Object { [int]$_.number -eq $k })[0]
    if ($g -and $out -notcontains $g.pci) { $out += $g.pci }
  }
  return , $out
}

# the saved choices, one line a model file: path<TAB>addresses, main first<TAB>tensor or layer (zero-launcher.sh keeps
# the same file)
function Read-GpuChoices([string]$file) {
  $h = @{}
  if (Test-Path -LiteralPath $file) {
    foreach ($l in @(Get-Content -Encoding UTF8 -LiteralPath $file -ErrorAction SilentlyContinue)) {
      $f = "$l" -split "`t"
      if ($f.Count -ge 2 -and $f[0]) {
        $h[$f[0].ToLower()] = @{ path = $f[0]; cards = @($f[1] -split ',' | Where-Object { $_ })
        split = $(if ($f.Count -gt 2) { $f[2] } else { "" }) } }
    }
  }
  return $h
}
function Save-GpuChoice([string]$file, [string]$model, $cards, [string]$split) {
  $h = Read-GpuChoices $file
  $h[$model.ToLower()] = @{ path = $model; cards = @($cards); split = $split }
  $t = (@($h.Values | Sort-Object { $_.path } |
    ForEach-Object { "$($_.path)`t$($_.cards -join ',')`t$($_.split)" }) -join "`n") + "`n"
  [IO.File]::WriteAllText($file, $t, (New-Object Text.UTF8Encoding $false))
}
# a saved choice on today's cards: @{ sel; gone (how many cards are no longer there) }
function Get-SavedGpus($gpus, $saved) {
  $have = @($gpus | ForEach-Object { "$($_.pci)" })
  $sel = @(@($saved.cards) | Where-Object { $have -contains $_ })
  return @{ sel = $sel; gone = @($saved.cards).Count - $sel.Count }
}

# where a card would hold the model, in words. $p: the plan's line (serverz --plan-for), or $null: $est from the
# free memory against the model's size
# (-Full: the reason too, for the tooltip and a screen reader)
function Get-WhereText($p, [switch]$Full) {
  if (-not $p) { return "" }
  $e = [bool]$p.estimate
  $gb = "{0:N0} GB" -f [math]::Max(1, [double]$p.ram_bytes / 1GB)
  $t = switch ("$($p.where)") {
    "gpu" { $(if ($e) { "should fit on the GPU" } else { "all on the GPU" }) }
    "ram" { $(if ($e) { "about " } else { "" }) + "$gb in RAM, slower" }
    "ssd" { "part on SSD, much slower" }
    default { $(if ($p.busy) { "not now" } else { "cannot run" }) + $(if ($Full) {
      ": " + $(if ($p.reason) { "$($p.reason)" } else { "too little memory" }) } else { "" }) }
  }
  return $t
}
function Get-GpuEstimate($g, [double]$modelBytes, [bool]$moe, [double]$ramBytes) {
  # (its buffers and context)
  $free = $(if ($g.free_bytes) { [double]$g.free_bytes } else { [double]$g.total_bytes }) - 1.5GB
  if ($modelBytes -le $free) { return @{ where = "gpu"; estimate = $true } }
  $over = $modelBytes - [math]::Max(0.0, $free)
  if (-not $g.integrated -and ($ramBytes -le 0 -or $over -le $ramBytes - 4GB)) {
    return @{ where = "ram"; ram_bytes = $over; estimate = $true } }
  if ($moe) { return @{ where = "ssd"; estimate = $true } }
  return @{ where = "no"; reason = "too little memory"; estimate = $true }
}

# the model table's word for a plan's line
function Get-FitOfPlan($p) {
  if (-not $p) { return "-" }
  if ($p.busy) { return "in use" }
  switch ("$($p.where)") { "gpu" { "fits" } "ram" { "RAM" } "ssd" { "SSD (slow)" } default { "too big" } }
}
# under the cards: the ticked ones' memory is in use now, and nothing keeps the user from starting
function Get-BusyNote($p) {
  if (-not $p -or -not $p.busy) { return "" }
  # (short lines: the label does not wrap)
  return (@("Other programs use the GPU memory now.", $(if ($p.reason) { "Not now: $($p.reason)." }),
    "Close them, or start anyway. Checked again every 10 seconds.") | Where-Object { $_ }) -join "`r`n"
}
# several cards as one for the estimate: their free memory together, each with buffers of its own
function Get-GpuTogether($cards) {
  $c = @($cards); $free = -1.5GB * ($c.Count - 1)
  foreach ($g in $c) { $free += $(if ($g.free_bytes) { [double]$g.free_bytes } else { [double]$g.total_bytes }) }
  return @{ free_bytes = [math]::Max(1.0, $free); integrated = @($c | Where-Object { -not $_.integrated }).Count -eq 0 }
}
# what card $i (0: the main one) holds of a split, from the ticked cards' line; "" where it is not known
function Get-HeldText($p, [int]$i) {
  if (-not $p) { return "" }
  $b = @($p.cards)
  if ($i -lt 0 -or $i -ge $b.Count -or [double]$b[$i] -lt 0.5GB) { return "" }
  return "holds {0:N0} GB" -f ([double]$b[$i] / 1GB)
}

# ---- the window's part: $gpuBox (the cards) and $splitBox, drawn in zero-launcher.ps1's style ($Pal, S, New-Label)
$script:gpus = @(); $script:gpuStart = 0; $script:gpuSel = @(); $script:gpuSplit = "tensor"; $script:gpuNote = ""
$script:gpuPlan = @{}  # (the plan's line of each card by address; "all": the ticked ones together)
$script:gpuPlanOld = $false  # (the lines are for other choices: greyed until the new ones are there)
$script:gpuRows = @{}; $script:gpuFilling = $false; $script:gpuNarrow = $null
$script:gpuModel = ""
$script:gpuAuto = 1  # (how many cards the automatic preset splits this model over: Apply-Auto)
$script:gpuText = @{ order = ""; count = 0 }  # (the order and count launcher.json had before the list)
$script:gpuProc = $null; $script:gpuOut = Join-Path $env:TEMP "zero-launcher-gpus.json"
$gpuFile = Join-Path $env:USERPROFILE ".inferzero\gpu-choice.tsv"
function Test-GpuList { return @($script:gpus).Count -ge 2 }

function New-GpuPanel([int]$cols) {
  $t = New-Object System.Windows.Forms.TableLayoutPanel
  $t.AutoSize = $true; $t.AutoSizeMode = "GrowAndShrink"; $t.ColumnCount = $cols
  $t.Margin = New-Object System.Windows.Forms.Padding(0)
  for ($i = 0; $i -lt $cols; $i++) {
    [void]$t.ColumnStyles.Add((New-Object System.Windows.Forms.ColumnStyle("AutoSize"))) }
  return $t
}
# a control in its cell, in the middle of the row's height, so names, numbers and buttons stand on one line
function Add-GpuCell($t, $c, [int]$col, [int]$row, [int]$left = 3) {
  $c.Anchor = "Left"; $c.Margin = New-Object System.Windows.Forms.Padding((S $left), (S 3), (S 2), (S 3))
  $t.Controls.Add($c, $col, $row)
}
# (the layer split's models run on real cards so far: docs/multi-gpu.md)
$script:layerRun = "On real cards so far: Qwen4 35B, Qwen3.8 27B, Gemma 4 E4B; other models on simulated ones."
$script:splitText = @{ tensor = "Every card works on every token: for alike cards on fast links."
  layer = "Each card holds some of the layers: for unlike cards or slow links." }
# the cards' rows, built once a list; Update-GpuRows then sets what they say
function Build-GpuRows {
  $gpuBox.SuspendLayout()
  foreach ($c in @($gpuBox.Controls)) { $c.Dispose() }
  $gpuBox.Controls.Clear(); $gpuBox.RowStyles.Clear(); $script:gpuRows = @{}
  $labels = Get-GpuLabels $script:gpus; $n = 0
  foreach ($g in $script:gpus) {
    # (two rows a card: the second one, for the last column, is there in a narrow window only, Fit-GpuBox)
    foreach ($h in 30, 0) {
      [void]$gpuBox.RowStyles.Add((New-Object System.Windows.Forms.RowStyle("Absolute", (S $h)))) }
    $cb = New-Check $labels[$g.pci]; $cb.Tag = $g.pci
    $cb.Add_CheckedChanged({ param($s) if (-not $script:gpuFilling) {
      Set-GpuChoice (Set-GpuTick $script:gpuSel $s.Tag $s.Checked) } })
    Add-GpuCell $gpuBox $cb 0 $n
    $k = 1
    foreach ($x in (Get-GpuFree $g), (Get-GpuLink $g)) {
      $l = New-Label $x; $l.ForeColor = $Pal.sub; Add-GpuCell $gpuBox $l $k $n; $k++ }
    # (the last column: where the model would be, or in a split the card's place: main, 2nd, 3rd)
    $mb = New-Object System.Windows.Forms.CheckBox; $mb.Appearance = "Button"; $mb.AutoSize = $false
    $mb.AutoCheck = $false
    $mb.Size = New-Object System.Drawing.Size((S 46), (S 25)); $mb.FlatStyle = "Flat"; $mb.TextAlign = "MiddleCenter"
    $mb.Tag = $g.pci
    $mb.FlatAppearance.BorderColor = $Pal.line; $mb.FlatAppearance.CheckedBackColor = $Pal.accent
    $mb.Add_Click({ param($s) Set-GpuChoice (Set-GpuMain $script:gpuSel $s.Tag) })
    Hook-Tip $mb ("The main card holds the parts that are not split and answers the requests: the fastest card on " +
      "the fastest link. Click another card's button to make it the main one.")
    $where = New-Label ""; $where.ForeColor = $Pal.sub
    $st = New-GpuPanel 2; Add-GpuCell $st $mb 0 0 0; Add-GpuCell $st $where 1 0 0; Add-GpuCell $gpuBox $st 3 $n
    $mb.Margin = New-Object System.Windows.Forms.Padding(0, 0, (S 6), 0)
    $where.Margin = New-Object System.Windows.Forms.Padding(0)
    $st.Margin = New-Object System.Windows.Forms.Padding((S 3), 0, 0, 0)
    $script:gpuRows[$g.pci] = @{ box = $cb; main = $mb; where = $where; gpu = $g; label = $labels[$g.pci]
      state = $st; row = $n }
    $n += 2
  }
  $script:gpuNarrow = $null
  $gpuBox.ResumeLayout()
  Fit-Rows
}
# the block in $width pixels: too narrow for a card's whole line, its last column (where the model would be, or the main
# button) stands below its name, so the main card can be chosen at every width
function Fit-GpuBox([int]$width) {
  $splitWhy.MaximumSize = New-Object System.Drawing.Size([math]::Max((S 120), $width - $gpuLbl.Width - (S 24)), 0)
  $narrow = $width -lt (S 495)
  if ($script:gpuNarrow -eq $narrow) { return }
  $script:gpuNarrow = $narrow
  $chunkLbl.Text = $(if ($narrow) { "Chunk" } else { "Prompt chunk" })
  $gpuBox.SuspendLayout()
  foreach ($r in $script:gpuRows.Values) {
    $gpuBox.RowStyles[$r.row + 1].Height = $(if ($narrow) { S 28 } else { 0 })
    if ($narrow) {
      $gpuBox.SetCellPosition($r.state, (New-Object System.Windows.Forms.TableLayoutPanelCellPosition(0, ($r.row + 1))))
      $gpuBox.SetColumnSpan($r.state, 3)
    } else {
      $gpuBox.SetColumnSpan($r.state, 1)
      $gpuBox.SetCellPosition($r.state, (New-Object System.Windows.Forms.TableLayoutPanelCellPosition(3, $r.row)))
    }
    $r.state.Margin = New-Object System.Windows.Forms.Padding((S $(if ($narrow) { 18 } else { 3 })), 0, 0, 0)
  }
  $gpuBox.ResumeLayout()
}
# the reasons a split cannot run here, for this model and these cards
function Get-GpuSplitReasons {
  $lo = Get-SwRow $script:catalog "split_layer"
  $st = Get-SwState; $st.gpus = [math]::Max(2, @($script:gpuSel).Count)
  if ($st.pc -notcontains "multi-gpu") { $st.pc = @($st.pc) + "multi-gpu" }  # (cards of two kinds of driver too)
  return Get-SplitReasons $script:gpus $script:gpuSel $(if ($lo) { Get-SwReason $script:catalog $lo $st } else { "" })
}
function Update-GpuRows {
  if (-not (Test-GpuList)) { return }
  $many = @($script:gpuSel).Count -ge 2
  $m = Sel-Entry
  $why = Get-GpuSplitReasons
  $split = Get-Split $why $script:gpuSel $script:gpuSplit
  $script:gpuFilling = $true
  try {
    foreach ($pci in @($script:gpuRows.Keys)) {
      $r = $script:gpuRows[$pci]; $g = $r.gpu
      $on = @($script:gpuSel) -contains $pci
      $i = [array]::IndexOf(@($script:gpuSel), $pci) + 1
      $p = $script:gpuPlan[$pci]
      if (-not $p -and $m) { $p = Get-GpuEstimate $g ([double]$m.bytes) ([bool]$m.moe) (Get-RamBytes) }
      $no = $p -and "$($p.where)" -eq "no" -and -not $p.estimate -and -not $p.busy
      $r.box.Checked = $on
      $r.box.Enabled = $on -or $many -or -not $no  # (a card too small alone may still hold a part of the model)
      $r.main.Visible = $many -and $on; $r.main.Checked = $i -eq 1
      $r.main.Text = $(if ($i -gt 0) { Get-OrderWord $i } else { "" }); Paint-Choice $r.main
      $slow = $many -and $on -and $split -eq "tensor" -and (Test-GpuSlowLink $g)
      $held = $(if ($many -and $on) { Get-HeldText $script:gpuPlan["all"] ($i - 1) } else { "" })
      $r.where.Text = $(if ($many -and $on) {
        (@($(if ($slow) { $held -replace '^holds ', '' } else { $held }), $(if ($slow) { "slow link" })) |
          Where-Object { $_ }) -join ", " } else { Get-WhereText $p })
      $tips.SetToolTip($r.where, $(if ($slow) {
        "A tensor split passes data between the cards for every token: a layer split may be faster on this link."
        } else { Get-WhereText $p -Full }))
      $r.where.ForeColor = $(if ($slow -or ($p -and $p.busy)) { $Pal.warn }
        elseif ($script:gpuPlanOld) { $Pal.line } else { $Pal.sub })
      $r.box.AccessibleName = (@($r.label, (Get-GpuFree $g), (Get-GpuLink $g),
        $(if ($many -and $on) { $r.where.Text } else { Get-WhereText $p -Full }),
        $(if ($many -and $on) { Get-OrderWord $i } else { "" })) | Where-Object { $_ }) -join ", "
      $r.main.AccessibleName = "Main card: " + $r.label
    }
    Update-Choices $splitPanel @([pscustomobject]@{ value = "tensor"; label = "Tensor split" }, [pscustomobject]@{
      value = "layer"; label = "Layer split" }) $split {
      param($v) -not $why[$v]
    } ("Tensor split: " + $script:splitText.tensor + "`r`nLayer split: " + $script:splitText.layer +
      " " + $script:layerRun)
    $splitWhy.Text = (@($(if ($split) { $script:splitText[$split] }),
      $(if ($why.tensor) { "Tensor split $($why.tensor)." }), $(if ($why.layer) { "Layer split $($why.layer)." })) |
      Where-Object { $_ }) -join "`r`n"
  } finally { $script:gpuFilling = $false }
  Show-GpuParts; Update-GridFit
}
# the model table's "Fits" and "Auto context" for the ticked cards, where they are not the one card the list's own
# figures are for: the selected model from its plan, the others by the estimate
function Get-GpuFit($m, [bool]$selected) {
  $r = @{ fit = "-"; ctx = "-" }
  if (-not @($script:gpuSel).Count) { return $r }
  $p = $(if ($selected) { $script:gpuPlan["all"] } else { $null })
  if ($p -and $p.ctx) { $r.ctx = "{0:N0}" -f [int]$p.ctx }
  if (-not $p) {
    $c = @($script:gpus | Where-Object { $script:gpuSel -contains $_.pci })
    $p = Get-GpuEstimate (Get-GpuTogether $c) ([double]$m.bytes) ([bool]$m.moe) (Get-RamBytes)
  }
  $r.fit = Get-FitOfPlan $p
  return $r
}
function Update-GridFit {
  $other = Test-GpuOther
  foreach ($row in $grid.Rows) {
    $g = $row.Cells["model"].Tag
    if (-not $g -or -not $g.entries[0].supported) { continue }
    $e = $g.entries[0]
    $v = $(if ($other) { Get-GpuFit $e $row.Selected } else {
      @{ fit = Get-FitWord $e; ctx = $(if ($e.ctx) { "{0:N0}" -f $e.ctx } else { "-" }) } })
    if ($row.Cells["fit"].Value -ne $v.fit) { $row.Cells["fit"].Value = $v.fit }
    if ($row.Cells["ctx"].Value -ne $v.ctx) { $row.Cells["ctx"].Value = $v.ctx }
  }
}
function Show-GpuParts {
  $list = Test-GpuList; $many = $list -and @($script:gpuSel).Count -ge 2
  foreach ($c in $script:gpuParts) { $c.Visible = $list }
  foreach ($c in $script:splitParts) { $c.Visible = $many }
  $gpuNoteLbl.Text = (@($script:gpuNote, (Get-BusyNote $script:gpuPlan["all"])) | Where-Object { $_ }) -join "`r`n"
  $gpuNoteLbl.Visible = $list -and [bool]$gpuNoteLbl.Text
}
# the ticked cards changed (by a click, a model's saved choice, a preset): the options Start passes follow
function Set-GpuChoice($sel, [string]$split = $script:gpuSplit) {
  $script:gpuSel = @($sel | Where-Object { $_ }); $script:gpuSplit = $split
  Sync-GpuFields
  Update-Switches; Update-Fit
  Request-GpuPlan
  Update-StartButton
}
function Sync-GpuFields {
  if (-not (Test-GpuList)) { return }
  $n = @($script:gpuSel).Count
  $script:over["gpus"] = [double][math]::Max(1, $n)
  $script:over["gpu_order"] = Get-GpuOrderText $script:gpus $script:gpuSel
  if ($n -ge 2) {
    if ((Get-Split (Get-GpuSplitReasons) $script:gpuSel $script:gpuSplit) -eq "layer") {
      $script:optChoice["split_layer"] = "on" }
    else { $script:optChoice.Remove("split_layer") }
  }
  Put-Field "gpus" $script:over["gpus"]; Put-Field "gpu_order" $script:over["gpu_order"]
}
# why Start cannot run ("": it can)
function Get-GpuStartReason {
  if (-not (Test-GpuList) -or -not (Sel-Group)) { return "" }
  if (-not @($script:gpuSel).Count) { return "Choose a GPU" }
  if (@($script:gpuSel).Count -ge 2 -and -not (Get-Split (Get-GpuSplitReasons) $script:gpuSel $script:gpuSplit)) {
    return "These cards cannot share this model" }
  # (memory another program uses now: Start stays on, Get-BusyNote says it)
  $p = $script:gpuPlan["all"]
  if ($p -and "$($p.where)" -eq "no" -and -not $p.busy -and -not $script:gpuPlanOld) {
    return "The model does not run on this choice" }
  return ""
}
# a model selected: its saved cards, else the ones a start uses today (the order and count set by hand before the
# list, the automatic preset's count, else the driver's first or best-linked card)
function Load-GpuChoice {
  $g = Sel-Group
  if (-not (Test-GpuList) -or -not $g) { return }
  $key = "$($g.path)"
  if ($script:gpuModel -eq $key) { return }
  $script:gpuModel = $key; $script:gpuNote = ""; $script:gpuPlan = @{}
  $saved = (Read-GpuChoices $gpuFile)[$key.ToLower()]
  $sel = @(); $split = $(if ($script:optChoice0["split_layer"] -eq "on") { "layer" } else { "tensor" })
  if ($saved) {
    $r = Get-SavedGpus $script:gpus $saved
    $sel = $r.sel
    if ($saved.split) { $split = $saved.split }
    if ($r.gone) { $script:gpuNote = $(if ($r.gone -eq 1) {
      "A card used last for this model is no longer there." } else {
      "$($r.gone) cards used last for this model are no longer there." }) }
  }
  if (-not @($sel).Count) {
    $n = [math]::Max([int]$script:gpuText.count, @("$($script:gpuText.order)" -split ',' | Where-Object { $_ }).Count)
    $sel = Get-GpusByOrder $script:gpus $script:gpuText.order $(if ($n) { $n } else {
      $script:gpuAuto }) $script:gpuStart
  }
  $script:gpuSel = @($sel); $script:gpuSplit = $split
  Sync-GpuFields
}
function Save-CurrentGpus {
  $g = Sel-Group
  if (-not (Test-GpuList) -or -not $g -or -not $g.path -or -not @($script:gpuSel).Count) { return }
  try { Save-GpuChoice $gpuFile "$($g.path)" $script:gpuSel $script:gpuSplit } catch {
    $msg.Text = "The GPU choice could not be saved: $($_.Exception.Message)" }
}
# the list arrived (serverz --list-gpus --json)
function Set-GpuList($o) {
  $script:gpus = @(@($o.gpus) | Where-Object { $_ -and $_.pci })
  $script:gpuStart = [int]$o.start
  if (-not (Test-GpuList)) { Show-GpuParts; return }
  Build-GpuRows
  $have = @($script:gpus | ForEach-Object { "$($_.pci)" })
  $script:gpuSel = @(@($script:gpuSel) | Where-Object { $have -contains $_ })
  if (-not $script:gpuSel.Count) { $script:gpuModel = "" }
  Apply-Auto
  Load-GpuChoice; Update-Switches; Update-Fit
  Request-GpuPlan
}
# a preset's GPUs, or the order typed in Advanced: the cards ticked; without either the ticked cards stay
function Use-GpuFields {
  if (-not (Test-GpuList)) { return }
  $order = "$($script:over['gpu_order'])"; $n = @($order -split ',' | Where-Object { $_ }).Count
  if ($script:over.ContainsKey("gpus") -or $n) {
    $script:gpuModel = "$((Sel-Group).path)"; $script:gpuNote = ""
    $script:gpuSel = Get-GpusByOrder $script:gpus $order ([math]::Max($n, [int]$script:over["gpus"])) $script:gpuStart
    if ("$($script:optChoice['split_layer'])" -eq "on") { $script:gpuSplit = "layer" }
  }
  Sync-GpuFields
}
$gpuOrderBox.Add_Leave({
    if (-not (Test-GpuList) -or $gpuOrderBox.Text.Trim() -eq (Get-GpuOrderText $script:gpus $script:gpuSel)) { return }
    if ($gpuOrderBox.Text.Trim() -notmatch '^\d+(,\d+)*$') { Sync-GpuFields; return }
    $n = @($gpuOrderBox.Text -split ',').Count
    Set-GpuChoice (Get-GpusByOrder $script:gpus $gpuOrderBox.Text $n $script:gpuStart)
  })
function Update-StartButton {
  $why = Get-ModeStartReason
  if (-not $why) { $why = Get-GpuStartReason }
  $startBtn.Text = $(if ($why -like "Choose a*") { $why } else { "Start" })
  $startBtn.Enabled = -not $why -and -not ($script:actProc -and -not $script:actProc.HasExited) -and
    $grid.SelectedRows.Count -gt 0
}
# (the ticked cards are not the one card the model list's memory figures are for)
function Test-GpuOther {
  if (-not (Test-GpuList)) { return $false }
  $st = @($script:gpus | Where-Object { [int]$_.number -eq $script:gpuStart })[0]
  return @($script:gpuSel).Count -ne 1 -or -not $st -or $script:gpuSel[0] -ne $st.pci
}
# the ticked cards together, in one line
function Get-GpuSumText {
  $n = @($script:gpuSel | ForEach-Object { $script:gpuRows[$_].label })
  if (-not $n.Count) { return "Choose a GPU under Run on." }
  $t = $(if ($n.Count -eq 1) { "Runs on: " + $n[0] } else {
      $sp = Get-Split (Get-GpuSplitReasons) $script:gpuSel $script:gpuSplit
      "Runs on: " + $n[0] + " (main), " + (($n | Select-Object -Skip 1) -join ", ") + $(if ($sp) {
        ", $sp split" } else { ": these cards cannot share this model" }) })
  $p = $script:gpuPlan["all"]
  if ($p -and -not $script:gpuPlanOld) {
    $t += "`r`n" + $(if ($p.chunk) { "Prompt chunks of {0:N0}: " -f [int]$p.chunk } else { "" }) + (Get-WhereText $p)
  }
  return $t
}
# the list asked for in the background: a driver may take seconds to answer
function Start-GpuList {
  if ($env:ARC_SELFTEST_GPUS) { return }
  if ($script:gpuProc -and -not $script:gpuProc.HasExited) { return }
  $e = Exe
  if (-not (Test-Path -LiteralPath $e)) { return }
  Remove-Item -LiteralPath $script:gpuOut -ErrorAction SilentlyContinue
  $script:gpuProc = Start-Process -FilePath $e -ArgumentList "--list-gpus", "--json" -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $script:gpuOut -RedirectStandardError (Join-Path $env:TEMP "zero-launcher-gpus.err")
}
$script:gpuSim = $env:ARC_SELFTEST_GPUS
function Check-GpuList {
  $f = ""
  if ($script:gpuSim) { $f = $script:gpuSim; $script:gpuSim = "" }
  elseif ($script:gpuProc -and $script:gpuProc.HasExited) { $f = $script:gpuOut; $script:gpuProc = $null }
  if (-not $f) { return }
  $o = $null
  try { $o = Get-Content -Encoding UTF8 -LiteralPath $f -Raw | ConvertFrom-Json } catch {}
  if ($o) { Set-GpuList $o }  # (no list: the window stays as with one GPU)
}
# ---- where the model would be on each card and on the ticked ones, by the load's own plan (zero-server -PlanGpus, a
# second or two in the background). The lines wanted are looked at from the window's timer, so a burst of changes is one
# plan; the lines of choices planned before are kept, and the old ones stay greyed until the new ones are there
$script:planDue = $false; $script:planLines = @{}; $script:planProc = $null; $script:planAsked = @()
$script:planOut = Join-Path $env:TEMP "zero-launcher-plan.json"
$script:planAt = Get-Date  # (when the last plan came)
function Request-GpuPlan {
  $script:planDue = $true
  if ((Test-GpuList) -and $env:ARC_SELFTEST_PLAN) {
    $o = Get-Content -Encoding UTF8 -LiteralPath $env:ARC_SELFTEST_PLAN -Raw | ConvertFrom-Json
    $script:gpuPlan = @{}; foreach ($p in $o.PSObject.Properties) { $script:gpuPlan[$p.Name] = $p.Value }
  }
  Update-GpuRows; Update-Summary
}
# the choices the window shows: @{ address or "all" = the text of serverz --plan-gpus }
function Get-PlanChoices {
  $c = [ordered]@{}
  foreach ($g in $script:gpus) { $c["$($g.pci)"] = "$($g.number)" }
  if (@($script:gpuSel).Count) {
    $c["all"] = Get-GpuOrderText $script:gpus $script:gpuSel
    if (@($script:gpuSel).Count -ge 2) {
      $sp = Get-Split (Get-GpuSplitReasons) $script:gpuSel $script:gpuSplit
      if (-not $sp) { $c.Remove("all") } elseif ($sp -eq "layer") { $c["all"] += ":layer" }
    }
  }
  return $c
}
# a line that is "no" only for memory in use now is asked again every 10 seconds while the window is in front
function Clear-BusyPlans {
  $b = @($script:planLines.Keys | Where-Object { $script:planLines[$_] -and $script:planLines[$_].busy })
  foreach ($k in $b) { $script:planLines.Remove($k) }
  return $b.Count -gt 0
}
function Check-GpuPlan {
  if ($env:ARC_SELFTEST_PLAN -or -not (Test-GpuList)) { return }
  $again = $false
  if (-not $script:planProc -and -not $script:planDue -and $form.ContainsFocus -and
      ((Get-Date) - $script:planAt).TotalSeconds -ge 10 -and
      @($script:gpuPlan.Values | Where-Object { $_.busy }).Count) {
    $again = Clear-BusyPlans; $script:planDue = $again
  }
  if ($script:planProc) {
    if (-not $script:planProc.HasExited) { return }
    $o = $null
    try { $o = Get-Content -Encoding UTF8 -LiteralPath $script:planOut -Raw | ConvertFrom-Json } catch {}
    # (no line for a choice: asked once, not again and again; the estimate stays)
    foreach ($t in $script:planAsked) {
      $script:planLines[$script:planFor + "|" + $t] = $(if ($o) { $o.$t } else { $null }) }
    $script:planProc = $null; $script:planDue = $true; $script:planAt = Get-Date
  }
  if (-not $script:planDue) { return }
  $script:planDue = $false
  if (-not (Sel-Entry)) { return }
  $script:planning = $true
  try { $a = Get-StartArgs -ForPlan } finally { $script:planning = $false }
  if ($null -eq $a) { return }
  $key = "$((Sel-Group).path)|" + ($a -join " ") + "|" + [bool]$script:running
  $c = Get-PlanChoices
  $ask = @($c.Values | Where-Object { -not $script:planLines.ContainsKey("$key|$_") } | Select-Object -Unique)
  if ($ask.Count) {
    if (-not $again) { $script:gpuPlanOld = $true }  # (asked again for the same choices: the lines stay as they are)
    $script:planFor = $key; $script:planAsked = $ask
    $x = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$arcServer`"") + $a +
      @("-Port", [int]$portBox.Value, "-PlanGpus", ('"' + ($ask -join ";") + '"'), "-PlanModels",
        "`"$($script:listOut)`"")
    if ($env:ARC_SELFTEST_GPUS) { $x += @("-PlanCards", "`"$($env:ARC_SELFTEST_GPUS)`"") }
    Remove-Item -LiteralPath $script:planOut -ErrorAction SilentlyContinue
    $script:planProc = Start-Process -FilePath $shell -ArgumentList $x -WindowStyle Hidden -PassThru `
      -RedirectStandardOutput $script:planOut -RedirectStandardError (Join-Path $env:TEMP "zero-launcher-plan.err")
  } else {
    $script:gpuPlanOld = $false; $script:gpuPlan = @{}
    foreach ($k in $c.Keys) { $l = $script:planLines["$key|$($c[$k])"]; if ($l) { $script:gpuPlan[$k] = $l } }
  }
  Update-GpuRows; Update-Summary; Update-StartButton
}
