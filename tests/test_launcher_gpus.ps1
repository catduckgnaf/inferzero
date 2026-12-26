# The Windows launcher's list of GPUs (docs/launcher-design.md): the rules of scripts\launcher-gpus.ps1 on made-up
# cards: 1, 2 and 4 GPUs, two of one name, one too small, no PCIe value, a card gone since the last start. No GPU, no
# window: the lines that draw are not reached. Windows PowerShell 5.1 and 7.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$src = Get-Content -Encoding UTF8 -LiteralPath (Join-Path $root "scripts\launcher-gpus.ps1") -Raw
. ([scriptblock]::Create(($src -split '# ---- the window''s part')[0]))
$script:bad = 0; $script:n = 0
function Check([string]$what, $got, $want) {
  $script:n++
  if ("$got" -cne "$want") { $script:bad++; Write-Host "FAILED ${what}: got '$got', expected '$want'" }
}
function Card($number, $name, $pci, $id, $gb, $free, $gen = 0, $width = 0, $gbps = 0, $driver = 0,
  $integrated = $false) {
  [pscustomobject]@{ number = $number; driver = $driver; name = "Intel(R) Arc(TM) $name Graphics"; pci = $pci; id = $id
    integrated = $integrated
    total_bytes = $gb * 1GB; free_bytes = $(if ($free) { $free * 1GB } else { $null }); pcie_gen = $gen
    pcie_width = $width
    pcie_max_gen = $gen; pcie_max_width = $width; to_gpu_gbps = $gbps; from_gpu_gbps = $gbps }
}
$b70 = Card 0 "Pro B70" "0000:03:00.0" "0xe223" 30.3 29.7 5 16
$b60a = Card 1 "Pro B60" "0000:07:00.0" "0xe211" 22.8 22.2 4 4
$b60b = Card 2 "Pro B60" "0000:0b:00.0" "0xe211" 22.8 3.1 5 8
$a770 = Card 3 "A770" "0000:85:00.0" "0x56a0" 15.6 0 0 0 6.4 1
$igpu = Card 4 "B390" "0000:00:02.0" "0xb080" 20.4 12 0 0 0 2 $true
$four = @($b70, $b60a, $b60b, $a770)

$l = Get-GpuLabels $four
Check "name" $l[$b70.pci] "Arc Pro B70"
Check "alike, slot 1" $l[$b60a.pci] "Arc Pro B60 (slot 1)"
Check "alike, slot 2" $l[$b60b.pci] "Arc Pro B60 (slot 2)"
Check "one GPU" (Get-GpuLabels @($igpu))[$igpu.pci] "Arc B390"
Check "size as sold" ((@($b70, $b60a, $a770, $igpu) |
  ForEach-Object { Get-GpuSize $_ }) -join ",") "32 GB,24 GB,16 GB,20 GB"
Check "free" (Get-GpuFree $b60b) "3 of 24 GB free"
Check "free not known" (Get-GpuFree $a770) "16 GB"
Check "links" ((@($b70, $b60a, $a770, $igpu) |
  ForEach-Object { Get-GpuLink $_ }) -join "|") "PCIe 5.0 x16|PCIe 4.0 x4|PCIe 6 GB/s|built in"
$none = Card 0 "B580" "0000:04:00.0" "0xe20b" 11.7 11
Check "no PCIe value" (Get-GpuLink $none) "link not known"
Check "slow links" ((@($b70, $b60a, $b60b, $a770, $igpu, $none) |
  ForEach-Object { Test-GpuSlowLink $_ }) -join ",") "False,True,False,True,False,False"

# ticks: in the order ticked, the first is the main card; unticked and ticked again goes last
$s = @(); foreach ($p in $b60a.pci, $b70.pci, $a770.pci) { $s = Set-GpuTick $s $p $true }
Check "tick order" (Get-GpuOrderText $four $s) "1,0,3"
$s = Set-GpuTick (Set-GpuTick $s $b60a.pci $false) $b60a.pci $true
Check "ticked again: last" (Get-GpuOrderText $four $s) "0,3,1"
$s = Set-GpuMain $s $a770.pci
Check "another main card" (Get-GpuOrderText $four $s) "3,0,1"
Check "ticked twice" (Get-GpuOrderText $four (Set-GpuTick $s $b70.pci $true)) "3,0,1"
$s = Set-GpuTick (Set-GpuTick (Set-GpuTick $s $a770.pci $false) $b70.pci $false) $b60a.pci $false
Check "nothing ticked" @($s).Count 0
Check "order words" ((1..4 | ForEach-Object { Get-OrderWord $_ }) -join ",") "main,2nd,3rd,4th"

# the splits
$r = Get-SplitReasons $four @($b60a.pci, $b60b.pci) ""
Check "alike cards: tensor" (Get-Split $r @(1, 2) "tensor") "tensor"
Check "alike cards: layer asked" (Get-Split $r @(1, 2) "layer") "layer"
$r = Get-SplitReasons $four @($b70.pci, $b60b.pci) ""
Check "unlike cards" "$($r.tensor)/$(Get-Split $r @(1, 2) 'tensor')" "needs cards with the same chip/layer"
$b50 = Card 5 "Pro B50" "0000:8a:00.0" "0xe212" 15.6 15 5 8
$r = Get-SplitReasons @($b60a, $b50) @($b60a.pci, $b50.pci) ""
Check "a B60 with a B50: tensor" "$($r.tensor)/$(Get-Split $r @(1, 2) 'tensor')" "/tensor"
Check "chips" ((@("0xe20b", "0xE20C", "0xe222", "0xe223", "0x56a0") | ForEach-Object { Get-GpuDie $_ }) -join ",") `
  "bmg-g21,bmg-g21,bmg-g31,bmg-g31,0x56a0"
$r = Get-SplitReasons $four @($b70.pci, $b60b.pci) "for models other than DeepSeek only"
Check "no split runs" (Get-Split $r @(1, 2) "tensor") ""
Check "one card: no split" (Get-Split $r @(1) "tensor") ""

# numbers to cards: the order typed, the count alone, a number that is not there
Check "order" (Get-GpuOrderText $four (Get-GpusByOrder $four "2,0" 2 0)) "2,0"
Check "the start's card" (Get-GpuOrderText $four (Get-GpusByOrder $four "" 0 1)) "1"
Check "a count: alike cards first" (Get-GpuOrderText $four (Get-GpusByOrder $four "1" 2 0)) "1,2"
Check "a number not there" (Get-GpuOrderText $four (Get-GpusByOrder $four "9" 1 0)) ""

# where the model would be
Check "estimate: fits" (Get-WhereText (Get-GpuEstimate $b70 20GB $false 64GB)) "should fit on the GPU"
Check "estimate: RAM" (Get-WhereText (Get-GpuEstimate $b60b 20GB $false 64GB)) "about 18 GB in RAM, slower"
Check "estimate: SSD" (Get-WhereText (Get-GpuEstimate $b60b 60GB $true 32GB)) "part on SSD, much slower"
Check "estimate: too big" (Get-WhereText (Get-GpuEstimate $igpu 20GB $false 32GB) -Full) "cannot run: too little memory"
Check "plan: a reason" (Get-WhereText ([pscustomobject]@{
  where = "no"; reason = "3 GB short" }) -Full) "cannot run: 3 GB short"

# "no" only for memory in use now: said so, and Start stays on
$busy = [pscustomobject]@{ where = "no"; busy = $true; reason = "1.2 GB more than a card has free" }
Check "busy" (Get-WhereText $busy -Full) "not now: 1.2 GB more than a card has free"
Check "busy: the table" (Get-FitOfPlan $busy) "in use"
Check "busy: the note" ((Get-BusyNote $busy) -like `
  "Other programs use*Not now: 1.2 GB*start anyway*") $true
Check "not busy: no note" (Get-BusyNote ([pscustomobject]@{ where = "no" })) ""
function Sel-Group { return $true }
$t = $null; $e = $null
$ast = [Management.Automation.Language.Parser]::ParseFile(
  (Join-Path $PSScriptRoot "..\scripts\launcher-gpus.ps1"), [ref]$t, [ref]$e)
foreach ($f in "Test-GpuList", "Get-GpuStartReason", "Clear-BusyPlans") {  # (from the window's part)
  . ([scriptblock]::Create($ast.Find({ param($x)
    $x -is [Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq $f }, $true).Extent.Text))
}
$script:gpus = $four; $script:gpuSel = @($b70.pci); $script:gpuPlan = @{ all = $busy }
Check "busy: Start on" (Get-GpuStartReason) ""
$script:gpuPlan = @{ all = [pscustomobject]@{ where = "no" } }
Check "too big: Start off" (Get-GpuStartReason) "The model does not run on this choice"
$script:planLines = @{ a = $busy; b = $null; c = [pscustomobject]@{ where = "gpu" } }
Check "asked again: only the busy lines" `
  "$(Clear-BusyPlans)/$(($script:planLines.Keys | Sort-Object) -join ',')" "True/b,c"

# a split: what each card holds, the main one first; the table's word for the cards together
$p2 = [pscustomobject]@{ where = "gpu"; cards = @(12GB, 9.6GB, 1000) }
Check "held" ((0..3 | ForEach-Object { Get-HeldText $p2 $_ }) -join "|") "holds 12 GB|holds 10 GB||"
Check "held: no plan yet" (Get-HeldText $null 0) ""
Check "together" (Get-FitOfPlan (Get-GpuEstimate (Get-GpuTogether @($b60a, $b60b)) 20GB $true 32GB)) "fits"
Check "together: integrated" (Get-GpuTogether @($b70, $igpu)).integrated $false
Check "the table's words" ((@("gpu", "ram", "ssd", "no") | ForEach-Object {
  Get-FitOfPlan ([pscustomobject]@{ where = $_ }) }) -join "|") "fits|RAM|SSD (slow)|too big"

# the window's own classes compile: the launcher takes Windows' plain boxes without a word when they do not
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$t = $null; $e = $null
$ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $PSScriptRoot "..\scripts\zero-launcher.ps1"),
  [ref]$t, [ref]$e)
foreach ($c in "ArcWin", "ArcUi.ComboBox") {
  $if = $ast.Find({ param($x) $x -is [Management.Automation.Language.IfStatementAst] -and
    "$($x.Clauses[0].Item1)" -like "*`"$c`" -as*" }, $true)
  if ($if) { . ([scriptblock]::Create($if.Extent.Text)) }
  Check "compiles: $c" ([bool]($c -as [type])) $true
}

# saved per model by address: read back, another model kept, a card gone
$f = Join-Path $env:TEMP "test-gpu-choice-$PID.tsv"
try {
  Save-GpuChoice $f "C:\m\One.gguf" @($b60b.pci, $b70.pci) "layer"
  Save-GpuChoice $f "C:\m\Two.gguf" @($a770.pci) ""
  Save-GpuChoice $f "c:\M\one.gguf" @($b70.pci, $a770.pci) "layer"
  $h = Read-GpuChoices $f
  Check "models saved" $h.Count 2
  $v = $h["c:\m\one.gguf"]
  Check "read back" "$($v.cards -join ' ') $($v.split)" "$($b70.pci) $($a770.pci) layer"
  $g = Get-SavedGpus @($b70, $b60a) $v
  Check "one gone" "$($g.sel -join ' ') $($g.gone)" "$($b70.pci) 1"
  $g = Get-SavedGpus @($b60a, $b60b) $v
  Check "all gone" "$(@($g.sel).Count) $($g.gone)" "0 2"
} finally { Remove-Item -LiteralPath $f -ErrorAction SilentlyContinue }
if ($script:bad) { Write-Host "$($script:bad) of $($script:n) FAILED"; exit 1 }
Write-Host "ALL OK ($($script:n) checks)"
