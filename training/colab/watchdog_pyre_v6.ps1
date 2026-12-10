# Watchdog cron for pyre-v6 (A100 80GB high-mem). Every run: if the VM is gone, recreate it,
# re-upload scripts+token, and relaunch the kernel-attached trainer (which resumes from HF ckpt).
# If the VM is alive, do nothing. Guarded by a CU floor so it can't drain the balance to zero.
$ErrorActionPreference = "Continue"
$colab   = "C:\Users\HADES\.local\bin\colab.exe"
$session = "pyre-v6"
$log     = "C:\Users\HADES\Desktop\ai\qwen4-neon\training\colab\watchdog.log"
$CU_FLOOR = 8.0   # don't relaunch below this many compute units

$dir     = "C:\Users\HADES\Desktop\ai\qwen4-neon\training"
$scratch = "C:\Users\HADES\.gemini\antigravity\brain\a95169ca-1cee-4a9f-98d6-5836036cb2e2\scratch"
$token   = "C:\Users\HADES\.cache\huggingface\token"
# local -> remote uploads (new VM is empty, so re-upload everything)
$files = @{
  "$scratch\run_train.py"               = "/content/scripts/run_train.py"
  "$dir\qwen4\train_qwen4_unsloth.py"    = "/content/scripts/train_qwen4_unsloth.py"
  "$dir\qwen4\train_mimo9b_mythologia.py"= "/content/scripts/train_mimo9b_mythologia.py"
  "$dir\distill\compile_pyre_frontier_v4.py" = "/content/scripts/compile_pyre_frontier_v4.py"
  "$dir\colab\boot_v5.sh"                = "/content/scripts/boot_v5.sh"
  "$dir\colab\kernel_run.py"             = "/content/scripts/kernel_run.py"
  "$token"                               = "/content/.hf_token"
}

function Log($m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $log }

# --- is the VM alive? usage needs no runtime connection ---
$usage = (& $colab usage 2>&1) -join "`n"
$balance = if ($usage -match "balance:\s*([\d.]+)") { [double]$Matches[1] } else { 0 }
$active  = if ($usage -match "Active assignments:\s*(\d+)") { [int]$Matches[1] } else { 0 }

if ($active -ge 1) { Log "alive (active=$active, bal=$balance) - no action"; exit 0 }

Log "VM DOWN (active=0, bal=$balance) - attempting recovery"
if ($balance -lt $CU_FLOOR) { Log "balance $balance < floor $CU_FLOOR - NOT relaunching"; exit 0 }

# --- recreate (one attempt per tick; next tick retries if 503) ---
$new = (& $colab new -s $session --gpu A100 --high-mem 2>&1) -join "`n"
$sessions = (& $colab sessions 2>&1) -join "`n"
if ($sessions -notmatch $session) { Log "recreate failed (likely 503): $($new.Substring(0,[Math]::Min(120,$new.Length)))"; exit 0 }
Log "session recreated"

# --- re-upload (retry each a few times; endpoint 500s transiently) ---
& $colab ssh -s $session --force -- "mkdir -p /content/scripts /content/pyre-v4" 2>&1 | Out-Null
foreach ($kv in $files.GetEnumerator()) {
  for ($t=0; $t -lt 6; $t++) {
    $r = (& $colab upload $kv.Key $kv.Value -s $session 2>&1) -join "`n"
    if ($r -match "Uploaded") { break }
    Start-Sleep -Seconds 4
  }
}
& $colab ssh -s $session --force -- "chmod 600 /content/.hf_token; sed -i 's/\r`$//' /content/scripts/boot_v5.sh" 2>&1 | Out-Null
Log "re-uploaded scripts+token"

# --- relaunch kernel-attached trainer, detached so this tick returns; exec holds the kernel busy ---
Start-Process -WindowStyle Hidden -FilePath $colab `
  -ArgumentList @("exec","-s",$session,"-f","$dir\colab\kernel_run.py","--timeout","0")
Log "relaunched kernel-attached trainer (detached)"
exit 0
