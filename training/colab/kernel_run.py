# Runs inside the Colab kernel so the runtime stays active (not pruned).
# Emits a heartbeat + latest train.log line every 60s so the host can monitor without a second connection.
import os, subprocess, time

os.makedirs("/content/pyre-v4", exist_ok=True)
subprocess.run(["sed", "-i", "s/\\r$//", "/content/scripts/boot_v5.sh"], check=False)
p = subprocess.Popen(["bash", "/content/scripts/boot_v5.sh"])
TRAIN = "/content/pyre-v4/train.log"
t0 = time.time()
while p.poll() is None:
    time.sleep(60)
    mins = int((time.time() - t0) / 60)
    last = ""
    try:
        with open(TRAIN, "rb") as f:
            data = f.read()[-800:].replace(b"\r", b"\n")
        lines = [l for l in data.decode("utf-8", "replace").splitlines() if l.strip()]
        last = lines[-1] if lines else "(train.log empty)"
    except FileNotFoundError:
        last = "(no train.log yet — still in deps/data stage)"
    print(f"HB {mins}min | {last}", flush=True)
print(f"BOOT_EXITED rc={p.returncode}", flush=True)
