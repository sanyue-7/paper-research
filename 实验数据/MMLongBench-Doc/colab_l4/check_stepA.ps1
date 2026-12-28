# Keepalive + incremental download + auto-stop for Step A Wave 1 on Colab L4.
$S = "pdf-sparse-l4"
$py = @'
import os, subprocess
d = "/content/pdf_sparse_exp"
r = subprocess.run(["pgrep", "-f", "16_l4_heldout_eval"], capture_output=True, text=True)
done = os.path.exists(f"{d}/stepA_done.flag")
print("ALIVE" if r.returncode == 0 else "NOT_RUNNING", "| STEPA_DONE:", done)
for lg in ["stepA_wave1_k20.log", "stepA_wave1_k30.log"]:
    p = f"{d}/{lg}"
    if os.path.exists(p):
        lines = open(p, errors="replace").read().splitlines()
        recs = [x for x in lines if x.startswith("  rec=") or "EXCLUDE" in x or "DONE:" in x or "Error" in x or "Traceback" in x or x.startswith("================")]
        n_rec = sum(1 for x in lines if x.startswith("  rec="))
        print(f"--- {lg}: {n_rec} arm-runs ---")
        print("\n".join(recs[-6:]))
'@
$out = ($py | colab exec -s $S --timeout 30 2>&1 | Select-String -NotMatch "new version|colab update|silence" | Out-String)
Write-Output $out.Trim()
foreach ($f in @("l4_stepA_wave1_k20.json", "stepA_wave1_k20.log", "l4_stepA_wave1_k30.json", "stepA_wave1_k30.log")) {
    colab download -s $S "/content/pdf_sparse_exp/$f" "d:\colab\results\$f" 2>&1 | Select-String "Downloaded" | Out-Null
}
if ($out -match "STEPA_DONE: True") {
    Write-Output "STEPA DONE -> stopping session"
    colab stop -s $S 2>&1 | Select-String -NotMatch "new version|colab update|silence"
    colab sessions 2>&1 | Select-String -NotMatch "new version|colab update|silence"
    Write-Output "STOPPED"
}
