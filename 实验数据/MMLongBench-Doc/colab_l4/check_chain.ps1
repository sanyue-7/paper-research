# Keepalive + incremental download + auto-stop for the Exp 10 k30 / Exp 10b dense chain.
$S = "pdf-sparse-l4"
$py = @'
import os, subprocess
d="/content/pdf_sparse_exp"
r = subprocess.run(["pgrep","-f","14_l4_budget_curve"], capture_output=True, text=True)
done = os.path.exists(f"{d}/chain_done.flag")
print("ALIVE" if r.returncode==0 else "NOT_RUNNING", "| CHAIN_DONE:", done)
for lg in ["exp10_full28_k30.log","exp10b_dense.log"]:
    p=f"{d}/{lg}"
    if os.path.exists(p):
        L=[x for x in open(p,errors="replace").read().splitlines() if x.startswith("  rec=") or x.startswith("  ") and "|" in x and "ALL=" in x or "Error" in x or "DONE" in x]
        print(f"--- {lg}: {sum(1 for x in L if x.startswith('  rec='))} arm-runs ---"); print("\n".join(L[-4:]))
'@
$out = ($py | colab exec -s $S --timeout 30 2>&1 | Select-String -NotMatch "new version|colab update|silence" | Out-String)
Write-Output $out.Trim()
foreach ($f in @("l4_exp10_full28_k30.json","exp10_full28_k30.log","l4_exp10b_full28_dense_t5241.json","exp10b_dense.log")) {
    colab download -s $S "/content/pdf_sparse_exp/$f" "d:\colab\results\$f" 2>&1 | Select-String "Downloaded" | Out-Null
}
if ($out -match "CHAIN_DONE: True") {
    Write-Output "CHAIN DONE -> stopping session"
    colab stop -s $S 2>&1 | Select-String -NotMatch "new version|colab update|silence"
    colab sessions 2>&1 | Select-String -NotMatch "new version|colab update|silence"
    Write-Output "STOPPED"
}
