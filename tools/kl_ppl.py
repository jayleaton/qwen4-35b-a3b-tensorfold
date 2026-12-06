"""Perplexity of each KL window from a flashnext-rows dump: kl_ppl.py ROWS IDS_DIR (a sanity check on the rows)."""
import json, sys, numpy as np
V=248320; r=np.memmap(sys.argv[1],dtype=np.uint16,mode="r").reshape(-1,V)
at=0
for i in range(6):
    ids=json.load(open(f"{sys.argv[2]}/kl-{i:02d}.json")); n=len(ids); nll=[]
    for s in range(at, at+n-1, 256):
        e=min(s+256, at+n-1); x=(r[s:e].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
        m=x.max(1,keepdims=True); lse=(m+np.log(np.exp(x-m).sum(1,keepdims=True)))[:,0]
        nxt=np.array(ids[s-at+1:e-at+1]); nll.append(lse-x[np.arange(e-s),nxt])
    nll=np.concatenate(nll); print(f"window {i}: ppl {np.exp(nll.mean()):.3f}"); at+=n
