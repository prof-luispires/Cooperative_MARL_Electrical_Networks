import json, torch
from pathlib import Path
out={'torch':torch.__version__,'cuda':torch.version.cuda,'devices':[]}
for i in range(torch.cuda.device_count()):
 try:
  x=torch.randn(256,256,device=f'cuda:{i}'); y=x@x; torch.cuda.synchronize(i); out['devices'].append({'index':i,'name':torch.cuda.get_device_name(i),'capability':torch.cuda.get_device_capability(i),'ok':bool(torch.isfinite(y).all())})
 except Exception as e: out['devices'].append({'index':i,'ok':False,'error':str(e)})
Path('gpu_probe.json').write_text(json.dumps(out,indent=2)); print(out)
