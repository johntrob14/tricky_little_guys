"""Cut a full Inkling-Small adapter down to the layers the 4-layer test model has. cut4.py SRC DST"""
import sys,os,re,shutil
from safetensors import safe_open; from safetensors.torch import save_file
s,d=sys.argv[1:]; os.makedirs(d,exist_ok=True); T={}
with safe_open(s+'/adapter_model.safetensors','pt') as f:
    for k in f.keys():
        m=re.search(r'layers\.(\d+)\.',k)
        if m is None or int(m[1])<4: T[k]=f.get_tensor(k)
    print(len(list(f.keys())),'->',len(T),[k for k in T][:3])
save_file(T,d+'/adapter_model.safetensors'); shutil.copy(s+'/adapter_config.json',d)
