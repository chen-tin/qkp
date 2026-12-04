import json,os,signal,subprocess,time
from pathlib import Path
pid=91888
folder=Path(__file__).parent
limit=4294967296
start=time.monotonic();peak=0;samples=0;action='process_exited'
with (folder/'resource_samples.jsonl').open('w') as f:
 while time.monotonic()-start<575:
  output=subprocess.run(['ps','-o','rss=,command=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
  if not output or folder.name not in output or 'spotcheck_open_system_native' not in output:break
  rss=int(output.split(None,1)[0])*1024;peak=max(peak,rss);samples+=1
  f.write(json.dumps({'elapsed_s':time.monotonic()-start,'rss_bytes':rss})+'\n');f.flush()
  if rss>limit:
   os.kill(pid,signal.SIGINT);action='interrupted_above_4GiB';break
  time.sleep(1)
 else:action='watcher_deadline'
(folder/'resource_watch_receipt.json').write_text(json.dumps({'pid':pid,'sampled_peak_rss_bytes':peak,'samples':samples,'cap_bytes':limit,'action':action,'elapsed_s':time.monotonic()-start},indent=2)+'\n')
