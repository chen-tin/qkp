import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');a=p.parse_args()
base=Path(__file__).parent;cap=4294967296;overall=time.monotonic()
for identity in a.runs:
 run=base/identity;before=time.monotonic();peak=0;samples=0;action='completed'
 command=[sys.executable,'-m','experiments.spotcheck_open_system_native','--run',str(run)]
 with (run/'execution.log').open('w') as log,(base/('rss_'+identity+'.jsonl')).open('w') as rsslog:
  child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while child.poll() is None:
   output=subprocess.run(['ps','-o','rss=','-p',str(child.pid)],capture_output=True,text=True).stdout.strip()
   if output:
    rss=int(output)*1024;peak=max(peak,rss);samples+=1;rsslog.write(json.dumps({'elapsed_s':time.monotonic()-before,'rss_bytes':rss})+'\n');rsslog.flush()
    if rss>cap:action='interrupted_above_4GiB';os.killpg(child.pid,signal.SIGINT);break
   if time.monotonic()-overall>460:action='global_remaining_budget';os.killpg(child.pid,signal.SIGINT);break
   time.sleep(1)
  try:code=child.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait();action+=':killed_after_grace'
 receipt={'run_id':identity,'pid':child.pid,'exit_code':code,'sampled_peak_rss_bytes':peak,'samples':samples,'cap_bytes':cap,'action':action,'charged_wall_s':time.monotonic()-before,'command':command}
 (run/'resource_guard_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
 if code:sys.exit(code)
