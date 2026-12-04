import json,os,signal,subprocess,sys,time
from pathlib import Path
base=Path(__file__).parent;folder=base/'refine_0d6142f7a2d40636';plan=json.loads((folder/'plan.json').read_text());start=time.monotonic();receipts=[]
for index in range(1,10):
 before=time.monotonic();peak=0;samples=0;action='completed';command=[sys.executable,str(base/'refine_retained_density.py'),'--run-job',str(folder),'--job',str(index)]
 with (folder/f'job_{index}.log').open('w') as log,(base/f'rss_refinement_{index}.jsonl').open('w') as rsslog:
  child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while child.poll() is None:
   output=subprocess.run(['ps','-o','rss=','-p',str(child.pid)],capture_output=True,text=True).stdout.strip()
   if output:
    rss=int(output)*1024;peak=max(peak,rss);samples+=1;rsslog.write(json.dumps({'elapsed_s':time.monotonic()-before,'rss_bytes':rss})+'\n');rsslog.flush()
    if rss>plan['rss_cap_bytes']:action='interrupted_above_4GiB';os.killpg(child.pid,signal.SIGINT);break
   if time.monotonic()-before>plan['per_job_cap_s'] or time.monotonic()-start>330:action='deadline';os.killpg(child.pid,signal.SIGINT);break
   time.sleep(.5)
  try:code=child.wait(timeout=15)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait();action+=':killed_after_grace'
 receipt={'job':index,'pid':child.pid,'exit_code':code,'peak_sampled_rss_bytes':peak,'samples':samples,'action':action,'charged_wall_s':time.monotonic()-before,'command':command};receipts.append(receipt);(folder/'resource_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n');print(json.dumps(receipt),flush=True)
 if code:sys.exit(code)
(folder/'resource_total.json').write_text(json.dumps({'charged_wall_s':time.monotonic()-start,'jobs':len(receipts),'max_sampled_rss_bytes':max(x['peak_sampled_rss_bytes'] for x in receipts),'global_guard_s':330,'plan_budget_s':350},indent=2)+'\n')
