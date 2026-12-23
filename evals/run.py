import json,uuid,time,urllib.request,sys
from pathlib import Path
base=sys.argv[1] if len(sys.argv)>1 else 'http://localhost:8000'; namespace=str(uuid.uuid4())
def post(path,body):
    req=urllib.request.Request(base+'/api/'+path,data=json.dumps(dict(body,namespace=namespace)).encode(),headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(req,timeout=120))
rows=json.loads(Path(__file__).with_name('golden.json').read_text())
for r in rows: post('ingest',{'source':r['source'],'text':r['text']})
time.sleep(20)
p=[];rec=[]
for r in rows:
    result=post('query',{'question':r['question']}); hits=sum(x['source']==r['source'] for x in result['reranked']); p.append(hits/5);rec.append(min(hits,1)); print(r['question'],result['answer'],'expected:',r['answer'],'P@5',p[-1],'R@5',rec[-1])
print('Macro precision@5',sum(p)/len(p),'Macro recall@5',sum(rec)/len(rec))
