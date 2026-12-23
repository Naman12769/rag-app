import os,time
from dotenv import load_dotenv
from pinecone import Pinecone,ServerlessSpec
load_dotenv(); pc=Pinecone(api_key=os.environ['PINECONE_API_KEY']); name=os.getenv('PINECONE_INDEX','predusk-legacy')
if not pc.has_index(name): pc.create_index(name=name,dimension=1024,metric='cosine',spec=ServerlessSpec(cloud='aws',region='us-east-1'))
while not pc.describe_index(name).status['ready']: time.sleep(2)
d=pc.describe_index(name)
assert d.dimension==1024 and d.metric=='cosine', 'Index must be 1024-dimensional cosine'
print(d)
