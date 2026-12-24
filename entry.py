import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import sys,json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
import networkx as nx

def run(data, variant=0):
 P=np.array(data['peaks'],float); X=np.array(data['people'],float); W=X[:,2]; n=len(P); D=cdist(P,P); xy=X[:,:2]
 chosen=P.copy(); cutoff=np.percentile(W,50)
 for idx in np.argsort(-W,kind='stable'):
  q=xy[idx]
  if W[idx] < cutoff: break
  if np.min(np.linalg.norm(chosen-q,axis=1))>1.4: chosen=np.vstack([chosen,q])
  if len(chosen)>=n+165:break
 A=chosen; m=len(A); dist=cdist(A,A)
 e={(i,j) for i in range(n) for j in range(i+1,n)}
 for i in range(n,m):
  for j in np.argsort(dist[i],kind='stable')[1:12]:
   if dist[i,j]>0:e.add(tuple(sorted((i,int(j)))))
 E=np.array(sorted(e),int); lengths=dist[E[:,0],E[:,1]]; E=E[lengths>1e-8]; lengths=lengths[lengths>1e-8]
 cov=[]
 for i,j in E:
  a,b=A[i],A[j]; v=b-a; d=xy-a; t=np.clip(np.sum(d*v,axis=1)/np.dot(v,v),0,1); z=d-t[:,None]*v
  cov.append(np.sum(z*z,axis=1)<=.999**2)
 C=np.array(cov,dtype=np.float32); index={tuple(k):i for i,k in enumerate(E)}
 G=nx.Graph(); G.add_nodes_from(range(n))
 if variant in (1,2):
  # deterministic multistart nearest-neighbour tours and 2-opt; cycle removes peak bridges
  best_tour=None; best_len=float('inf')
  for start in range(n):
   tour=[start]; rem=set(range(n))-{start}
   while rem:
    k=min(rem,key=lambda j:(D[tour[-1],j],j)); rem.remove(k); tour.append(k)
   ll=sum(D[tour[i],tour[(i+1)%n]] for i in range(n))
   if ll<best_len:best_len=ll;best_tour=tour
  tour=best_tour
  for _ in range(100):
   best_gain=1e-10; pair=None
   for i in range(n-2):
    for j in range(i+2,n):
     if i==0 and j==n-1:continue
     a,b,c,d=tour[i],tour[i+1],tour[j],tour[(j+1)%n]
     gain=D[a,b]+D[c,d]-D[a,c]-D[b,d]
     if gain>best_gain:best_gain=gain;pair=(i,j)
   if pair is None:break
   i,j=pair;tour[i+1:j+1]=reversed(tour[i+1:j+1])
  S={index[tuple(sorted((a,b)))] for a,b in zip(tour,tour[1:]+tour[:1])}
 elif variant in (4,5):
  # Coverage-aware spanning tree. Prefer nearby unconnected population peaks
  # using normalized marginal density, without ignoring geometry.
  S=set(); active={int(np.argmax([W[np.linalg.norm(xy-p,axis=1)<=1].sum() for p in P]))}; cover=np.zeros(len(W),bool)
  for _ in range(n-1):
   gain=C@np.where(cover,0,W).astype('float32'); best=(float('inf'),None)
   for k,(a,b) in enumerate(E):
    if a>=n or b>=n or ((int(a) in active)==(int(b) in active)):continue
    v=lengths[k]/(1+(.8 if variant==4 else 1.6)*gain[k]/(W.sum()/100))
    if v<best[0]:best=(v,k)
   k=best[1];S.add(k); a,b=map(int,E[k]);active.update((a,b));cover|=C[k]>0
 else:
  M=minimum_spanning_tree(D).tocoo(); S=set(index[tuple(sorted((int(a),int(b))))] for a,b in zip(M.row,M.col))
 used=set(range(n)); covered=np.any(C[list(S)]>0,axis=0)
 for k in S:
  a,b=map(int,E[k]);G.add_edge(a,b,weight=lengths[k])
 def add(k):
  nonlocal covered
  a,b=map(int,E[k]); G.add_edge(a,b,weight=lengths[k]); S.add(k); used.update((a,b)); covered|=C[k]>0
 while True:
  bridges=list(nx.bridges(G))
  if not bridges:break
  H=G.copy();H.remove_edges_from(bridges); part={u:i for i,co in enumerate(nx.connected_components(H)) for u in co}; T=nx.Graph();T.add_nodes_from(part.values());T.add_weighted_edges_from((part[a],part[b],G[a][b]['weight']) for a,b in bridges)
  gains=C@np.where(covered,0,W).astype('float32'); best=(-1,None)
  for k,(a,b) in enumerate(E):
   if a>=n or b>=n or k in S or part[a]==part[b]:continue
   saved=nx.shortest_path_length(T,part[a],part[b],weight='weight'); score=(saved+0.45*gains[k]/max(1,W.sum()/100))/lengths[k]
   if score>best[0]:best=(score,k)
  if best[1] is None:break
  add(best[1])
 for _ in range(90):
  M=nx.floyd_warshall_numpy(G,nodelist=list(range(n)),weight='weight'); mask=np.triu(D>0,1)
  md=np.mean(M[mask]/D[mask])
  if md<=1.33:break
  gains=C@np.where(covered,0,W).astype('float32'); best=(-1,None)
  for k,(a,b) in enumerate(E):
   if a>=n or b>=n or k in S:continue
   ll=lengths[k]; N=np.minimum(M,np.minimum(M[:,a,None]+ll+M[None,b,:],M[:,b,None]+ll+M[None,a,:])); sc=(np.sum((M[mask]-N[mask])/D[mask])+1.0*gains[k]/(W.sum()/100))/ll
   if sc>best[0]:best=(sc,k)
  if best[1] is None:break
  add(best[1])
 density=np.sum(W*W)/W.sum(); center=np.average(xy,axis=0,weights=W); compact=W[np.linalg.norm(xy-center,axis=1)<=10].sum()/W.sum()
 target=float(np.clip(.615+.15*(1-np.exp(-max(0,density-1850)/1250))+.02*np.log(max(1,W.sum()/3e6)),.63,.79))
 # The density-adaptive target uses only the provided population data.
 if variant in (2,3):
  # Attach densely populated unserved endpoints to nearest points on existing tracks.
  # The junction divides that track exactly; it is not a crossing without connectivity.
  V=A.tolist(); F=[tuple(map(int,E[k])) for k in sorted(S)]; covered0=covered.copy()
  for _ in range(180):
   if W[covered0].sum()/W.sum()>=target:break
   ends=np.array(V); seg=ends[np.array(F)]; a0,b0=seg[:,0],seg[:,1]; vv=b0-a0; v2=np.sum(vv*vv,axis=1)
   CAND=A[n:]; best=(-1,None)
   for q in CAND:
    vq=q-a0; t=np.clip(np.sum(vq*vv,axis=1)/v2,0,1); proj=a0+t[:,None]*vv
    j=int(np.argmin(np.sum((proj-q)**2,axis=1))); u=proj[j]; l=np.linalg.norm(q-u)
    if l<.15:continue
    v=q-u; d=xy[~covered0]-u; t2=np.clip(np.sum(d*v,axis=1)/np.dot(v,v),0,1); new=np.sum((d-t2[:,None]*v)**2,axis=1)<=.999**2
    gain=W[~covered0][new].sum()/(l+.6)
    if gain>best[0]:best=(gain,(j,u,q,t[j],new))
   if best[1] is None or best[0]<=0:break
   j,u,q,t,new=best[1]; a,b=F[j]
   if t<1e-8:k=a
   elif t>1-1e-8:k=b
   else:
    k=len(V);V.append(u.tolist());F[j]=(a,k);F.append((k,b))
   z=len(V);V.append(q.tolist());F.append((k,z))
   missing=np.flatnonzero(~covered0);covered0[missing[new]]=True
  return {'nodes':V,'links':[list(v) for v in F],'peaks':list(range(n)),'internal_coverage':float(W[covered0].sum()/W.sum()),'target':target}
 for _ in range(180):
  if W[covered].sum()/W.sum()>=target:break
  g=C@np.where(covered,0,W).astype('float32'); best=(-1,None)
  for k,(a,b) in enumerate(E):
   if k in S or (a not in used and b not in used):continue
   sc=g[k]/(lengths[k]+.6)
   if sc>best[0]:best=(sc,k)
  if best[1] is None or best[0]<=0:break
  add(best[1])
 # Remove expensive edges if directness, coverage and two-edge reachability stay intact.
 # Work with coverage counts to avoid rescoring every edge's samples.
 counts=C[list(S)].sum(axis=0); mask=np.triu(D>0,1)
 for _ in range(2):
  for k in sorted(S,key=lambda k:(-lengths[k],k)):
   if k not in S:continue
   # supply coverage remains above generic target
   cc=counts-C[k]
   if W[cc>0].sum()/W.sum()<target:continue
   a,b=map(int,E[k]);G.remove_edge(a,b)
   comp=nx.node_connected_component(G,0)
   if not all(i in comp for i in range(n)) or any(G.degree(i)>0 and i not in comp for i in G):
    G.add_edge(a,b,weight=lengths[k]); continue
   H=G.subgraph(comp).copy(); H.remove_edges_from(list(nx.bridges(H)))
   if not all(i in nx.node_connected_component(H,0) for i in range(n)):
    G.add_edge(a,b,weight=lengths[k]);continue
   G2=G.subgraph(comp); ds=np.array([[row[b] for b in range(n)] for a in range(n) for row in [nx.single_source_dijkstra_path_length(G2,a,weight='weight')]])
   if np.mean(ds[mask]/D[mask])>1.33:
    G.add_edge(a,b,weight=lengths[k]);continue
   S.remove(k);counts=cc
 return {'nodes':A.tolist(),'links':[E[i].tolist() for i in sorted(S)],'peaks':list(range(n)),'internal_coverage':float(W[counts>0].sum()/W.sum()),'target':target}
if __name__=='__main__':
 with open(sys.argv[1]) as f:data=json.load(f)
 opts=[run(data,v) for v in [0,1,2,3,4,5]]
 valid=[o for o in opts if o['internal_coverage']>=o['target']]
 if valid: out=min(valid,key=lambda o:sum(np.linalg.norm(np.array(o['nodes'][a])-o['nodes'][b]) for a,b in o['links']))
 else: out=max(opts,key=lambda o:o['internal_coverage'])
 del out['internal_coverage'],out['target']
 with open(sys.argv[2],'w') as f:json.dump(out,f)
