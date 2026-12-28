// Speech to text, on this device. Moonshine tiny (MIT licence) run with ONNX Runtime Web (MIT licence).
import * as ort from './ort.mjs';
let enc,dec,vocab;
const zeros=()=>{const kv={};for(let i=0;i<6;i++)for(const a of['decoder','encoder'])for(const b of['key','value'])kv[`past_key_values.${i}.${a}.${b}`]=new ort.Tensor('float32',new Float32Array(0),[0,8,1,36]);return kv};
async function hear(pcm){
  const {last_hidden_state:h}=await enc.run({input_values:new ort.Tensor('float32',pcm,[1,pcm.length])});
  let kv=zeros(),id=1;let lp=0;const out=[],max=Math.ceil(pcm.length/16000*6.5)+3;
  for(let i=0;i<max;i++){
    const r=await dec.run({input_ids:new ort.Tensor('int64',BigInt64Array.of(BigInt(id)),[1,1]),encoder_hidden_states:h,use_cache_branch:new ort.Tensor('bool',[i>0]),...kv});
    const d=r.logits.data;let m=0;for(let k=1;k<d.length;k++)if(d[k]>d[m])m=k;
    let z=0;for(let k=0;k<d.length;k++)z+=Math.exp(d[k]-d[m]);lp-=Math.log(z);
    if(m===2)break;out.push(m);id=m;
    for(const k in kv)if(i===0||k.includes('decoder'))kv[k]=r[k.replace('past_key_values','present')];
  }
  const bytes=[],te=new TextEncoder();
  for(const t of out){const p=vocab[t]??'',x=/^<0x([0-9A-F]{2})>$/.exec(p);x?bytes.push(parseInt(x[1],16)):t>2&&bytes.push(...te.encode(p.replaceAll('▁',' ')))}
  return{text:new TextDecoder().decode(new Uint8Array(bytes)).trim(),lp:lp/(out.length+1)};
}

/* ===== Exact word times and joined-up ums =====
   NVIDIA NeMo Conformer-CTC small (CC BY 4.0, converted to 8-bit ONNX by the k2-fsa/sherpa-onnx project and split in two files here).
   For every word it asks: would this sound fit "um" or "uh" better? Then it tries a few cut points and keeps the cleanest. */
let ctc=null,V,IX,BL,FI,FB,ST=.04,FREQ=null;const EARS={},use=m=>{({ctc,V,BL,IX,FI,ST}=EARS[m])};
const ready=async(name,bytes,v,st)=>{V=v;BL=v.length-1;IX=new Map(v.map((x,i)=>[x,i]));FI=(st>.05?['um','uh','Um','Uh','ah','umm']:['um','uh','ah']).map(pieces).filter(Boolean);FB||=mels();ctc=await ort.InferenceSession.create(new Uint8Array(bytes),{executionProviders:['wasm']});EARS[name]={ctc,V,BL,IX,FI,ST:st}};
const NF=512,WL=400,HP=160,HW=Float64Array.from({length:WL},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(WL-1)));
const CO=Float64Array.from({length:NF/2},(_,i)=>Math.cos(2*Math.PI*i/NF)),SI=Float64Array.from({length:NF/2},(_,i)=>-Math.sin(2*Math.PI*i/NF)),RV=Uint16Array.from({length:NF},(_,i)=>{let r=0;for(let b=0;b<9;b++)r|=(i>>b&1)<<(8-b);return r});
const re=new Float64Array(NF),im=new Float64Array(NF);
function power(x,o,P){re.fill(0);im.fill(0);for(let i=0;i<WL;i++)re[RV[i]]=(x[o+i]||0)*HW[i];for(let n=2;n<=NF;n*=2){const h=n/2,q=NF/n;for(let i=0;i<NF;i+=n)for(let k=0;k<h;k++){const c=CO[k*q],d=SI[k*q],a=i+k,b=a+h,u=re[b]*c-im[b]*d,v=re[b]*d+im[b]*c;re[b]=re[a]-u;im[b]=im[a]-v;re[a]+=u;im[a]+=v}}for(let i=0;i<=NF/2;i++)P[i]=re[i]*re[i]+im[i]*im[i];return P}
function mels(){const sp=200/3,ls=Math.log(6.4)/27,toM=f=>f<1000?f/sp:15+Math.log(f/1000)/ls,toF=m=>m<15?m*sp:1000*Math.exp(ls*(m-15)),E=Array.from({length:82},(_,i)=>toF(toM(8000)*i/81));
  return Array.from({length:80},(_,m)=>{const w=[];for(let k=0;k<=NF/2;k++){const f=k*16000/NF,v=Math.max(0,Math.min((f-E[m])/(E[m+1]-E[m]),(E[m+2]-f)/(E[m+2]-E[m+1])));if(v>0)w.push([k,v*2/(E[m+2]-E[m])])}return w})}
async function score(a){             // log-chance of every word piece, every 40 ms
  const x=new Float32Array(a.length+6400);x.set(a,3200);for(let i=x.length-1;i>0;i--)x[i]-=.97*x[i-1];
  const n=Math.floor(x.length/HP)+1,f=new Float32Array(80*n),P=new Float64Array(NF/2+1);
  for(let t=0;t<n;t++){power(x,t*HP-200,P);for(let m=0;m<80;m++){let s=0;for(const [k,w] of FB[m])s+=P[k]*w;f[m*n+t]=Math.log(s+2**-24)}}
  for(let m=0;m<80;m++){let u=0,v=0;for(let t=0;t<n;t++)u+=f[m*n+t];u/=n;for(let t=0;t<n;t++)v+=(f[m*n+t]-u)**2;v=Math.sqrt(v/(n-1))+1e-5;for(let t=0;t<n;t++)f[m*n+t]=(f[m*n+t]-u)/v}
  const N=ctc.inputNames,r=await ctc.run({[N[0]]:new ort.Tensor('float32',f,[1,80,n]),[N[1]]:new ort.Tensor('int64',BigInt64Array.of(BigInt(n)),[1])}),o=r[ctc.outputNames[0]];
  const T=o.dims[1],D=o.data;let sure=0;for(let t=0;t<T;t++){let m=-1e9;for(let k=0;k<=BL;k++)m=Math.max(m,D[t*(BL+1)+k]);sure+=m}
  return{T,D,sure:sure/T}}
const at=(L,t,k)=>L.D[t*(BL+1)+k],lae=(a,b)=>a>b?a+Math.log1p(Math.exp(b-a)):b>-1e8?b+Math.log1p(Math.exp(a-b)):b;
function greedy(L){const w=[];let p=-1;for(let t=0;t<L.T;t++){let c=0,m=-1e9;for(let k=0;k<=BL;k++){const y=at(L,t,k);if(y>m){m=y;c=k}}if(c!==p&&c!==BL){if(V[c][0]==='▁'||!w.length)w.push([c]);else w[w.length-1].push(c)}p=c}return w}
const txt=w=>w.map(c=>V[c]).join('').replaceAll('▁','');
function pieces(w){let s='▁'+w;const o=[];while(s){let k=s.length;for(;k&&!IX.has(s.slice(0,k));k--);if(!k)return null;o.push(IX.get(s.slice(0,k)));s=s.slice(k)}return o}
const spread=q=>{const e=[BL];for(const c of q)e.push(c,BL);return e};
function like(L,q){const e=spread(q),n=e.length,a=new Float64Array(n).fill(-1e9);a[0]=at(L,0,BL);if(n>1)a[1]=at(L,0,e[1]);
  for(let t=1;t<L.T;t++)for(let i=n-1;i>=0;i--){let s=a[i];if(i)s=lae(s,a[i-1]);if(i>1&&e[i]!==BL&&e[i]!==e[i-2])s=lae(s,a[i-2]);a[i]=s+at(L,t,e[i])}
  return n>1?lae(a[n-1],a[n-2]):a[0]}
function times(L,q){                 // when each piece starts, in seconds
  if(!q.length)return[];const e=spread(q),n=e.length,B=new Uint8Array(L.T*n);let a=new Float64Array(n).fill(-1e9);a[0]=at(L,0,BL);a[1]=at(L,0,e[1]);
  for(let t=1;t<L.T;t++)for(let i=n-1;i>=0;i--){let s=a[i],k=0;if(i&&a[i-1]>s){s=a[i-1];k=1}if(i>1&&e[i]!==BL&&e[i]!==e[i-2]&&a[i-2]>s){s=a[i-2];k=2}a[i]=s+at(L,t,e[i]);B[t*n+i]=k}
  let s=a[n-1]>a[n-2]?n-1:n-2;const o=[];for(let t=L.T-1;t>=0;t--){if(s%2)o[(s-1)/2]=t*ST-.2;s-=B[t*n+s]}return o}
const flat=H=>H.flatMap(h=>h.w);
// an um starts with a vowel sound, so clear words like "two" or "this" are never swapped
const UMMY=/^(h?[aeiou]{1,2}[a-z']{0,2}|them|[mfghs][uo]m+)$/,REAL=new Set('it is if i up he how his has had him our own one old hit hot home you what want two'.split(' '));
function seek(L,H,floor,max){        // swap words for "um" where the sound fits it better
  let S=like(L,flat(H));const out=[];
  while(out.length<max){let best=null;H.forEach((h,i)=>{if(h.u)return;const w=h.w,t=txt(w),O=[],by=H[i-1]?.u||H[i+1]?.u;if(t.length<=5&&!by)O.push([{u:1}]);if(w.length>1)for(let q=1;q<w.length;q++){const r=txt(w.slice(q)),l=txt(w.slice(0,q)),R=r.length>1&&pieces(r);if(R)O.push([{u:1},{w:R}]);if(l.length>1||'aio'.includes(l))O.push([{w:w.slice(0,q)},{u:1}])}
      const bare=t.toLowerCase().replace(/[^a-z']/g,''),clear=bare&&(!UMMY.test(bare)||REAL.has(bare));for(const o of O)for(const f of FI){const h2=[...H.slice(0,i),...o.map(x=>x.u?{u:1,w:f}:x),...H.slice(i+1)],s=like(L,flat(h2)),d=s-S-(o.length>1?1.5:0);if(d<(o.length>1?-1:clear?-1.5:-99))continue;if(!best||d>best.d)best={d,s,H:h2,i:i+(o.length>1&&!o[0].u?1:0)}}});
    if(!best||best.d<floor)break;best.H.weak=H.weak;H=best.H;S=best.s;out.push(best.d);if(best.d<-4)H.weak=true}
  return H}
const BD=[3,8,13,18,24,31,38,48,61,77,96,122,160];
function edges(a){const n=Math.floor(a.length/160),P=new Float64Array(NF/2+1),E=[],C=[];for(let i=0;i<n;i++){power(a,i*160-200,P);let s=0;for(const y of P)s+=y;E.push(10*Math.log10(s+1e-9));const c=[];let m=0;for(let k=0;k<12;k++){let q=0;for(let j=BD[k];j<BD[k+1];j++)q+=P[j];q=Math.log10(q+1e-6);c.push(q);m+=q/12}C.push(c.map(q=>q-m))}
  const d=new Float64Array(n);for(let i=3;i<n-3;i++){let q=0;for(let k=0;k<12;k++){const z=(C[i][k]+C[i+1][k]+C[i+2][k]-C[i-1][k]-C[i-2][k]-C[i-3][k])/3;q+=z*z}d[i]=Math.sqrt(q/12)}
  return{n,E,d,top:Math.max(...E),near(lo,hi){const a=Math.max(0,Math.floor(lo*100)),b=Math.min(n,Math.max(a+1,Math.floor(hi*100)));let R=[];for(let j=a;j<b;j++){let pk=true,dip=true;for(let k=Math.max(0,j-2);k<Math.min(n,j+3);k++)if(d[k]>d[j])pk=false;for(let k=Math.max(0,j-3);k<Math.min(n,j+4);k++)if(E[k]<E[j])dip=false;if(pk||dip)R.push(j)}if(!R.length)R=[Math.min(a,n-1)];const s=j=>d[j]-(E[j]-this.top)*.02;return R.sort((x,y)=>s(y)-s(x)).slice(0,3).map(j=>j/100)}}}
function drop(a,x,y){x=Math.round(x*16000);y=Math.min(a.length,Math.round(y*16000));const z=new Float32Array(a.length-(y-x));z.set(a.subarray(0,x));z.set(a.subarray(y),x);const k=Math.min(80,x,z.length-x);for(let i=0;i<k;i++){z[x-1-i]*=i/k;z[x+i]*=i/k}return z}
async function snip(a,L,H,i){        // try a few places to cut, keep the one that leaves the cleanest words
  const F=times(L,flat(H));let j=0;for(let k=0;k<i;k++)j+=H[k].w.length;const m=j+H[i].w.length-1,t0=F[j],t1=F[m],end=a.length/16000,G=edges(a),rest=H.filter((_,k)=>k!==i),q=flat(rest);if(!q.length)return null;
  const A=j?G.near(F[j-1]+.04,t0+.06):[0],B=m+1<F.length?G.near(Math.max(t1,t0+.06),F[m+1]+.04):[end];let best=null;
  for(const x of A)for(const y of B){if(y-x<.08||y-x>1.1)continue;const z=drop(a,x,y);if(z.length<4000)continue;const Z=await score(z),s=like(Z,q);let r=-1e9;for(const f of FI)r=Math.max(r,like(Z,flat([...rest.slice(0,i),{w:f},...rest.slice(i)])));const v=s-Math.max(0,r-s+8)*.5;if(!best||v>best.v)best={v,z,L:Z,x,y,H:rest}}
  return best}
const isF=w=>/^(u+m+|u+h+|e+r+m*|h+m+|m+|a+h+)$/.test(txt(w).toLowerCase().replace(/[^a-z']/g,''));
const bareOf=w=>txt(w).toLowerCase().replace(/[^a-z']/g,''),PLAIN=/^(u+m+|u+h+)$/,ONLY=/^(on|un|em|en|an|us|im|i'm|ium|umm?|[fghms]um|them|mum|mom)$/,NEVER=new Set(['and','oh','are','our','or','i']);
/* What one listener suspects: every word that is, or could be, an um, with when it was said. d: 0 = heard as an um, lower = less likely */
function suspects(L,H,real){
  const S=like(L,flat(H)),F=times(L,flat(H));let j=0;
  return H.map((h,i)=>{const t=real(Math.max(0,F[j]));j+=h.w.length;const b=bareOf(h.w);
    if(isF(h.w)&&b!=='m')return{i,t,d:0,plain:PLAIN.test(b)&&!(b==='uh'&&bareOf(H[i+1]?.w||[])==='huh')};
    if(b&&(!UMMY.test(b)||REAL.has(b)||NEVER.has(b)))return null;
    let d=-99;for(const f of FI)d=Math.max(d,like(L,[...flat(H.slice(0,i)),...f,...flat(H.slice(i+1))])-S);return{i,t,d,near:ONLY.test(b)&&d>-3.5}}).filter(x=>x&&x.d>-4.5)}
/* Go over the sound and cut the ums. An um counts when one listener plainly heard it, or when both suspect the same moment. */
async function pass(st,cut,sure,other){
  let {a,map}=st;const cuts=st.cuts;
  const real=(q,end)=>{for(const [s,e] of map){if(end?q<=e-s+1e-6:q<e-s-1e-6)return s+q;q-=e-s}return map.length?map[map.length-1][1]:0};
  let L=await score(a),H=greedy(L).map(w=>({w}));
  const take=b=>{const X=real(b.x),Y=real(b.y,true);cuts.push([X,Y]);map=map.flatMap(([s,e])=>e<=X||s>=Y?[[s,e]]:[...(s<X?[[s,X]]:[]),...(e>Y?[[Y,e]]:[])]);a=b.z;L=b.L;H=b.H};
  st.all=H.length>0&&H.every(h=>isF(h.w));
  if(cut&&!st.all&&H.length){const mine=suspects(L,H,real);
    for(const m of mine){const too=other.some(o=>Math.abs(o.t-m.t)<.35);if(m.d===0&&m.plain||(too||m.near)&&!sure){H[m.i].u=1;if(!(m.d===0&&m.plain))st.weak=true}}
    for(let i=H.length-1;i>=0;i--)if(H[i].u){const b=await snip(a,L,H,i);if(b)take(b);else delete H[i].u}}
  Object.assign(st,{a,map,L,H,real})}
async function look(a){const L=await score(a),H=greedy(L).map(w=>({w}));return{all:H.length>0&&H.every(h=>isF(h.w)),s:H.length?suspects(L,H,x=>x):[]}}
/* Could this sound be the start of that sentence? Lower is closer; under 5 is the same line said again */
async function fits(a,qs){use('small');const L=await score(a),G=greedy(L);if(G.length<3)return qs.map(()=>99);const own=like(L,flat(G.map(w=>({w}))));
  return qs.map(ws=>{let b=99;const P=ws.map(w=>pieces(w));for(let m=3;m<=ws.length;m++){if(P.slice(0,m).some(x=>!x))break;b=Math.min(b,(own-like(L,P.slice(0,m).flat()))/m)}return b})}
/* Reads the sound as words, preferring real English spellings */
const odds=w=>{w=w.toLowerCase().replace(/[^a-z']/g,'').replace(/^'+|'+$/g,'');if(!w||w==='um'||w==='uh')return -5.5;const f=FREQ.get(w)??FREQ.get(w.replace(/'(s|re|ll|ve|d|m)$/,''))??FREQ.get(w.replace(/n't$/,''));return f===undefined?-30:f};
function read(L){let B=[{k:'',q:[],b:0,n:-1e9,m:0,w:''}];const tot=x=>lae(x.b,x.n)+x.m;
  for(let t=0;t<L.T;t++){const top=[];for(let c=0;c<BL;c++)if(at(L,t,c)>-7)top.push(c);top.sort((x,y)=>at(L,t,y)-at(L,t,x));top.length=Math.min(top.length,12);const N=new Map(),z=at(L,t,BL);
    const add=(k,q,b,n,m,w)=>{const o=N.get(k);if(o){o.b=lae(Math.max(o.b,b),Math.min(o.b,b));o.n=lae(Math.max(o.n,n),Math.min(o.n,n))}else N.set(k,{k,q,b,n,m,w})};
    for(const x of B){const p=lae(Math.max(x.b,x.n),Math.min(x.b,x.n)),l=x.q[x.q.length-1];add(x.k,x.q,p+z,l===undefined?-1e9:x.n+at(L,t,l),x.m,x.w);
      for(const c of top){const v=V[c],y=v[0]==='▁';add(x.k+c+',',[...x.q,c],-1e9,(c===l?x.b:p)+at(L,t,c),y&&x.w?x.m+.2*odds(x.w)+1.5:x.m,y?v.slice(1):x.w+v)}}
    B=[...N.values()].sort((x,y)=>tot(y)-tot(x)).slice(0,8)}
  let best=null,s=-1e9;for(const x of B){const y=tot(x)+(x.w?.2*odds(x.w)+1.5:0);if(y>s){s=y;best=x}}
  const w=[];for(const c of best.q){if(V[c][0]==='▁'||!w.length)w.push([c]);else w[w.length-1].push(c)}return w}
const neat=x=>{const b=x.toLowerCase().replace(/[^a-z']/g,'');if(b&&FREQ&&!FREQ.has(b)){const y=x.replace(/(.{2,3})\1+/i,'$1');if(y!==x&&FREQ.has(y.toLowerCase().replace(/[^a-z']/g,'')))return y}return x};   // "prettytty" is "pretty"
const say=w=>{const t=w.map(x=>neat(txt(x))).filter(x=>x&&!/^['.,]$/.test(x)).join(' ').trim();return/[a-z0-9]/i.test(t)?t:''};
async function unum(a0,cut,sure,big){
  const st={a:a0,map:[[0,a0.length/16000]],cuts:[],weak:false,all:false};let out={};
  let A=null,B=null;if(cut&&big){use('small');A=await look(a0);use('big');B=await look(a0)}
  use('small');await pass(st,cut,sure,B?B.s:[]);
  if(big&&!st.all){const quick=say(st.H.map(h=>h.w));use('big');
    if(st.weak&&!sure)out.text0=say(read(await score(a0)));
    await pass(st,cut,sure,A?A.s:[]);
    if(!st.all){const plain=say(st.H.map(h=>h.w)),H=read(st.L);out.text=say(H);out.alts=[out.text,plain,quick].filter(Boolean);st.H=H.map(w=>({w}))}}
  const F=times(st.L,flat(st.H));let j=0;const w=st.H.map(h=>{const s=F[j];j+=h.w.length;return[txt(h.w),st.real(Math.max(0,s))]}).filter(x=>x[0]);
  return{...out,all:st.all,cuts:st.cuts.sort((x,y)=>x[0]-y[0]),w,pcm:st.a,weak:st.weak}}
let line=Promise.resolve();onmessage=e=>{line=line.then(()=>work(e))};   // one job at a time
const work=async({data:m})=>{
  try{
    if(m.init){ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=m.wasm;vocab=m.vocab;const o={executionProviders:['wasm']};
      enc=await ort.InferenceSession.create(new Uint8Array(m.a),o);dec=await ort.InferenceSession.create(new Uint8Array(m.b),o);postMessage({id:m.id,ok:true})}
    else if(m.more){if(m.wasm){ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=m.wasm}await ready(m.name||'small',m.more,m.v,m.step||.04);if(m.words){FREQ=new Map();m.words.forEach((g,i)=>{for(const w of g.split(' '))if(w)FREQ.set(w,i+.5-17.72)})}postMessage({id:m.id,ok:true})}
    else if(m.um){const r=await unum(m.um,m.cut,m.sure,!!EARS.big);postMessage({id:m.id,...r},[r.pcm.buffer])}
    else if(m.read){use('big');const L=await score(m.read),H=read(L),F=times(L,H.flat());let j=0;postMessage({id:m.id,ok:H.map(w=>{const t=F[j];j+=w.length;return[neat(txt(w)),t]}).filter(x=>/[a-z0-9]/i.test(x[0]))})}
    else if(m.fit)postMessage({id:m.id,ok:await fits(m.fit,m.qs)});
    else postMessage({id:m.id,...await hear(m.pcm)});
  }catch(e){postMessage({id:m.id,err:String(e?.message||e)})}
};
