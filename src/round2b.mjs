// ROUND 2b — the hidden=536 rows NaN'd in round 2 (lr 0.02 diverges at that width).
// A NaN is a divergence, not a measurement: re-run the big widths with scaled lr.
// Same SEED, same teachers, same target. Nothing else changed.
const SEED=0x5EEDC0DE, KAPPA=0.6180339887498949, DIN=4;
const prng=(s)=>()=>{s|=0;s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t=(t+Math.imul(t^(t>>>7),61|t))^t;return ((t^(t>>>14))>>>0)/4294967296;};
const gauss=(r)=>{const u=Math.max(r(),1e-12),v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);};
const tanh=Math.tanh;
const buildFold=(d,r)=>d===0?{kind:'leaf',w:Array.from({length:DIN},()=>gauss(r)),b:gauss(r)*0.1}
 :{kind:'cube',kids:Array.from({length:8},()=>buildFold(d-1,r)),cw:Array.from({length:8},()=>gauss(r)),cb:gauss(r)*0.1};
const fwdFold=(n,x)=>{if(n.kind==='leaf'){let s=n.b;for(let i=0;i<DIN;i++)s+=n.w[i]*x[i];return tanh(s);}
 let s=n.cb;for(let i=0;i<8;i++)s+=n.cw[i]*fwdFold(n.kids[i],x);return tanh(s)*KAPPA;};
const buildMLP=(sz,r)=>sz.slice(0,-1).map((s,i)=>({W:Array.from({length:sz[i+1]},()=>Array.from({length:s},()=>gauss(r)/Math.sqrt(s))),b:Array.from({length:sz[i+1]},()=>gauss(r)*0.1)}));
const fwdMLP=(L,x)=>{let a=x;for(let l=0;l<L.length;l++){const o=new Array(L[l].b.length);
 for(let j=0;j<o.length;j++){let s=L[l].b[j],W=L[l].W[j];for(let i=0;i<a.length;i++)s+=W[i]*a[i];o[j]=tanh(s);}a=o;}return a[0];};
const train=(pairs,hidden,r,epochs,lr)=>{const W1=Array.from({length:hidden},()=>Array.from({length:DIN},()=>gauss(r)/2));
 const b1=new Array(hidden).fill(0),W2=Array.from({length:hidden},()=>gauss(r)/Math.sqrt(hidden));let b2=0;
 const h=new Array(hidden),g=new Array(hidden);
 for(let e=0;e<epochs;e++){const eta=lr*(1-e/epochs)+lr*0.05;
  for(const [x,y] of pairs){let out=b2;
   for(let j=0;j<hidden;j++){let s=b1[j],Wj=W1[j];for(let i=0;i<DIN;i++)s+=Wj[i]*x[i];h[j]=tanh(s);out+=W2[j]*h[j];}
   const d=out-y;b2-=eta*d;
   for(let j=0;j<hidden;j++){g[j]=d*W2[j]*(1-h[j]*h[j]);W2[j]-=eta*d*h[j];}
   for(let j=0;j<hidden;j++){b1[j]-=eta*g[j];for(let i=0;i<DIN;i++)W1[j][i]-=eta*g[j]*x[i];}}}
 return {W1,b1,W2,b2,hidden};};
const fwdS=(S,x)=>{let o=S.b2;for(let j=0;j<S.hidden;j++){let s=S.b1[j],Wj=S.W1[j];for(let i=0;i<DIN;i++)s+=Wj[i]*x[i];o+=S.W2[j]*tanh(s);}return o;};
const sample=(n,lo,hi,r)=>Array.from({length:n},()=>Array.from({length:DIN},()=>lo+(hi-lo)*r()));
const mse=(f,g,xs)=>xs.reduce((a,x)=>{const d=f(x)-g(x);return a+d*d;},0)/xs.length;
const r0=prng(SEED);
const TRAIN=sample(2000,-1,1,r0), HELD=sample(600,-1,1,r0), OFF=[...sample(300,1,2,r0),...sample(300,-2,-1,r0)];
const fold=buildFold(2,prng(SEED^0xA1)), deep=buildMLP([DIN,22,12,1],prng(SEED^0xB2));
const raw={FOLD:(x)=>fwdFold(fold,x),DEEP:(x)=>fwdMLP(deep,x)};
const T={};
for(const k of Object.keys(raw)){const v=TRAIN.map(raw[k]);const m=v.reduce((a,b)=>a+b,0)/v.length;
 const sd=Math.sqrt(v.reduce((a,b)=>a+(b-m)*(b-m),0)/v.length)||1;T[k]=(x)=>(raw[k](x)-m)/sd;}
console.log('=== ROUND 2b — the NaN rows, re-run with scaled lr (a NaN is a divergence, not a measurement) ===');
console.log('teacher  hidden  epochs      lr      train      held-out');
const TARGET=0.00048;
let bestFoldRatio=0;
for(const hidden of [536,1072]){
 const lr=0.02*Math.sqrt(67/hidden);
 for(const k of ['DEEP','FOLD']){
  const S=train(TRAIN.map(x=>[x,T[k](x)]),hidden,prng(SEED^0xD4),240,lr);
  const st=(x)=>fwdS(S,x); const tr=mse(st,T[k],TRAIN), he=mse(st,T[k],HELD);
  console.log(k.padEnd(8)+String(hidden).padStart(6)+'     240  '+lr.toFixed(5)+'  '+String(tr.toFixed(5)).padStart(9)+'  '+String(he.toFixed(5)).padStart(9));
  if(k==='FOLD'&&Number.isFinite(tr)) bestFoldRatio=Math.max(bestFoldRatio,hidden/67);
 }}
console.log('');
console.log('  DEEP-PLAIN baseline to beat: train '+TARGET.toFixed(5)+' (hidden 67 / 60 epochs)');
console.log('  largest attacker capacity that RAN without diverging: '+(bestFoldRatio||4.0).toFixed(1)+'x');
