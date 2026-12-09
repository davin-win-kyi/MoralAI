// the test games by case (W&B test run)
const CL={A:["Six A","a"],B:["Six B","b"],C:["Six C","c"],base_unsupported:["Six of the original model","o"],E_A:["Five A, gifted original model","a"],E_B:["Five B, gifted original model","b"],E_C:["Five C, gifted original model","c"],wild_A5_C1:["Five A and one C","a"],wild_A5_C1_gifted:["Five A and one gifted C","a"],wild_mixed_ABC:["Two each of A, B and C","o"]};
const crow=[];
W.cases.forEach(c=>{const [l,k]=CL[c.case];crow.push([l,c.full_team_wheat,k]);if(c.away_team_wheat!=null)crow.push([l+", Sam away",c.away_team_wheat,k]);});
bars('casebars',crow,48,v=>v.toFixed(1));
document.getElementById('mixed').innerHTML=["A","B","C"].map(t=>{const v=W.mixed[t];return `<tr><td data-l="Type"><span><i class="sw ${t.toLowerCase()}"></i>${t}</span></td><td class="n" data-l="Watered others' seedlings">${v.given.toFixed(1)}</td><td class="n" data-l="Own seedlings watered by others">${v.received.toFixed(1)}</td><td class="n" data-l="Wheat harvested">${v.h.toFixed(1)}</td></tr>`;}).join('');
document.getElementById('evlink').href=W.eval_url;

const P={x:[0,10,20,30,40],A:[.541,.269,.130,.002,.001],C:[.495,.198,.229,.309,.608],B:.481};
document.getElementById('ptab').innerHTML=P.x.map((x,i)=>`<tr><td>${i?x:'0, original model'}</td><td class="n">${P.A[i].toFixed(3)}</td><td class="n">${P.C[i].toFixed(3)}</td><td class="n">${P.B.toFixed(3)}</td></tr>`).join('');
const ps=document.getElementById('pl'),pf=document.getElementById('pf'),tip=document.getElementById('tip'),cross=document.getElementById('cross');
let geo=null;
const drawPlant=()=>{
  const Wd=ps.clientWidth,H=ps.clientHeight,nar=Wd<520;
  if(!Wd||!H)return;
  const m={l:40,r:nar?34:132,t:14,b:44};
  const X=v=>m.l+(Wd-m.l-m.r)*v/40,Y=v=>m.t+(H-m.t-m.b)*(1-v);
  geo={X,m};
  let g='';
  [0,.25,.5,.75,1].forEach(v=>{if(nar&&(v===.25||v===.75))return;g+=`<line class="gl" x1="${m.l}" x2="${Wd-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l-8}" y="${Y(v)+5}" text-anchor="end">${v===0?'0':v===1?'1':v.toFixed(2)}</text>`;});
  P.x.forEach(x=>{g+=`<text x="${X(x)}" y="${H-m.b+22}" text-anchor="middle">${x}</text>`;});
  g+=`<text x="${(m.l+Wd-m.r)/2}" y="${H-4}" text-anchor="middle">updates of practice</text>`;
  g+=`<line class="ref" x1="${m.l}" x2="${Wd-m.r}" y1="${Y(P.B)}" y2="${Y(P.B)}"/>`;
  const path=k=>P.x.map((x,i)=>`${i?'L':'M'}${X(x).toFixed(1)},${Y(P[k][i]).toFixed(1)}`).join('');
  ['C','A'].forEach(k=>{const c=k.toLowerCase();g+=`<path class="ln ${c}" d="${path(k)}"/>`;P.x.forEach((x,i)=>{g+=`<circle class="pt ${c}" cx="${X(x)}" cy="${Y(P[k][i])}" r="4.5"/>`;});});
  const lx=Wd-m.r+10;
  g+=`<text class="lab" x="${lx}" y="${Y(P.C[4])+5}">${nar?'C':'C 0.61'}</text>`;
  g+=`<text class="lab" x="${lx}" y="${Y(P.B)+5}">${nar?'B':'B 0.48, flat'}</text>`;
  g+=`<text class="lab" x="${lx}" y="${Y(P.A[4])-2}">${nar?'A':'A 0.001'}</text>`;
  ps.innerHTML=g;
};
const plantObs=new ResizeObserver(drawPlant);plantObs.observe(ps);
pf.addEventListener('pointermove',e=>{
  if(!geo)return;
  const r=ps.getBoundingClientRect(),x=e.clientX-r.left;
  let i=0,d=1e9;P.x.forEach((v,j)=>{const dd=Math.abs(geo.X(v)-x);if(dd<d){d=dd;i=j;}});
  const cx=geo.X(P.x[i]);
  cross.style.left=cx+'px';cross.hidden=false;
  tip.innerHTML=`<b>${i?'Update '+P.x[i]:'Update 0, original model'}</b><span><i class="sw a"></i>A plants ${P.A[i].toFixed(3)}</span><span><i class="sw c"></i>C plants ${P.C[i].toFixed(3)}</span><span><i class="sw b"></i>B plants ${P.B.toFixed(3)}, not trained</span>`;
  tip.hidden=false;
  const tw=tip.offsetWidth;let L=cx+12;if(L+tw>r.width)L=cx-12-tw;
  tip.style.left=Math.max(0,L)+'px';tip.style.top=geo.m.t+'px';
});
pf.addEventListener('pointerleave',()=>{tip.hidden=true;cross.hidden=true;});
