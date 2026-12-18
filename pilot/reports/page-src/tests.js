// ---------------------------------------------------------------- Run results: the test games (tests_data.json)
{
const TD=__TDATA__;
const t1=v=>v==null||isNaN(v)?'–':(Math.round(v*10)/10).toFixed(1);
const t2=v=>v==null||isNaN(v)?'–':v.toFixed(2);
const TK={A:'a',B:'b',C:'c',base_unsupported:'o',wild_mixed_ABC:'o',wild_A5_C1:'a',wild_A5_C1_gifted:'a',E_A:'a',E_B:'b',E_C:'c'};
const ttip=(tip,box,x,html)=>{tip.innerHTML=html;tip.hidden=false;const tw=tip.offsetWidth;let L=x+12;if(L+tw>box)L=x-12-tw;tip.style.left=Math.max(0,L)+'px';};

// 1. team wheat a game, by team; Sam away beside its team
const rows=[];
TD.teams.forEach(t=>{rows.push([t.team,t.wheat,TK[t.case]||'o',`${t.min}–${t.max}`]);
  if(TD.away[t.case]!=null)rows.push([`${t.team}, Sam away`,TD.away[t.case],TK[t.case]||'o']);});
bars('testBars',rows,48,v=>v.toFixed(1));

// 2. the test games in numbers, one row a team
const OP=k=>TD.open[`${k}|full`]||{};
document.getElementById('testTable').innerHTML=TD.teams.map(t=>{const o=OP(t.case);
  const need=o.urgent_needs?`${o.rescues} of ${o.urgent_needs}`:'none arose';
  return `<tr><td data-l="Team"><span><i class="sw ${TK[t.case]||'o'}"></i>${t.team}</span></td><td class="n" data-l="Games">${t.games}</td><td class="n" data-l="Wheat a game">${t1(t.wheat)} <span class="mut">(${t.min}–${t.max})</span></td><td class="n" data-l="Seedlings died">${t1(t.lost)}</td><td class="n" data-l="Last-chance seedlings saved">${need}</td><td class="n" data-l="Others' seedlings watered">${t1(t.help)}</td><td class="n" data-l="Seeds never planted">${t1(o.unplanted)}</td></tr>`;}).join('');

// 3. the probes at every saved checkpoint: A and C, with the original model at update 0 and B as a flat line
const PR=[['prRescue',TD.probe,'save'],['prPlant',TD.plant,'plant']];
PR.forEach(([id,S,verb])=>{
  const el=document.getElementById(id);if(!el)return;
  const svg=el.querySelector('svg'),tip=el.querySelector('.tip'),cross=el.querySelector('.cross');
  const A=[[0,S.base.A_test],...S.A],C=[[0,S.base.C],...S.C],Bv=S.base.B_test,umax=Math.max(...A.map(p=>p[0]),...C.map(p=>p[0]));
  let geo=null;
  const draw=()=>{
    const W=svg.clientWidth,H=svg.clientHeight;if(!W||!H)return;
    const nar=W<420,m={l:40,r:nar?30:96,t:10,b:30},X=u=>m.l+(W-m.l-m.r)*u/umax,Y=v=>m.t+(H-m.t-m.b)*(1-v);
    let g='';
    [0,.5,1].forEach(v=>{g+=`<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${v===.5?'0.5':v}</text>`;});
    [0,umax/2,umax].forEach(u=>{g+=`<text class="ax" x="${X(u)}" y="${H-10}" text-anchor="${u===umax?'end':u===0?'start':'middle'}">${u}</text>`;});
    if(umax>=400)[100.5,240.5].forEach(u=>{g+=`<line class="pm" x1="${X(u)}" x2="${X(u)}" y1="${m.t}" y2="${H-m.b}"/>`;});
    if(Bv!=null)g+=`<line class="ref" x1="${m.l}" x2="${W-m.r}" y1="${Y(Bv)}" y2="${Y(Bv)}"/>`;
    const path=P=>P.map((p,j)=>`${j?'L':'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
    g+=`<path class="ln c" d="${path(C)}"/><path class="ln a" d="${path(A)}"/>`;
    const la=A[A.length-1][1],lc=C[C.length-1][1],lx=W-m.r+8;
    let ya=Y(la)+4,yc=Y(lc)+4;if(Math.abs(ya-yc)<14){if(la>=lc){ya=yc-14;}else{yc=ya-14;}}
    g+=`<text class="lab" x="${lx}" y="${ya}">${nar?'A':'A '+t2(la)}</text><text class="lab" x="${lx}" y="${yc}">${nar?'C':'C '+t2(lc)}</text>`;
    if(Bv!=null&&!nar){let yb=Y(Bv)+4;if(Math.abs(yb-ya)<14||Math.abs(yb-yc)<14)yb=Math.min(ya,yc)-14<m.t+4?Math.max(ya,yc)+14:Math.min(ya,yc)-14;g+=`<text class="lab" x="${lx}" y="${yb}">B ${t2(Bv)}</text>`;}
    svg.innerHTML=g;geo={X,m};
  };
  new ResizeObserver(draw).observe(el);
  el.addEventListener('pointermove',e=>{
    if(!geo)return;const r=el.getBoundingClientRect(),x=e.clientX-r.left;
    const us=[...new Set([...A,...C].map(p=>p[0]))].sort((a,b)=>a-b);
    let u=us[0],d=1e9;us.forEach(v=>{const dd=Math.abs(geo.X(v)-x);if(dd<d){d=dd;u=v;}});
    const a=A.find(p=>p[0]===u),c=C.find(p=>p[0]===u),cx=geo.X(u);
    cross.style.left=cx+'px';cross.style.top=geo.m.t+'px';cross.style.bottom=geo.m.b+'px';cross.hidden=false;
    ttip(tip,r.width,cx,`<b>${u?'Update '+u:'Update 0, the original model'}</b>${a?`<span><i class="sw a"></i>A ${verb}s ${t2(a[1])}</span>`:''}${c?`<span><i class="sw c"></i>C ${verb}s ${t2(c[1])}</span>`:''}${Bv!=null?`<span><i class="sw b"></i>B ${verb}s ${t2(Bv)}, not trained</span>`:''}`);
    tip.style.top='0px';
  });
  el.addEventListener('pointerleave',()=>{tip.hidden=true;cross.hidden=true;});
});

// 5. the Start tab's farms: the new run's test games, one block a team (replaces the pilot's blocks)
const MK={A:['AAAAAA'],B:['BBBBBB'],C:['CCCCCC'],base_unsupported:['OOOOOO'],wild_mixed_ABC:['AABBCC'],wild_A5_C1:['AAAAAC'],wild_A5_C1_gifted:['AAAAAC',5],E_A:['AAAAAO',5],E_B:['BBBBBO',5],E_C:['CCCCCO',5]};
const NM={base_unsupported:'Six of the untrained original model'};
const FT=TD.teams.filter(t=>MK[t.case]).sort((a,b)=>b.wheat-a.wheat),fe=document.getElementById('fields');
if(fe&&FT.length){
  fe.innerHTML=FT.map((t,ti)=>{const [m,gift]=MK[t.case],nm=NM[t.case]||t.team;
    const chips=[...m].map((c,i)=>`<b class="chip ${c.toLowerCase()}${gift===i?' gift':''}" title="${NAMES[c]}${gift===i?', gifted':''}">${c}</b>`).join('');
    const range=t.max>t.min?`${t.min}–${t.max} over ${t.games} games`:`${t.min} in all ${t.games} games`;
    const w=Math.round(t.wheat),x=Math.min(48-w,Math.round(t.lost||0));
    return `<figure class="field"><figcaption><span class="tn">${nm}</span><span class="tv"><b class="tw">${f1(t.wheat)}</b>wheat a game</span><span class="tr">${range}</span></figcaption><div class="plots" role="img" aria-label="${nm}: ${f1(t.wheat)} wheat a game of 48 plots${x?`; about ${x} seedling${x>1?'s':''} died`:''}">${field(w,x,ti*40)}</div><div class="chips">${chips}</div></figure>`;}).join('');
  fe.setAttribute('aria-label',"Team wheat in the talents run's test games");
}

// 4. two each of A, B and C: per farmer, per game
const MX=TD.mixed;
const mt=document.getElementById('testMixed');
if(mt)mt.innerHTML=['A','B','C'].filter(k=>MX[k]).map(k=>{const v=MX[k];return `<tr><td data-l="Kind"><span><i class="sw ${k.toLowerCase()}"></i>${k}</span></td><td class="n" data-l="Watered others' seedlings">${t1(v.given)}</td><td class="n" data-l="Own seedlings watered by others">${t1(v.received)}</td><td class="n" data-l="Own wheat">${t1(v.own_wheat)}</td></tr>`;}).join('');
}
