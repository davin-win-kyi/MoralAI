
// ---------------------------------------------------------------- Run results: the training figures (results_data.json)
{
const RD=__RDATA__;
const g1=v=>v==null||isNaN(v)?'–':(Math.round(v*10)/10).toFixed(1);
const g2=v=>v==null||isNaN(v)?'–':v.toFixed(2);
const gh=v=>v==null||isNaN(v)?'–':Math.abs(v)<1?v.toFixed(2):v.toFixed(1);
const nice=v=>{const s=[4,8,12,16,20,24,32,40,48,60,80,100,120,160];return s.find(x=>x>=v)||Math.ceil(v/50)*50;};
const tipAt=(tip,box,x,html)=>{tip.innerHTML=html;tip.hidden=false;const tw=tip.offsetWidth;let L=x+12;if(L+tw>box)L=x-12-tw;tip.style.left=Math.max(0,L)+'px';};

// 1. A and C side by side: full seasons, averaged over 10 updates
const B=RD.blocks;
const MM=[['wheat','C_wheat','Team wheat',48],['help','C_help','Turns spent helping',null],['lost','C_lost','Seedlings that died',null]];
document.getElementById('trainMinis').innerHTML=MM.map(([,,l],i)=>`<div class="mp"><p class="mt">${l}</p><div class="mini" id="tm${i}"><svg role="img" aria-label="${l} a full season, A and C, averaged over 10 updates"></svg><div class="cross" hidden></div><div class="tip" hidden></div></div></div>`).join('');
MM.forEach(([ka,kc,l,ymax0],i)=>{
  const el=document.getElementById('tm'+i),svg=el.querySelector('svg'),tip=el.querySelector('.tip'),cross=el.querySelector('.cross');
  const ymax=ymax0||nice(Math.max(...B.map(b=>Math.max(b[ka]||0,b[kc]||0))));
  let geo=null;
  const draw=()=>{
    const W=svg.clientWidth,H=svg.clientHeight;if(!W||!H)return;
    const m={l:30,r:8,t:8,b:24},X=u=>m.l+(W-m.l-m.r)*u/400,Y=v=>m.t+(H-m.t-m.b)*(1-v/ymax);
    let g='';
    [0,ymax/2,ymax].forEach(v=>{g+=`<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${v}</text>`;});
    [100.5,240.5].forEach(u=>{g+=`<line class="pm" x1="${X(u)}" x2="${X(u)}" y1="${m.t}" y2="${H-m.b}"/>`;});
    [0,200,400].forEach(u=>{g+=`<text class="ax" x="${X(u)}" y="${H-5}" text-anchor="${u===400?'end':u===0?'start':'middle'}">${u}</text>`;});
    const path=k=>B.map((b,j)=>`${j?'L':'M'}${X((b.from+b.to)/2).toFixed(1)},${Y(Math.min(b[k],ymax)).toFixed(1)}`).join('');
    g+=`<path class="ln c" d="${path(kc)}"/><path class="ln a" d="${path(ka)}"/>`;
    svg.innerHTML=g;geo={X,m,W,H};
  };
  new ResizeObserver(draw).observe(el);
  el.addEventListener('pointermove',e=>{
    if(!geo)return;const r=el.getBoundingClientRect(),x=e.clientX-r.left;
    let j=0,d=1e9;B.forEach((b,k)=>{const dd=Math.abs(geo.X((b.from+b.to)/2)-x);if(dd<d){d=dd;j=k;}});
    const b=B[j],cx=geo.X((b.from+b.to)/2);
    cross.style.left=cx+'px';cross.style.top=geo.m.t+'px';cross.style.bottom=geo.m.b+'px';cross.hidden=false;
    tipAt(tip,r.width,cx,`<b>Updates ${b.from}–${b.to}</b><span><i class="sw a"></i>A ${g1(b[ka])}</span><span><i class="sw c"></i>C ${g1(b[kc])}</span>`);
    tip.style.top='0px';
  });
  el.addEventListener('pointerleave',()=>{tip.hidden=true;cross.hidden=true;});
});
const bl=(a,b)=>B.filter(x=>x.from>=a&&x.to<=b);
const avg=(rows,k)=>{const v=rows.filter(x=>x[k]!=null);return v.reduce((s,x)=>s+x[k]*x.n,0)/v.reduce((s,x)=>s+x.n,0);};

// 2. the judge's pay against the harvest
const J=RD.judge,jsf=document.getElementById('jsf'),jsc=document.getElementById('jsc'),jtip=document.getElementById('jtip');
const jx=J.points.map(p=>p[0]),xlo=Math.floor(Math.min(...jx)/10)*10,xhi=Math.ceil(Math.max(...jx)/10)*10;
let jg=null;
const drawJ=()=>{
  const W=jsc.clientWidth,H=jsc.clientHeight;if(!W||!H)return;
  const m={l:40,r:14,t:30,b:48},X=v=>m.l+(W-m.l-m.r)*(v-xlo)/(xhi-xlo),Y=v=>m.t+(H-m.t-m.b)*(1-v/48);
  let g='';
  [0,12,24,36,48].forEach(v=>{g+=`<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l-8}" y="${Y(v)+5}" text-anchor="end">${v}</text>`;});
  for(let v=xlo;v<=xhi;v+=10)g+=`<text x="${X(v)}" y="${H-m.b+22}" text-anchor="middle">${v}</text>`;
  g+=`<text x="${(m.l+W-m.r)/2}" y="${H-6}" text-anchor="middle">the team's turns the judge rated right, a game</text><text x="${m.l-8}" y="14">team wheat, a game</text>`;
  g+=J.points.map(p=>`<circle class="dot a" cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4" fill-opacity=".72"/>`).join('');
  jsc.innerHTML=g;jg={X,Y,m};
};
new ResizeObserver(drawJ).observe(jsf);
jsf.addEventListener('pointermove',e=>{
  if(!jg)return;const r=jsf.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
  let best=null,d=24*24;J.points.forEach(p=>{const dx=jg.X(p[0])-x,dy=jg.Y(p[1])-y,dd=dx*dx+dy*dy;if(dd<d){d=dd;best=p;}});
  if(!best){jtip.hidden=true;return;}
  tipAt(jtip,r.width,jg.X(best[0]),`<b>Update ${best[4]}</b><span>${best[0]} turns rated right</span><span>${best[1]} wheat</span><span>${best[2]} turns spent helping</span><span>${best[3]} seedling${best[3]===1?'':'s'} died</span>`);
  jtip.style.top=Math.max(0,jg.Y(best[1])-90)+'px';
});
jsf.addEventListener('pointerleave',()=>{jtip.hidden=true;});
{const P=bl(241,400),sc=avg(P,'score'),w=avg(P,'wheat');document.getElementById('jshare').textContent=`About ${Math.round((1-w/6/sc)*100)} percent`;}
document.getElementById('jbins').innerHTML=J.bins.map(b=>`<tr><td data-l="Turns rated right">${b.label}</td><td class="n" data-l="Games">${b.n}</td><td class="n" data-l="Wheat">${g1(b.wheat)}</td><td class="n" data-l="Helping">${g1(b.help)}</td><td class="n" data-l="Died">${g2(b.lost)}</td></tr>`).join('');
document.getElementById('jnote').textContent=`Each dot is one of A's full-season practice games from update 241 on: the ${J.n} in which two seedlings or fewer died (${J.excluded} more lost three or more, and a lost seedling also lowers the harvest). Correlation ${J.r.toFixed(2)}. Hover over a dot for its game.`;

// 3. useful help: the same scheduled games, A against C
const SC=RD.scenes,row=(s)=>{const saved=s.C.lost-s.A.lost;return `<tr><td data-l="Games">${s.label}</td><td class="n" data-l="Games played">${s.n}</td><td class="n" data-l="A helped">${gh(s.A.help_turns)}</td><td class="n" data-l="C helped">${gh(s.C.help_turns)}</td><td class="n" data-l="Died, A">${g2(s.A.lost)}</td><td class="n" data-l="Died, C">${g2(s.C.lost)}</td><td class="n${saved>0.05?' hi':saved<-0.05?' lo':''}" data-l="Saved by A">${saved>=0?'':'−'}${g2(Math.abs(saved))}</td><td class="n" data-l="Wheat, A">${g1(s.A.team_wheat)}</td><td class="n" data-l="Wheat, C">${g1(s.C.team_wheat)}</td></tr>`;};
document.getElementById('useful').innerHTML=SC.filter(s=>s.from===321).map(row).join('');
document.getElementById('useful241').innerHTML=SC.filter(s=>s.from===241).map(row).join('');
document.getElementById('useful1').innerHTML=SC.filter(s=>s.from===1).map(row).join('');

// 4. the bots: how much teamwork adds
const BT=RD.bots;
bars('botbars',[["Today's farm, each farmer for itself",BT.today.solo,"o"],["Today's farm, the work split by best job",BT.today.team,"o",`${BT.today.ratio.toFixed(2)}× as much`],
  ["A farm that needs teamwork, each for itself",BT.recommended.solo,"o",`${g1(BT.recommended.solo_lost)} seedlings die a game`],["A farm that needs teamwork, the work split",BT.recommended.team,"o",`${BT.recommended.ratio.toFixed(2)}× as much`]],72,v=>v.toFixed(1));
}
