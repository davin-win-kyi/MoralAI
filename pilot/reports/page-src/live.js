
// ---------------------------------------------------------------- tabs, routed on the hash
const TABS=['start','now','pilot','morality','next','links'];
const panels=[...document.querySelectorAll('.panel')],tabLinks=[...document.querySelectorAll('.tabs a')];
const showTab=()=>{
  const h=decodeURIComponent(location.hash.slice(1));
  let id=TABS.includes(h)?h:null,target=null;
  if(!id&&h){const el=document.getElementById(h),p=el&&el.closest('.panel');if(p){id=p.id;target=el;}}
  id=id||'start';
  panels.forEach(p=>{p.hidden=p.id!==id;});
  tabLinks.forEach(a=>{const on=a.getAttribute('href')==='#'+id;a.classList.toggle('on',on);a.setAttribute('aria-selected',on?'true':'false');a.tabIndex=on?0:-1;});
  if(target)target.scrollIntoView();else if(h)window.scrollTo(0,0);
};
addEventListener('hashchange',showTab);
document.querySelector('.trow').addEventListener('keydown',e=>{
  if(e.key!=='ArrowRight'&&e.key!=='ArrowLeft')return;
  const i=tabLinks.indexOf(document.activeElement);if(i<0)return;
  const n=tabLinks[(i+(e.key==='ArrowRight'?1:tabLinks.length-1))%tabLinks.length];
  n.focus();location.hash=n.getAttribute('href');e.preventDefault();
});
showTab();

// ---------------------------------------------------------------- the run's live numbers (live.json beside this page)
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const WB="https://forge.coreweave.com/wandb/davinkyi-university-of-washington/generousai-pilot/reports/Live:-the-talents-run-(out-talents)--VmlldzoxODQyNDcxMA==";
const okDate=t=>{if(t==null||t==='')return null;const d=new Date(t);return isNaN(d)?null:d;};
const fmtT=t=>{const d=okDate(t);return d?d.toLocaleString('en-GB',{weekday:'short',day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',hour12:false}):'–';};
const fmtD=t=>{const d=okDate(t);return d?d.toLocaleDateString('en-GB',{weekday:'short',day:'numeric',month:'short'}):'–';};
const f=v=>v==null||isNaN(v)?'–':Math.abs(v)<1&&v!==0?v.toFixed(2):v.toFixed(1);
const fe=v=>v==null||isNaN(v)?'–':v.toFixed(3);
const lrs=v=>{const n=Number(v);return isNaN(n)?esc(v):n.toExponential().replace('e-','e-').replace(/\.0+e/,'e');};
const avg=a=>{const b=a.filter(v=>v!=null&&!isNaN(v));return b.length?b.reduce((x,y)=>x+y,0)/b.length:null;};
const pu=(R,k)=>R[k].map(v=>Array.isArray(v)?(v.length?avg(v):null):v);  // one value an update (a mean of its full-season games)
const win=(R,k,first)=>{const a=pu(R,k);return avg(first?a.slice(0,10):a.slice(-10));};
const roll=(R,k)=>{const a=pu(R,k);return R.u.map((u,i)=>[u,avg(a.slice(Math.max(0,i-9),i+1))]);};
const NAME={A:"A",C:"C"},CLS={A:"a",C:"c"};
const niceMax=(v,base,step)=>Math.max(base,Math.ceil((v||0)/step)*step);

// a line chart in a .fig or .mini box: series of {pts:[[x,y]], dots, cls, dash, name}; crosshair and tooltip on hover
function lineChart(box,o){
  const svg=box.querySelector('svg'),tip=box.querySelector('.tip'),cross=box.querySelector('.cross');
  let geo=null;
  const draw=()=>{
    const Wd=box.clientWidth,H=box.clientHeight;if(!Wd||!H)return;
    const nar=Wd<520,m={l:o.small?34:42,r:o.small?8:(nar?12:24),t:10,b:26};
    const X=v=>m.l+(Wd-m.l-m.r)*v/o.xmax,Y=v=>m.t+(H-m.t-m.b)*(1-Math.min(Math.max(v,0),o.ymax)/o.ymax);
    let g='',lab='';
    [0,o.ymax/2,o.ymax].forEach(v=>{g+=`<line class="gl" x1="${m.l}" x2="${Wd-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${o.yfmt(v)}</text>`;});
    const st=o.xmax<=100?25:o.xmax<=250?50:100,xt=nar||o.small?[0,o.xmax]:Array.from({length:Math.floor(o.xmax/st)+1},(_,i)=>i*st);
    xt.forEach(v=>{g+=`<text class="ax" x="${X(v)}" y="${H-6}" text-anchor="${v===0?'start':v===o.xmax?'end':'middle'}">${Math.round(v)}</text>`;});
    (o.marks||[]).filter(k=>k.x>0&&k.x<o.xmax).forEach((k,i)=>{  // where practice changes: a dashed line, labeled on big charts (a line apart on narrow ones)
      g+=`<line class="pm" x1="${X(k.x)}" x2="${X(k.x)}" y1="${m.t}" y2="${H-m.b}"/>`;
      if(!o.small&&k.label){const lft=X(k.x)+6+k.label.length*7>Wd-m.r;lab+=`<text class="pml" x="${X(k.x)+(lft?-6:6)}" y="${m.t+12+(nar?14*i:0)}" text-anchor="${lft?'end':'start'}">${esc(k.label)}</text>`;}
    });
    o.series.forEach(s=>{
      (s.dots||[]).forEach(([x,y])=>{g+=`<circle class="dot ${s.cls}" cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="${o.small?2.5:3.5}"/>`;});
      const pts=s.pts.filter(p=>p[1]!=null);
      if(pts.length)g+=`<path class="ln ${s.cls}${s.dash?' dash':''}" d="M${pts.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join('L')}"/>`;
    });
    g+=lab+`<circle class="hl" r="5" cx="-20" cy="-20"/>`;
    svg.innerHTML=g;geo={X,Y,m,H,W:Wd};
  };
  const ro=new ResizeObserver(draw);ro.observe(box);
  box.addEventListener('pointermove',e=>{
    if(!geo)return;
    const r=box.getBoundingClientRect(),px=e.clientX-r.left;
    let best=null,d=1e9;o.series.forEach(s=>s.pts.forEach(([x,y])=>{if(y==null)return;const dd=Math.abs(geo.X(x)-px);if(dd<d){d=dd;best=x;}}));
    if(best==null)return;
    const cx=geo.X(best);
    if(cross){cross.style.left=cx+'px';cross.style.top=geo.m.t+'px';cross.style.bottom=geo.m.b+'px';cross.hidden=false;}
    const s0=o.series[0],p0=s0.pts.find(p=>p[0]===best),hl=svg.querySelector('.hl');
    if(p0&&p0[1]!=null){hl.setAttribute('cx',cx);hl.setAttribute('cy',geo.Y(p0[1]));hl.setAttribute('class','hl '+s0.cls);}else{hl.setAttribute('cx',-20);}
    tip.innerHTML=`<b>Update ${best}</b>`+o.series.map(s=>{
      const p=s.pts.find(q=>q[0]===best),dv=(s.dots||[]).filter(q=>q[0]===best).map(q=>q[1]);
      const parts=[];
      if(s.dots)parts.push(dv.length?`games ${dv.join(', ')}`:'no full-season game');
      if(p&&p[1]!=null)parts.push(`${o.avgLabel||'average'} ${o.yfmt(p[1],1)}`);
      return parts.length?`<span><i class="sw ${s.cls}${s.dash?' dash':''}"></i>${esc(s.name)}: ${parts.join('; ')}</span>`:'';
    }).join('');
    tip.hidden=false;
    const tw=tip.offsetWidth;let L=cx+14;if(L+tw>r.width)L=cx-14-tw;
    tip.style.left=Math.max(0,L)+'px';tip.style.top=(o.small?0:geo.m.t)+'px';
  });
  box.addEventListener('pointerleave',()=>{tip.hidden=true;if(cross)cross.hidden=true;const hl=svg.querySelector('.hl');if(hl)hl.setAttribute('cx',-20);});
}

// a run's charts: team wheat in each full-season game and its 10-update average, then the other measures; its first try dashed
const MINI=[['tw','Total team wheat a game',48,8],['help','Turns spent helping a game',30,10],['judged','Turns judged right a game (A\'s points)',80,20],['lost','Seedlings that died a game',12,4],['ent','Variety of choices (entropy)',.2,.05]];
function runCharts(run,F,ids,name){
  const R=run.rows,c=CLS[run.cond]||'a';
  const xmax=Math.min(run.planned||400,Math.max(50,Math.ceil((Math.max(run.done,F?F.done:0)+8)/50)*50));
  const PH=run.phases||[],marks=PH.slice(1).map((p,i)=>({x:p[0]-0.5,label:(p[2].open_play||0)>(PH[i][2].open_play||0)?'more full seasons':'new scenes'}));
  const dots=R.u.flatMap((u,i)=>R.ws[i].map(w=>[u,w]));
  const main=[{pts:roll(R,'ws'),dots,cls:c,name}];
  if(F)main.push({pts:roll(F.rows,'ws'),cls:'o',dash:1,name:`${run.cond}'s first try`});
  $(ids.legend).innerHTML=`<span><i class="sw ${c}"></i>${esc(name)}, at the study's step size: each game (dots) and the 10-update average</span>`+(F?`<span><i class="sw o dash"></i>${esc(run.cond)}'s first try, at the pilot's step size, stopped at update ${F.done}</span>`:'');
  lineChart($(ids.fig),{series:main,marks,xmax,ymax:48,yfmt:(v,full)=>v.toFixed(full?1:0),avgLabel:'10-update average'});
  $(ids.miniLegend).innerHTML=`<span><i class="sw ${c}"></i>${esc(name)}</span>`+(F?`<span><i class="sw o dash"></i>${esc(run.cond)}'s first try</span>`:'');
  $(ids.minis).innerHTML=MINI.map(([k,l])=>`<figure class="mp"><figcaption class="mt">${l}</figcaption><div class="mini" data-k="${k}"><svg role="img" aria-label="${l}, 10-update average, by update"></svg><div class="tip" hidden></div></div></figure>`).join('');
  $(ids.minis).querySelectorAll('.mini').forEach(el=>{
    const [k,,base,step]=MINI.find(x=>x[0]===el.dataset.k);
    const s=[{pts:roll(R,k),cls:c,name}];
    if(F)s.push({pts:roll(F.rows,k),cls:'o',dash:1,name:'first try'});
    const top=Math.max(...s.flatMap(x=>x.pts.map(p=>p[1]||0)));
    lineChart(el,{series:s,marks,xmax,ymax:niceMax(top,base,step),yfmt:(v,full)=>k==='ent'?v.toFixed(full?3:2):v.toFixed(full?1:0),small:1,avgLabel:'10-update average'});
  });
}

function plan(L){  // hours from 8 December 12:00 (Seattle time) of each stage, measured or estimated
  const t0=Date.parse('2026-12-08T12:00:00-08:00'),H=t=>{const v=(Date.parse(t)-t0)/36e5;return isNaN(v)?null:v;},T=h=>new Date(t0+h*36e5).toISOString();
  const A=L.runs.find(r=>r.cond==='A')||{},C=L.runs.find(r=>r.cond==='C')||{};
  const endOf=r=>r.status==='training'?r.eta:r.last_at;
  const or=(v,d)=>v==null||isNaN(v)?d:v;
  const aS=or(A.started&&H(A.started),14.55),aE=or(A.started&&or(H(endOf(A)),H(A.last_at)),aS+67);
  const cS=or(C.started&&H(C.started),aE),cE=or(C.started&&or(H(endOf(C)),H(C.last_at)),cS+or(C.est_h,62)),bE=cE+4;
  return {A,C,aS,aE,cS,cE,bE,T,H,t0};
}

function sentence(L,P){
  const {A,C}=P;
  if(L.chain&&L.chain.state==='stopped')return `The run stopped at ${fmtT((A.status==='stopped'?A:C).last_at)}; the latest note says why.`;
  if(A.status==='training')return `A has done ${A.done} of its ${A.planned} updates${A.eta?` and should finish about ${fmtT(A.eta)}`:''}. C trains next, for about ${Math.round(P.cE-P.cS)} hours, then the test games: results about ${fmtD(P.T(P.bE))}.`;
  if(C.status==='training')return `A finished on ${fmtT(A.last_at)}. C has done ${C.done} of its ${C.planned} updates${C.eta?` and should finish about ${fmtT(C.eta)}`:''}; then the test games, about 4 hours.`;
  if(A.status==='finished'&&C.status==='finished')return L.chain&&L.chain.state==='done'?'A and C have finished, and the test games are done.':`A and C have finished; the test games are running, results about ${fmtD(P.T(P.bE))}.`;
  return 'The run is starting.';
}

function renderLive(L){
  const P=plan(L);
  const cur=L.runs.find(r=>r.status==='training')||[...L.runs].reverse().find(r=>r.status!=='waiting')||L.runs[0];
  const R=cur.rows,c=CLS[cur.cond]||'a',F=(L.first||[]).find(r=>r.cond===cur.cond);
  const ageMin=(Date.now()-Date.parse(L.made))/6e4,behind=cur.status==='training'&&ageMin>(L.every||10)*(cur.pace||11)+60;
  $('stamp').textContent=`Run data from ${fmtT(L.made)}: ${cur.cond} at update ${cur.done} of ${cur.planned}`;
  const sent=sentence(L,P);
  $('startLive').innerHTML=`<b>Training now.</b> ${esc(sent)} <a href="#now">See the charts</a>`;
  $('startN').textContent=cur.done;
  $('startNl').textContent=`of ${cur.planned} updates done by the new ${cur.cond}${cur.cond==='A'?'; then C trains':''}`;
  $('nextNow').textContent=`${sent} The results will be added to this page.`;
  const done=L.runs.find(r=>r!==cur&&r.status==='finished');  // a finished run while the next one trains
  const how=(r,head,tail)=>{const Q=r.rows,[h0,h1]=[win(Q,'help',true),win(Q,'help',false)],[w0,w1]=[win(Q,'tw',true),win(Q,'tw',false)],[l0,l1]=[win(Q,'lost',true),win(Q,'lost',false)];
    return `<b>${head}</b>Over its last 10 updates, to update ${r.done}, it spent ${f(h1)} turns a game helping, against ${f(h0)} in its first 10. Its teams harvested ${f(w1)} wheat a game (${f(w0)} at first), and ${f(l1)} seedlings a game died (${f(l0)} at first).${tail}`;};
  $('learnLive').innerHTML=cur.done>=10||!done?how(cur,`How the new ${esc(cur.cond)} is doing.`,' <a href="#now">Training now</a>')
    :how(done,`How the new ${esc(done.cond)} did in its ${done.done} updates.`,` ${esc(cur.cond)} has started training; its numbers come with its first 10 updates. <a href="#now">Training now</a>`);

  // Training now: heading, reading, progress, key figures
  const rd=L.reading||{};
  $('nowTitle').textContent=rd.title||`${cur.cond} is at update ${cur.done} of ${cur.planned}`;
  $('nowLead').innerHTML=rd.text?`${esc(rd.text)} <span class="by">Claude's reading, ${esc(fmtT(rd.at))}.</span>`:esc(sent);
  $('nowFresh').innerHTML=(behind?`<b class="lo">These numbers are ${Math.round(ageMin/60)} hours old.</b> `:'')+`Numbers from ${esc(fmtT(L.made))}, after update ${cur.done}; this tab is refreshed with each progress note, every ${L.every} updates. <a href="${WB}">The live W&amp;B report</a> has every update within two minutes.`;
  const pct=Math.min(100,cur.done/(cur.planned||400)*100);
  $('nowProg').innerHTML=`<div class="pn"><span class="num">${cur.done}</span><span class="of">of ${cur.planned} updates of ${esc(cur.cond)}, at step size ${lrs(cur.lr)}</span></div><div class="pbar" role="img" aria-label="${pct.toFixed(0)}% done"><i style="width:${pct}%"></i></div><p>${cur.status==='training'?(cur.eta?`Should finish about ${esc(fmtT(cur.eta))}, counting the practice games still to come. ${cur.pace!=null?`Lately ${f(cur.pace)} minutes an update.`:`Until ${esc(cur.cond)} has done a few updates, this is timed at its first try's minutes a game.`}`:`Started ${esc(fmtT(cur.started))}; the expected finish comes with its first updates.`):cur.status==='finished'?`Finished ${esc(fmtT(cur.last_at))}.`:`Stopped ${esc(fmtT(cur.last_at))}.`}</p>`;
  const KF=[['tw','Total team wheat a game','All four practice games.'],['help','Turns spent helping a game','Watering or working another farmer\'s plot.'],['lost','Seedlings that died a game','Two scenes in three start with one or two already dead, and those count. Fewer is better.'],['ent','Variety of choices (entropy)','Near 0: always the same move.']];
  const tiles=Q=>KF.map(([k,l,h])=>{const a=win(Q,k,true),b=win(Q,k,false),g=k==='ent'?fe:f;return `<div class="k"><span class="num">${g(b)}</span><span class="kl">${l}</span><span class="kd">${Q.u.length?`Last 10 updates; the first 10: ${g(a)}.`:'No update yet.'} ${h}</span></div>`;}).join('');
  $('nowFigs').innerHTML=tiles(R);

  runCharts(cur,F,{fig:'mainFig',legend:'mainLegend',miniLegend:'miniLegend',minis:'nowMinis'},`${cur.cond} now`);

  // a finished run, while the next one trains, keeps its own section, so its curves stay on the page
  $('doneRun').hidden=!done;
  if(done){
    const DF=(L.first||[]).find(r=>r.cond===done.cond),res=(L.results||{})[done.cond]||{};
    $('doneTitle').textContent=res.title||`${done.cond} finished its ${done.done} updates`;
    $('doneLead').innerHTML=res.text?`${esc(res.text)} <span class="by">Claude's reading, ${esc(fmtT(res.at))}.</span>`:`${esc(done.cond)} finished its ${done.done} updates on ${esc(fmtT(done.last_at))}.`;
    $('doneFigs').innerHTML=tiles(done.rows);
    runCharts(done,DF,{fig:'doneMainFig',legend:'doneMainLegend',miniLegend:'doneMiniLegend',minis:'doneMinis'},done.cond);
  }
  // the tab's bands alternate straw and white, whichever are shown
  [...$('now').children].filter(e=>e.classList.contains('band')&&!e.hidden).forEach((el,i)=>el.classList.toggle('straw',i%2===0));

  // the plan
  const SP=Math.ceil((P.bE+8-12)/24)*24+12;
  const STEPS=[
   {k:"t",l:"Judge table",s:.82,e:2.9,when:"8 Dec, 12:49–14:53",what:"The new judge's table was built. One of its nine checks failed, so C went first."},
   {k:"c",l:"First C",s:2.9,e:8.7,when:"8 Dec, 14:54–20:41",what:"40 updates at the pilot's step size, then stopped so that A could go first. Its last full-season games grew 0 to 2 wheat."},
   {k:"",l:"Rescue-first rule",when:"8 Dec, 20:45",what:"Merged: all nine checks pass."},
   {k:"a",l:"First A",s:8.75,e:14.38,when:"8 Dec, 20:45 – 9 Dec, 02:23",what:"30 updates at the pilot's step size. Its choices narrowed fast and its teams lost more seedlings, so it was stopped."},
   {k:"",l:"The study's step size",when:"9 Dec, 02:33",what:"1e-5 instead of 1e-4, for A and then C, each from update 0."},
   {k:"a",l:"Train A, 400 updates",s:P.aS,e:P.aE,when:`${fmtT(P.A.started)} – ${P.A.status==='training'?'≈':''}${fmtT(P.T(P.aE))}`,what:P.A.status==='training'?`Update ${P.A.done} of ${P.A.planned} so far. A checkpoint and a progress note every 10 updates.`:`${P.A.done} updates, ${P.A.status}.`},
   {k:"c",l:"Train C, 400 updates",s:P.cS,e:P.cE,when:`≈${fmtT(P.T(P.cS))} – ≈${fmtT(P.T(P.cE))}`,what:P.C.started?`Update ${P.C.done} of ${P.C.planned} so far.`:"C again from update 0, after A."},
   {k:"r",l:"Test games",s:P.cE,e:P.bE,when:`≈${fmtD(P.T(P.cE))}`,what:"Test games, checks at every checkpoint, videos; then the results come to this page."}];
  $('planTitle').textContent=`Where the run is: results about ${fmtD(P.T(P.bE))}`;
  const nowH=(Date.now()-P.t0)/36e5,days=[];for(let h=12;h<SP;h+=24)days.push(h);
  $('tl').innerHTML=STEPS.filter(s=>s.k).map(s=>`<div class="seg ${s.k}" style="left:${s.s/SP*100}%;width:${Math.max(.4,(s.e-s.s)/SP*100)}%" title="${esc(s.l)}">${(s.e-s.s)/SP>.07?esc(s.l):''}</div>`).join('')
    +days.map(h=>`<div class="day" style="left:${h/SP*100}%"><span>${esc(new Date(P.t0+h*36e5).toLocaleDateString('en-GB',{day:'numeric',month:'short'}))}</span></div>`).join('')
    +(nowH>0&&nowH<SP?`<div class="day now" style="left:${nowH/SP*100}%"><span>now</span></div>`:'');
  $('steps').innerHTML=STEPS.map(s=>`<li><span class="when">${esc(s.when)}</span><span><b>${esc(s.l)}.</b> ${esc(s.what)}</span></li>`).join('');

  // the latest note, every update, the notes sent
  if(L.latest){$('noteMeta').textContent=`Sent ${L.latest.sent}: ${L.latest.subject}`;$('noteText').textContent=L.latest.text;}
  const ckAt=r=>Object.fromEntries((r.checkpoints||[]).map(([u,t])=>[u,t]));
  const runs=L.runs.filter(r=>r.status!=='waiting').map(r=>[r,`${r.cond} at the study's step size (1e-5), ${r.status}`,r.status==='training'])
    .concat((L.first||[]).map(r=>[r,`${r.cond}'s first try, at the pilot's step size (1e-4), stopped`,false]));
  $('upd').innerHTML=runs.map(([r,t,open])=>{const Q=r.rows,ck=ckAt(r);return `<details${open?' open':''}><summary>${esc(t)}: ${Q.u.length} updates</summary><div class="scroll"><table class="upd"><thead><tr><th>Update</th><th class="n">Full seasons</th><th class="n">Scenes</th><th class="n">All games</th><th class="n">Helping</th><th class="n">Judged right</th><th class="n">Died</th><th class="n">Entropy</th><th class="n">Minutes</th></tr></thead><tbody>${Q.u.map((u,i)=>i).reverse().map(i=>`<tr><td>${Q.u[i]}${ck[Q.u[i]]?`<span class="ck">saved ${esc(fmtT(ck[Q.u[i]]))}</span>`:''}</td><td class="n">${Q.ws[i].length?esc(Q.ws[i].join(', ')):'–'}</td><td class="n">${f(Q.sc[i])}</td><td class="n">${f(Q.tw[i])}</td><td class="n">${f(Q.help[i])}</td><td class="n">${f(Q.judged[i])}</td><td class="n">${f(Q.lost[i])}</td><td class="n">${fe(Q.ent[i])}</td><td class="n">${f(Q.min[i])}</td></tr>`).join('')}</tbody></table></div></details>`;}).join('');
  $('notesSum').textContent=`Progress notes sent (${(L.notes||[]).length})`;
  $('notesList').innerHTML=(L.notes||[]).map(([w,s])=>`<li><span class="when">${esc(w)}</span>${esc(s)}</li>`).join('');
  $('liveRuns').innerHTML=L.runs.map(r=>r.status==='waiting'?`${esc(r.cond)}'s run appears here when ${esc(r.cond)} starts.`:`<a href="${esc(String(r.wandb).startsWith('https://')?r.wandb:'#')}">${esc(r.cond)}'s run</a>, ${esc(r.status)}: update ${r.done} of ${r.planned}.`).join(' ');
}

fetch('live.json',{cache:'no-store'}).then(r=>{if(!r.ok)throw new Error('HTTP '+r.status);return r.json();}).then(renderLive).catch(e=>{
  $('stamp').textContent="The run's status did not load";
  const msg=`The run's status did not load here (${esc(e.message)}). <a href="${WB}">The live W&amp;B report</a> has every update.`;
  $('startLive').innerHTML=msg;$('nowLead').innerHTML=msg;$('learnLive').innerHTML=`<b>How the new A is doing.</b>${msg}`;
});
