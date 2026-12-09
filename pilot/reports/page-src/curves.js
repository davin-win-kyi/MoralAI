
// training curves from the W&B runs: one row per run, one panel per measure, columns share a scale
const MET=[["wheat","Total team wheat a game",40,v=>v.toFixed(0)],["help","Turns spent helping a game",30,v=>v.toFixed(0)],["lost","Seedlings that died a game",12,v=>v.toFixed(0)],["ent","Variety of choices (entropy)",.2,v=>v.toFixed(2)],["ret","Training signal (return)",6,v=>v.toFixed(1)]];
const ROWS=[["A","a","The pilot's A: 40 updates"],["C","c","The pilot's C: 40 updates"],["S","a",`The first A of the new run, at the pilot's step size: stopped at update ${W.S.x.length}`,{ret:12}],["T","c",`The first C of the new run, at the pilot's step size: stopped at update ${W.T.x.length}`]];
const fmt3=v=>v==null?'–':(+v).toFixed(3);
document.getElementById('rows').innerHTML=ROWS.map(([r,k,t])=>`<div class="mrow"><h3>${t} <a class="wb" href="${W[r].url}">W&amp;B run</a></h3><div class="m5">${MET.map(([m,l])=>`<figure class="mp"><figcaption class="mt">${l}</figcaption><div class="mini" data-r="${r}" data-m="${m}" data-k="${k}"><svg role="img" aria-label="${t}: ${l} by update"></svg><div class="tip" hidden></div></div></figure>`).join('')}</div><details><summary>The numbers</summary><div class="scroll"><table><thead><tr><th>Update</th>${MET.map(m=>`<th class="n">${m[1]}</th>`).join('')}</tr></thead><tbody>${W[r].x.map((x,i)=>`<tr><td>${x}</td>${MET.map(([m])=>`<td class="n">${fmt3(W[r][m][i])}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details></div>`).join('');
const XMAX=40;
document.querySelectorAll('#rows .mini').forEach(el=>{
  const s=W[el.dataset.r],[m,l,max0,fm]=MET.find(x=>x[0]===el.dataset.m),k=el.dataset.k,svg=el.querySelector('svg'),tip=el.querySelector('.tip');
  const max=((ROWS.find(r=>r[0]===el.dataset.r)||[])[3]||{})[m]||max0;  // a row's own scale, for return only
  let geo=null;
  const draw=()=>{
    const Wd=el.clientWidth,H=el.clientHeight,mg={l:36,r:10,t:8,b:24};
    if(!Wd||!H)return;
    const X=v=>mg.l+(Wd-mg.l-mg.r)*(v-1)/(XMAX-1),Y=v=>mg.t+(H-mg.t-mg.b)*(1-Math.min(v,max)/max);
    let g='';
    [0,max/2,max].forEach(v=>{g+=`<line class="gl" x1="${mg.l}" x2="${Wd-mg.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${mg.l-6}" y="${Y(v)+4}" text-anchor="end">${fm(v)}</text>`;});
    g+=`<text class="ax" x="${X(1)}" y="${H-4}">1</text><text class="ax" x="${X(XMAX)}" y="${H-4}" text-anchor="end">${XMAX}</text>`;
    const pts=s.x.map((x,i)=>s[m][i]==null?null:`${X(x).toFixed(1)},${Y(s[m][i]).toFixed(1)}`).filter(Boolean);
    g+=`<path class="ln ${k}" d="M${pts.join('L')}"/><circle class="pt ${k}" r="4.5" cx="-20" cy="-20"/>`;
    svg.innerHTML=g;geo={X,Y};
  };
  const ro=new ResizeObserver(draw);ro.observe(el);
  el.addEventListener('pointermove',e=>{
    if(!geo)return;
    const r=el.getBoundingClientRect(),px=e.clientX-r.left;
    let i=0,d=1e9;s.x.forEach((x,j)=>{const dd=Math.abs(geo.X(x)-px);if(dd<d&&s[m][j]!=null){d=dd;i=j;}});
    const cx=geo.X(s.x[i]),cy=geo.Y(s[m][i]),dot=svg.querySelector('circle');
    dot.setAttribute('cx',cx);dot.setAttribute('cy',cy);
    tip.innerHTML=`<b>Update ${s.x[i]}</b><span>${l}: ${fmt3(s[m][i])}</span>`;tip.hidden=false;
    const tw=tip.offsetWidth;let L=cx+12;if(L+tw>r.width)L=cx-12-tw;
    tip.style.left=Math.max(0,L)+'px';tip.style.top='0px';
  });
  el.addEventListener('pointerleave',()=>{tip.hidden=true;const dot=svg.querySelector('circle');if(dot){dot.setAttribute('cx',-20);dot.setAttribute('cy',-20);}});
});

