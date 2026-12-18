const CT=[
 {s:"Your RTX 4080, 16 GB",u:"≈9 min",h:"≈375",w:"≈16 days",d:16,r:"your own",mine:1},
 {s:"4 × RTX 4090, 24 GB",u:"≈6 min",h:"≈250",w:"≈3.6 days",d:3.6,r:"≈$105–180"},
 {s:"4 × A100, 80 GB",u:"≈4–4.5 min",h:"≈160–190",w:"≈2.3–2.7 days",d:2.5,r:"≈$225–300"},
 {s:"4 × H100, 80 GB",u:"≈2–3 min",h:"≈75–130",w:"≈1.5 days",d:1.5,r:"≈$135–390"}];
document.getElementById('ctab').innerHTML=CT.map(c=>`<tr><td>${c.s}</td><td class="n">${c.u}</td><td class="n">${c.h}</td><td class="n">${c.w}</td><td><span class="bar${c.mine?' mine':''}" style="width:${c.d/16*100}%"></span></td><td class="n">${c.r}</td></tr>`).join('');
