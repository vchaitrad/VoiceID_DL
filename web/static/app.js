
/* VoiceID frontend - uses existing backend API (no simulated predictions) */
(() => {
  const $ = (s, el=document) => el.querySelector(s);
  const $$ = (s, el=document) => [...el.querySelectorAll(s)];
  const state = {
    page: 'overview',
    motion: localStorage.getItem('voiceid_motion') !== 'off',
    metrics: null,
    model: null,
    history: [],
    studio: { file:null, url:null, buffer:null, sr:null, result:null },
    multi: { file:null, url:null, buffer:null, sr:null, result:null },
    intel: { file:null, url:null, buffer:null, sr:null, result:null },
  };

  const LANG_COLORS = {
    'Kannada':'#7C3AED','Hindi':'#EA580C','Tamil':'#0891B2','Telugu':'#2563EB','Marathi':'#DB2777','English':'#059669',
    'Silence/Noise':'#94A3B8','Ambiguous/Unknown':'#CBD5E1','Unknown':'#94A3B8','Insufficient Speech':'#CBD5E1'
  };
  const LANG_NATIVE = {'Kannada':'ಕನ್ನಡ','Hindi':'हिन्दी','Tamil':'தமிழ்','Telugu':'తెలుగు','Marathi':'मराठी','English':'English'};

  function esc(s){ return String(s??'').replace(/[&<>"']/g, m=>({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[m])); }
  function fmtPct(x){ return (x*100).toFixed(2)+'%'; }
  function fmtSec(s){ if(s==null||isNaN(s)) return '?'; const m=Math.floor(s/60); const ss=Math.floor(s%60); return `${m}:${String(ss).padStart(2,'0')}`; }
  function fmtSec2(s){ if(s==null||isNaN(s)) return '?'; return Number(s).toFixed(2)+'s'; }
  function clamp(n,a,b){ return Math.max(a,Math.min(b,n)); }
  function colorFor(lang){ return LANG_COLORS[lang] || '#64748B'; }

  function applyMotion(){
    document.body.classList.toggle('reduce-motion', !state.motion);
    $$('#motionToggle, #motionToggleSide').forEach(btn=>{
      btn.classList.toggle('off', !state.motion);
      btn.setAttribute('aria-pressed', String(state.motion));
      const label = btn.querySelector('.motion-label'); if(label) label.textContent = state.motion ? 'Motion On' : 'Motion Off';
    });
    localStorage.setItem('voiceid_motion', state.motion ? 'on':'off');
  }
  function toggleMotion(){ state.motion = !state.motion; applyMotion(); }

  function showLanding(){
    $('#landingPage').classList.remove('hidden');
    $('#appPage').classList.add('hidden');
    window.scrollTo({top:0, behavior: state.motion?'smooth':'auto'});
  }
  function showApp(page='overview'){
    $('#landingPage').classList.add('hidden');
    $('#appPage').classList.remove('hidden');
    goPage(page);
    window.scrollTo({top:0, behavior: state.motion?'smooth':'auto'});
  }
  function goPage(page){
    state.page = page;
    $$('.side-item').forEach(b=>b.classList.toggle('active', b.dataset.page===page));
    $$('.page').forEach(p=>p.classList.toggle('hidden', p.id !== 'page-'+page));
    const titles = {overview:'Overview',studio:'Detection Studio',multilingual:'Multilingual Detection',intel:'Audio Intelligence Lab',experiments:'Experiments & Results',architecture:'Architecture & Training',history:'Prediction History',about:'About VoiceID'};
    $('#topbarTitle').textContent = titles[page] || 'VoiceID';
    $('#sidebar').classList.remove('open');
    if(page==='history') loadHistory();
    if(page==='experiments') renderExperiments();
  }

  function initReveal(){
    const obs = new IntersectionObserver((entries)=>{
      entries.forEach(e=>{ if(e.isIntersecting){ e.target.classList.add('visible'); obs.unobserve(e.target);} });
    }, {threshold:0.12});
    $$('.reveal').forEach(el=>obs.observe(el));
  }

  function animateCounters(root=document){
    const els = $$('[data-count]', root);
    const obs = new IntersectionObserver((entries)=>{
      entries.forEach(e=>{
        if(!e.isIntersecting) return;
        const el = e.target; obs.unobserve(el);
        const target = parseFloat(el.dataset.count);
        const suffix = el.dataset.suffix || '';
        const decimals = String(el.dataset.count).includes('.') ? (String(el.dataset.count).split('.')[1].length) : 0;
        const dur = state.motion ? 1200 : 0;
        const start = performance.now();
        function tick(now){
          const t = dur===0 ? 1 : clamp((now-start)/dur,0,1);
          const ease = 1 - Math.pow(1-t,3);
          const val = target * ease;
          el.textContent = (decimals? val.toFixed(decimals): Math.round(val).toLocaleString()) + suffix;
          if(t<1) requestAnimationFrame(tick);
          else el.textContent = (decimals? target.toFixed(decimals): Math.round(target).toLocaleString()) + suffix;
        }
        requestAnimationFrame(tick);
      });
    }, {threshold:0.4});
    els.forEach(el=>obs.observe(el));
  }

  function initParticles(){
    const c = $('#bgParticles'); if(!c) return;
    const ctx = c.getContext('2d');
    let w,h,pts;
    function resize(){ w=c.width=window.innerWidth; h=c.height=window.innerHeight; }
    function make(){ pts = Array.from({length: Math.min(70, Math.floor(w*h/22000))}, ()=>({x:Math.random()*w,y:Math.random()*h,vx:(Math.random()-.5)*.35,vy:(Math.random()-.5)*.35,r:Math.random()*2+0.8})); }
    function draw(){
      ctx.clearRect(0,0,w,h);
      if(!state.motion){ return; }
      for(const p of pts){ p.x+=p.vx; p.y+=p.vy; if(p.x<0||p.x>w) p.vx*=-1; if(p.y<0||p.y>h) p.vy*=-1; }
      for(let i=0;i<pts.length;i++){
        for(let j=i+1;j<pts.length;j++){
          const dx=pts[i].x-pts[j].x, dy=pts[i].y-pts[j].y, d=Math.hypot(dx,dy);
          if(d<140){ ctx.strokeStyle=`rgba(96,165,250,${(1-d/140)*0.18})`; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(pts[i].x,pts[i].y); ctx.lineTo(pts[j].x,pts[j].y); ctx.stroke(); }
        }
      }
      for(const p of pts){ ctx.fillStyle='rgba(59,130,246,0.28)'; ctx.beginPath(); ctx.arc(p.x,p.y,p.r,0,Math.PI*2); ctx.fill(); }
      requestAnimationFrame(draw);
    }
    resize(); make(); draw();
    window.addEventListener('resize', ()=>{resize(); make();});
  }

  function initWaveBars(){
    const el = $('#waveBars'); if(!el) return;
    el.innerHTML='';
    const n = 72;
    for(let i=0;i<n;i++){
      const s=document.createElement('span');
      const h = 20 + Math.abs(Math.sin(i*0.22))*70 + (i%5)*4;
      s.style.height = h+'%';
      s.style.animationDelay = (i*0.03)+'s';
      s.style.animationDuration = (1.1 + (i%7)*0.08)+'s';
      s.style.opacity = 0.45 + (Math.abs(Math.sin(i*0.18))*0.55);
      el.appendChild(s);
    }
  }

  async function decodeToBuffer(file){
    const arr = await file.arrayBuffer();
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const buf = await ctx.decodeAudioData(arr.slice(0));
    const data = buf.getChannelData(0);
    const sr = buf.sampleRate;
    await ctx.close();
    return {data, sr, duration: buf.duration};
  }
  function drawWave(canvas, data, opts={}){
    if(!canvas) return;
    const dpr = window.devicePixelRatio||1;
    const w = canvas.clientWidth || 600;
    const h = opts.height || canvas.height || 160;
    canvas.width = Math.floor(w*dpr); canvas.height = Math.floor(h*dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr,dpr); ctx.clearRect(0,0,w,h);
    ctx.fillStyle = '#F8FBFF'; ctx.fillRect(0,0,w,h);
    ctx.strokeStyle = '#EAF1F8'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(0,h/2); ctx.lineTo(w,h/2); ctx.stroke();
    if(!data || data.length===0){ return; }
    const n = Math.min(w, data.length);
    const step = data.length / n;
    const mid = h/2;
    ctx.fillStyle = opts.color || '#3B82F6';
    for(let i=0;i<n;i++){
      const start = Math.floor(i*step);
      const end = Math.floor((i+1)*step) || start+1;
      let min=1,max=-1;
      for(let j=start;j<end && j<data.length;j++){ const v=data[j]; if(v<min) min=v; if(v>max) max=v; }
      const y1 = mid - max*(mid-8);
      const y2 = mid - min*(mid-8);
      const bh = Math.max(1, y2-y1);
      ctx.globalAlpha = 0.85;
      ctx.fillRect(i, y1, 1, bh);
    }
    ctx.globalAlpha = 1;
    if(opts.progress!=null){
      const x = clamp(opts.progress,0,1)*w;
      ctx.fillStyle='rgba(37,99,235,0.08)'; ctx.fillRect(0,0,x,h);
      ctx.strokeStyle='#0F172A'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,h); ctx.stroke();
    }
    if(opts.segments && opts.duration){
      for(const seg of opts.segments){
        const x1 = (seg.start/opts.duration)*w;
        const x2 = (seg.end/opts.duration)*w;
        ctx.fillStyle = (colorFor(seg.prediction||seg.label) + '22');
        ctx.fillRect(x1,0,Math.max(1,x2-x1),h);
      }
    }
  }

  function attachAudioPlayer({audio, playBtn, seek, timeLabel, canvas, getData, getSegments, getDuration}){
    function update(){
      const dur = audio.duration || getDuration?.() || 0;
      const cur = audio.currentTime || 0;
      if(seek){ seek.value = dur? (cur/dur)*100 : 0; }
      if(timeLabel) timeLabel.textContent = `${fmtSec(cur)} / ${fmtSec(dur)}`;
      if(canvas && getData) drawWave(canvas, getData(), {progress: dur?cur/dur:0, segments:getSegments?.(), duration:dur});
      if(playBtn) playBtn.textContent = audio.paused ? '? Play' : '? Pause';
    }
    audio.addEventListener('timeupdate', update);
    audio.addEventListener('loadedmetadata', update);
    audio.addEventListener('play', update);
    audio.addEventListener('pause', update);
    audio.addEventListener('ended', update);
    playBtn?.addEventListener('click', async ()=>{ try{ if(audio.paused) await audio.play(); else audio.pause(); }catch(e){} });
    seek?.addEventListener('input', ()=>{ const dur=audio.duration||0; if(dur) audio.currentTime = (seek.value/100)*dur; });
    return update;
  }

  function setAudioFile(kind, file){
    const s = state[kind];
    if(s.url) URL.revokeObjectURL(s.url);
    s.file = file; s.url = URL.createObjectURL(file); s.buffer=null; s.sr=null; s.result=null;
    const audio = kind==='studio'? $('#studioAudio') : $('#multiAudio');
    audio.src = s.url;
    const nameEl = kind==='studio'? $('#studioFileName') : $('#multiFileName');
    nameEl.textContent = `${file.name} (${(file.size/1024).toFixed(1)} KB)`;
    if(kind==='studio'){ $('#metaSize').textContent = `Size: ${(file.size/1024).toFixed(1)} KB`; $('#studioWaveEmpty').style.display='flex'; }
    decodeToBuffer(file).then(({data,sr,duration})=>{
      s.buffer = data; s.sr = sr;
      if(kind==='studio'){
        $('#metaDur').textContent = `Duration: ${duration.toFixed(2)} s`;
        $('#metaSr').textContent = `Sample rate: ${sr} Hz`;
        $('#studioWaveEmpty').style.display='none';
        drawWave($('#studioWave'), data);
      } else {
        drawWave($('#multiWave'), data);
      }
    }).catch(()=>{
      if(kind==='studio'){ $('#metaDur').textContent = 'Duration: (see after analysis)'; $('#metaSr').textContent = 'Sample rate: ?'; }
    });
  }

  function wireDrop(zone, input, kind){
    zone.addEventListener('click', (e)=>{ if(e.target.closest('button')||e.target.closest('input')) return; input.click(); });
    zone.addEventListener('dragover', e=>{ e.preventDefault(); zone.classList.add('drag'); });
    zone.addEventListener('dragleave', ()=>zone.classList.remove('drag'));
    zone.addEventListener('drop', e=>{ e.preventDefault(); zone.classList.remove('drag'); const f=e.dataTransfer.files?.[0]; if(f) setAudioFile(kind,f); });
    input.addEventListener('change', ()=>{ const f=input.files?.[0]; if(f) setAudioFile(kind,f); });
  }

  function wireMic({btn, stopBtn, status, timeEl, kind}){
    let rec=null, chunks=[], timer=null, start=0;
    btn.addEventListener('click', async ()=>{
      if(rec){ return; }
      try{
        const stream = await navigator.mediaDevices.getUserMedia({audio:true});
        chunks=[]; rec = new MediaRecorder(stream);
        rec.ondataavailable = e=>{ if(e.data.size) chunks.push(e.data); };
        rec.onstop = ()=>{
          clearInterval(timer); status.classList.add('hidden');
          stream.getTracks().forEach(t=>t.stop());
          const blob = new Blob(chunks, {type: rec.mimeType || 'audio/webm'});
          const file = new File([blob], `recording_${Date.now()}.webm`, {type: blob.type});
          setAudioFile(kind, file);
          rec=null;
        };
        rec.start(); start=Date.now();
        status.classList.remove('hidden');
        timer = setInterval(()=>{ const s=Math.floor((Date.now()-start)/1000); timeEl.textContent = `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`; }, 250);
      }catch(e){ alert('Microphone access failed: '+e.message); }
    });
    stopBtn.addEventListener('click', ()=>{ if(rec && rec.state!=='inactive') rec.stop(); });
  }

  async function apiGet(path){ const r=await fetch(path); const j=await r.json(); if(!j.ok) throw new Error(j.error||'Request failed'); return j; }
  async function apiPost(path, form){ const r=await fetch(path,{method:'POST',body:form}); const j=await r.json(); if(!j.ok) throw new Error(j.error||'Request failed'); return j; }
  async function apiDelete(path){ const r=await fetch(path,{method:'DELETE'}); const j=await r.json(); if(!j.ok) throw new Error(j.error||'Request failed'); return j; }

  async function loadModelInfo(){
    try{
      const m = await apiGet('/api/model-info');
      state.model = m;
      $('#ovCkpt').textContent = (m.checkpoint || '?').split('/').slice(-2).join('/');
      $('#ovLangList').textContent = (m.langs||[]).join(', ');
      $('#modelStatusSub').textContent = `${m.name || 'v6 ECAPA-TDNN'} ? ${(m.langs||[]).length} languages`;
    }catch(e){ console.warn(e); }
  }
  async function loadMetrics(){
    try{
      const m = await apiGet('/api/metrics');
      state.metrics = m;
      const s = m.single || {};
      if(s.accuracy!=null) $('#ovAcc').textContent = (s.accuracy*100).toFixed(2)+'%';
      if(s.macro_f1!=null) $('#ovF1').textContent = (s.macro_f1*100).toFixed(2)+'%';
      if(s.total!=null) $('#ovN').textContent = Number(s.total).toLocaleString();
      renderExperiments();
    }catch(e){ console.warn(e); }
  }

  async function runStudio(){
    const f = state.studio.file;
    const err = $('#studioError'); err.classList.add('hidden'); err.textContent='';
    if(!f){ err.textContent='Please upload or record an audio file first.'; err.classList.remove('hidden'); return; }
    const btn = $('#studioAnalyzeBtn');
    btn.disabled=true; btn.innerHTML='<span class="spinner"></span> Analyzing...';
    $('#studioStatusPill').className='pill pill-amber'; $('#studioStatusPill').textContent='Processing';
    try{
      const form = new FormData();
      form.append('audio', f, f.name);
      form.append('adaptive', $('#studioAdaptive').checked ? 'true':'false');
      form.append('threshold', $('#studioThr').value);
      form.append('margin', $('#studioMargin').value);
      const res = await apiPost('/api/predict', form);
      state.studio.result = res;
      renderStudioResult(res);
      $('#studioStatusPill').className='pill pill-green'; $('#studioStatusPill').textContent='Complete';
      loadHistory();
    }catch(e){
      err.textContent = 'Inference failed: ' + e.message; err.classList.remove('hidden');
      $('#studioStatusPill').className='pill pill-red'; $('#studioStatusPill').textContent='Error';
    }finally{
      btn.disabled=false; btn.innerHTML='<span class="btn-label">Analyze Audio</span>';
    }
  }

  function renderStudioResult(res){
    $('#studioResultEmpty').classList.add('hidden');
    $('#studioResult').classList.remove('hidden');
    const pred = res.prediction || 'Unknown';
    $('#predName').textContent = pred;
    $('#predNative').textContent = LANG_NATIVE[pred] || (pred==='Ambiguous/Unknown'?'Uncertain':'');
    $('#predMeta').textContent = res.ambiguous ? `Low confidence / ambiguous (${res.reason||'review'})` : `Top prediction from v6 scratch model`;
    const conf = (res.confidence||0);
    $('#confRingVal').textContent = Math.round(conf*100)+'%';
    const circ = 2*Math.PI*52;
    $('#confRing').style.strokeDashoffset = String(circ * (1-clamp(conf,0,1)));
    const probs = res.probs || {};
    const langs = Object.keys(probs);
    const rows = langs.map(l=>({l, p: probs[l]})).sort((a,b)=>b.p-a.p);
    $('#probBars').innerHTML = rows.map(r=>`
      <div class="prob-row">
        <div class="prob-name">${esc(r.l)} <span style="color:#94A3B8;font-weight:500">${esc(LANG_NATIVE[r.l]||'')}</span></div>
        <div class="prob-track"><div class="prob-fill" style="width:${(r.p*100).toFixed(2)}%;background:linear-gradient(90deg,${colorFor(r.l)},${colorFor(r.l)}CC)"></div></div>
        <div class="prob-val">${(r.p*100).toFixed(1)}%</div>
      </div>`).join('');
    $('#diagInfer').textContent = (res.inference_sec!=null? res.inference_sec.toFixed(2)+'s':'?');
    const q = res.quality||{};
    $('#diagQuality').textContent = q.quality_label || '?';
    $('#diagSnr').textContent = `${(q.rms??0).toFixed(4)} / ${(q.snr_est_db??0).toFixed(1)} dB`;
    $('#diagPrep').textContent = (res.params?.adaptive ? 'Adaptive (trim/normalize)' : 'Standard (16kHz mono, CMVN)');
    const note = $('#predNote');
    if(res.ambiguous || pred==='Ambiguous/Unknown' || pred==='Silence/Noise' || pred==='Insufficient Speech'){
      note.classList.remove('hidden');
      note.textContent = `Uncertain result: ${res.reason||'low confidence or insufficient evidence'}. The model avoids forcing a wrong language label.`;
    } else { note.classList.add('hidden'); }
    if(res.waveform && res.waveform.length){
      state.studio.buffer = Float32Array.from(res.waveform);
      state.studio.sr = res.waveform_sr || 16000;
      $('#studioWaveEmpty').style.display='none';
      drawWave($('#studioWave'), state.studio.buffer);
    }
  }

  async function runMulti(){
    const f = state.multi.file;
    const err = $('#multiError'); err.classList.add('hidden'); err.textContent='';
    if(!f){ err.textContent='Please upload or record an audio file first.'; err.classList.remove('hidden'); return; }
    const btn = $('#multiAnalyzeBtn');
    btn.disabled=true; btn.innerHTML='<span class="spinner"></span> Analyzing...';
    try{
      const form = new FormData();
      form.append('audio', f, f.name);
      form.append('mode', $('#multiMode').value);
      form.append('window_sec', $('#multiWin').value);
      form.append('hop_sec', $('#multiHop').value);
      form.append('threshold', $('#multiThr').value);
      form.append('margin', $('#multiMargin').value);
      form.append('adaptive', $('#multiAdaptive').checked ? 'true':'false');
      const res = await apiPost('/api/multilingual', form);
      state.multi.result = res;
      renderMultiResult(res);
      loadHistory();
    }catch(e){
      err.textContent = 'Multilingual detection failed: ' + e.message; err.classList.remove('hidden');
    }finally{
      btn.disabled=false; btn.innerHTML='Analyze Multilingual Audio';
    }
  }

  function renderMultiResult(res){
    $('#multiResult').classList.remove('hidden');
    const sum = res.summary || {};
    $('#multiStatus').textContent = sum.status || '?';
    const langs = sum.detected_languages || [];
    $('#multiLangs').textContent = langs.length ? langs.join(', ') : 'None';
    $('#multiSpeech').textContent = (sum.total_speech_sec!=null ? Number(sum.total_speech_sec).toFixed(2)+'s' : '?');
    $('#multiInfer').textContent = `${res.mode==='vad_region'?'VAD':'Fixed'} / ${(res.inference_sec||0).toFixed(2)}s`;

    if(res.waveform && res.waveform.length){
      state.multi.buffer = Float32Array.from(res.waveform);
      drawWave($('#multiWave'), state.multi.buffer, {segments: res.segments||[], duration: res.duration_sec});
    }

    const tl = $('#multiTimeline'); tl.innerHTML='';
    const dur = res.duration_sec || 0.001;
    (res.segments||[]).forEach(seg=>{
      const d = document.createElement('div');
      d.className='timeline-seg';
      d.style.left = (seg.start/dur*100)+'%';
      d.style.width = Math.max(0.5, (seg.end-seg.start)/dur*100)+'%';
      d.style.background = colorFor(seg.prediction);
      d.title = `${seg.prediction} ${seg.start.toFixed(2)}-${seg.end.toFixed(2)}s`;
      d.textContent = (seg.end-seg.start) > dur*0.08 ? seg.prediction : '';
      d.addEventListener('click', ()=>{
        const a=$('#multiAudio'); if(a && a.duration){ a.currentTime = seg.start; a.play().catch(()=>{}); }
      });
      tl.appendChild(d);
    });
    const cursor = document.createElement('div'); cursor.className='timeline-cursor'; cursor.id='multiCursor'; cursor.style.left='0%';
    tl.appendChild(cursor);

    const uniq = [...new Set((res.segments||[]).map(s=>s.prediction))];
    $('#multiLegend').innerHTML = uniq.map(l=>`<span class="legend-item"><span class="legend-swatch" style="background:${colorFor(l)}"></span>${esc(l)}</span>`).join('');

    renderDonut($('#multiDonut'), $('#multiDonutLegend'), sum.distribution_sec || {});

    $('#multiSegBody').innerHTML = (res.segments||[]).map((seg,i)=>`
      <tr>
        <td>${Number(seg.start).toFixed(2)}s</td>
        <td>${Number(seg.end).toFixed(2)}s</td>
        <td>${Number(seg.duration ?? (seg.end-seg.start)).toFixed(2)}s</td>
        <td><span class="badge-lang"><span class="badge-dot" style="background:${colorFor(seg.prediction)}"></span>${esc(seg.prediction)}</span></td>
        <td>${seg.confidence_mean!=null ? (seg.confidence_mean*100).toFixed(1)+'%' : (seg.confidence!=null ? (seg.confidence*100).toFixed(1)+'%' : '?')}</td>
        <td><button class="btn-icon" data-segplay="${i}" title="Play segment">?</button></td>
      </tr>`).join('');
    $$('#multiSegBody [data-segplay]').forEach(btn=>{
      btn.addEventListener('click', ()=>{
        const seg = (res.segments||[])[Number(btn.dataset.segplay)];
        if(!seg) return;
        const a=$('#multiAudio'); if(a && a.duration){ a.currentTime = seg.start; a.play().catch(()=>{}); }
      });
    });

    $('#multiWinBody').innerHTML = (res.windows||[]).map(w=>`
      <tr><td>${Number(w.start).toFixed(2)}s</td><td>${Number(w.end).toFixed(2)}s</td><td>${esc(w.prediction)}</td><td>${w.confidence!=null?(w.confidence*100).toFixed(1)+'%':'?'}</td><td>${w.ambiguous?'Yes':'No'}</td></tr>`).join('') || '<tr><td colspan="5" style="color:#94A3B8">No window/region rows.</td></tr>';

    $('#multiDebug').textContent = JSON.stringify({
      mode_param_used: $('#multiMode').value,
      mode_backend: res.mode,
      params: res.params,
      model: res.model,
      summary: res.summary,
      detected_speech_regions: (res.windows||[]).map(w=>({start:w.start,end:w.end,pred:w.prediction,conf:w.confidence,amb:w.ambiguous}))
    }, null, 2);
  }

  function renderDonut(svg, legend, dist){
    const entries = Object.entries(dist||{}).filter(([k,v])=>v>0);
    const total = entries.reduce((a,[,v])=>a+v,0) || 1;
    const cx=110, cy=110, r=84, sw=28;
    let offset=0;
    svg.innerHTML = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#EDF4FB" stroke-width="${sw}" />`;
    const circ = 2*Math.PI*r;
    entries.forEach(([lang,val])=>{
      const frac = val/total;
      const dash = frac*circ;
      const gap = circ-dash;
      const c = document.createElementNS('http://www.w3.org/2000/svg','circle');
      c.setAttribute('cx',cx); c.setAttribute('cy',cy); c.setAttribute('r',r);
      c.setAttribute('fill','none'); c.setAttribute('stroke',colorFor(lang)); c.setAttribute('stroke-width',sw);
      c.setAttribute('stroke-dasharray',`${dash} ${gap}`);
      c.setAttribute('stroke-dashoffset', String(-offset*circ));
      c.setAttribute('transform',`rotate(-90 ${cx} ${cy})`);
      svg.appendChild(c);
      offset += frac;
    });
    svg.innerHTML += `<text x="${cx}" y="${cy-2}" text-anchor="middle" font-size="20" font-weight="800" fill="#0F172A">${entries.length}</text><text x="${cx}" y="${cy+18}" text-anchor="middle" font-size="11" fill="#64748B" font-weight="600">LANGUAGES</text>`;
    legend.innerHTML = entries.map(([lang,val])=>{
      const pct = (val/total*100).toFixed(1);
      return `<div class="donut-row"><span class="legend-swatch" style="background:${colorFor(lang)}"></span><span>${esc(lang)}</span><span class="donut-val">${val.toFixed(2)}s (${pct}%)</span></div>`;
    }).join('') || '<div class="empty-state small">No speech segments.</div>';
  }

  async function loadHistory(){
    try{
      const r = await apiGet('/api/history');
      state.history = r.items || [];
      renderHistory();
      renderRecent();
    }catch(e){ console.warn(e); }
  }
  function renderRecent(){
    const el = $('#ovRecent');
    const items = (state.history||[]).slice(0,5);
    if(!items.length){ el.innerHTML = '<div class="empty-state small"><div class="empty-icon">???</div><div>No analyses yet. Run a prediction to see history here.</div></div>'; return; }
    el.innerHTML = items.map(it=>{
      const conf = it.confidence!=null ? (it.confidence*100).toFixed(1)+'%' : 'Not Available';
      return `<div class="recent-item">
        <div><div class="recent-name">${esc(it.prediction||'?')}</div><div class="recent-meta">${esc(it.file||'')} ? ${esc(it.time||'')}</div></div>
        <span class="pill ${it.ambiguous?'pill-amber':'pill-blue'}">${conf}</span>
      </div>`;
    }).join('');
  }
  function renderHistory(){
    const q = ($('#historySearch').value||'').toLowerCase();
    const lang = $('#historyLang').value;
    const type = $('#historyType').value;
    let items = state.history||[];
    if(q) items = items.filter(it => (it.file||'').toLowerCase().includes(q) || (it.prediction||'').toLowerCase().includes(q));
    if(lang) items = items.filter(it => (it.prediction||'').includes(lang) || (it.detected_languages||[]).includes(lang));
    if(type) items = items.filter(it => it.type===type);
    $('#historyEmpty').style.display = items.length? 'none':'block';
    $('#historyBody').innerHTML = items.map(it=>{
      const conf = it.confidence!=null ? (it.confidence*100).toFixed(1)+'%' : 'Not Available';
      const detLangs = (it.detected_languages && it.detected_languages.length) ? it.detected_languages : (it.prediction ? it.prediction.split(',').map(s=>s.trim()).filter(Boolean) : []);
      const badges = detLangs.length ? detLangs.map(l=>`<span class="badge-lang" style="margin:2px 4px 2px 0"><span class="badge-dot" style="background:${colorFor(l)}"></span>${esc(l)}</span>`).join('') : `<span class="badge-lang"><span class="badge-dot" style="background:${colorFor(it.prediction||'Unknown')}"></span>${esc(it.prediction||'?')}</span>`;
      const confTitle = it.confidence_note ? ` title="${esc(it.confidence_note)}"` : '';
      return `<tr>
        <td>${esc(it.time||'')}</td>
        <td style="max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(it.file||'')}">${esc(it.file||'')}</td>
        <td>${esc(it.type||'')}</td>
        <td>${badges}</td>
        <td${confTitle}>${conf}${it.confidence_note?'<div style="font-size:10px;color:#94A3B8">weighted seg. mean</div>':''}</td>
        <td>${it.duration_sec!=null?Number(it.duration_sec).toFixed(2)+'s':'?'}</td>
        <td style="white-space:nowrap"><button class="btn btn-ghost btn-sm" data-viewhist="${esc(it.id)}">View</button> <button class="btn-icon" data-delhist="${esc(it.id)}" title="Delete">?</button></td>
      </tr>`;
    }).join('');
    $$('#historyBody [data-delhist]').forEach(btn=>btn.addEventListener('click', async ()=>{
      if(!confirm('Delete this record?')) return;
      await apiDelete('/api/history/'+btn.dataset.delhist); loadHistory();
    }));
    $$('#historyBody [data-viewhist]').forEach(btn=>btn.addEventListener('click', ()=>{
      const it = (state.history||[]).find(x=>x.id===btn.dataset.viewhist);
      if(!it) return;
      showHistoryDetail(it);
    }));
    const sel = $('#historyLang');
    const cur = sel.value;
    const langs = ['Kannada','Hindi','Tamil','Telugu','Marathi','English'];
    sel.innerHTML = '<option value="">All languages</option>' + langs.map(l=>`<option value="${l}" ${cur===l?'selected':''}>${l}</option>`).join('');
  }

  function showHistoryDetail(it){
    let modal = document.getElementById('historyModal');
    if(!modal){
      modal=document.createElement('div'); modal.id='historyModal';
      modal.style.cssText='position:fixed;inset:0;background:rgba(15,23,42,.35);display:flex;align-items:center;justify-content:center;z-index:200;padding:20px';
      modal.innerHTML='<div style="background:#fff;border-radius:18px;max-width:900px;width:100%;max-height:85vh;overflow:auto;padding:24px;border:1px solid #DCE7F2;box-shadow:0 20px 60px rgba(0,0,0,.15)"><div style="display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:16px"><h3 style="margin:0;font-size:22px">Prediction Details</h3><button id="historyModalClose" class="btn btn-ghost btn-sm">Close</button></div><pre id="historyModalBody" style="white-space:pre-wrap;word-break:break-word;font-size:12px;line-height:1.7;background:#F8FAFC;padding:16px;border-radius:12px;border:1px solid #EDF2F7"></pre></div>';
      document.body.appendChild(modal);
      modal.addEventListener('click',(e)=>{ if(e.target===modal) modal.remove(); });
      modal.querySelector('#historyModalClose').addEventListener('click',()=>modal.remove());
    }
    modal.style.display='flex';
    modal.querySelector('#historyModalBody').textContent = JSON.stringify(it, null, 2);
  }

  function barChart(el, items, opts={}){
    el.innerHTML = items.map(it=>{
      const missing = (it.value === null || it.value === undefined || Number.isNaN(it.value));
      const pct = missing ? 0 : clamp(it.value*100,0,100);
      const suffix = it.suffix ?? (missing ? 'Not Available' : (pct.toFixed(1)+'%'));
      return `<div class="bar-row">
        <div class="bar-label">${esc(it.label)}</div>
        <div class="bar-track"><div class="bar-fill ${it.alt?'alt':''}" style="width:${pct}%;${it.color?`background:${it.color}`:''};${missing?'opacity:.25':''}"></div></div>
        <div class="bar-val">${suffix}</div>
      </div>`;
    }).join('');
  }

  function renderExperiments(){
    const m = state.metrics; if(!m) return;
    const s = m.single || {};
    if(s.accuracy!=null) $('#exAcc').textContent = (s.accuracy*100).toFixed(2)+'%';
    if(s.macro_f1!=null) $('#exF1').textContent = (s.macro_f1*100).toFixed(2)+'%';
    if(s.macro_precision!=null) $('#exP').textContent = (s.macro_precision*100).toFixed(2)+'%';
    if(s.macro_recall!=null) $('#exR').textContent = (s.macro_recall*100).toFixed(2)+'%';

    const comp = (m.comparison||[]).map(x=>({label:x.model, value:x.accuracy, suffix:(x.accuracy*100).toFixed(2)+'%'}));
    barChart($('#exCompare'), comp);

    const per = m.per_language || s.per_language || {};
    const langs = ['Kannada','Hindi','Tamil','Telugu','Marathi','English'];
    barChart($('#exRecall'), langs.map(l=>({label:`${l} (${LANG_NATIVE[l]||''})`, value:(per[l]?.recall ?? 0), color:`linear-gradient(90deg,${colorFor(l)},${colorFor(l)}CC)`})));

    renderCM(m.confusion_matrix || s.confusion_matrix, langs);

    const noise = m.noise || {};
    const bySnr = noise.by_snr || {};
    const snrItems = Object.keys(bySnr).sort((a,b)=>Number(a)-Number(b)).map(k=>({label: `${Number(k).toFixed(0)} dB`, value: bySnr[k]}));
    if(noise.clean_accuracy!=null) snrItems.unshift({label:'Clean', value: noise.clean_accuracy});
    barChart($('#exNoise'), snrItems.length? snrItems : [{label:'No data', value:null, suffix:'Not Available'}]);

    const short = m.short || {};
    let shortItems = [];
    if (Array.isArray(short.by_duration)) {
      shortItems = short.by_duration.map(r=>({
        label: `${Number(r.duration_sec)} sec`,
        value: r.macro_f1,
        suffix: (r.macro_f1!=null ? (r.macro_f1*100).toFixed(1)+'%' : 'Not Available')
      }));
    } else if (short.by_duration && typeof short.by_duration === 'object') {
      shortItems = Object.keys(short.by_duration).sort((a,b)=>parseFloat(a)-parseFloat(b)).map(k=>{
        const v = short.by_duration[k];
        const mf1 = (v && typeof v==='object') ? v.macro_f1 : v;
        return {label: `${parseFloat(k)} sec`, value: mf1, suffix: (mf1!=null ? (mf1*100).toFixed(1)+'%' : 'Not Available')};
      });
    }
    barChart($('#exShort'), shortItems.length? shortItems : [{label:'No data', value:null, suffix:'Not Available'}]);

    const multi = m.multilingual_fixed || m.multilingual || {};
    const multiOld = m.multilingual_old || null;
    const pk = multi.per_kind || {};
    const multiItems = [
      {label:'Exact-set overall (fixed-window)', value: multi.exact_set ?? null},
      {label:'Segment accuracy (fixed-window)', value: multi.segment_acc ?? null},
      {label:'Pair exact-set', value: pk.pair?.exact_set ?? null},
      {label:'Triple exact-set', value: pk.triple?.exact_set ?? null},
      {label:'Single-control exact', value: pk.single?.exact_set ?? null},
      {label:'False multilingual (single controls)', value: multi.false_detect_rate ?? null},
    ];
    barChart($('#exMulti'), multiItems);
    const exMulti = $('#exMulti');
    let note = exMulti.parentElement.querySelector('.multi-note');
    if(!note){ note = document.createElement('div'); note.className='multi-note'; note.style.cssText='margin-top:12px;font-size:12px;color:#64748B;line-height:1.7'; exMulti.parentElement.appendChild(note); }
    const v8 = m.v8_synth_eval || {};
    note.innerHTML = `Protocol: ${esc(multi.protocol||'fixed-window eval')} (n=${esc(multi.n_clips ?? '?')}). `
      + (multiOld ? `Earlier eval: exact ${((multiOld.exact_set||0)*100).toFixed(1)}%, seg ${((multiOld.segment_acc||0)*100).toFixed(1)}%. ` : '')
      + (v8.exact_set!=null ? `v8 synth (separate): exact ${(v8.exact_set*100).toFixed(1)}%, seg ${(v8.seg_acc*100).toFixed(1)}%. ` : '')
      + `VAD mode was validated on 4 pause-separated demo clips (qualitative) ? not a general benchmark.`;

    renderCurves(m.history || m.curves);
  }

  function renderCM(cm, langs){
    const el = $('#exCm');
    if(!cm || !cm.length){ el.innerHTML='<div class="empty-state small">Confusion matrix not available.</div>'; return; }
    let html = '<table class="cm-table"><thead><tr><th></th>' + langs.map(l=>`<th>${esc(l.slice(0,3))}</th>`).join('') + '</tr></thead><tbody>';
    cm.forEach((row,i)=>{
      const sum = row.reduce((a,b)=>a+b,0) || 1;
      html += `<tr><td class="cm-name">${esc(langs[i]||'')}</td>`;
      row.forEach((v,j)=>{
        const pct = v/sum;
        const bg = i===j ? `rgba(37,99,235,${0.12 + pct*0.75})` : `rgba(239,68,68,${pct*0.55})`;
        const fg = (i===j && pct>0.55) ? '#fff' : '#334155';
        html += `<td style="background:${bg};color:${fg}">${v}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table>';
    el.innerHTML = html;
  }

  function renderCurves(hist){
    const el = $('#exCurves');
    if(!hist) { el.innerHTML='<div class="empty-state small">Training history file not found for this run. (Metrics above are from saved evaluation artifacts.)</div>'; return; }
    if(Array.isArray(hist) && hist.length){
      const wanted = [
        {k:'train_loss', label:'Train loss', color:'#2563EB'},
        {k:'val_loss', label:'Val loss', color:'#EF4444'},
        {k:'train_accuracy', label:'Train acc', color:'#0EA5E9'},
        {k:'val_accuracy', label:'Val acc', color:'#10B981'},
        {k:'val_macro_f1', label:'Val macro-F1', color:'#F59E0B'},
      ];
      const series = wanted.filter(s=>hist.some(r=>r[s.k]!=null));
      if(!series.length){ el.innerHTML='<div class="empty-state small">History format not chartable.</div>'; return; }
      const W=920,H=340,pad={l:58,r:24,t:20,b:44};
      const xs = hist.map((r,i)=>Number(r.epoch ?? i+1));
      let ymin=Infinity,ymax=-Infinity;
      series.forEach(s=>hist.forEach(r=>{ const v=r[s.k]; if(v!=null && !Number.isNaN(Number(v))){ const n=Number(v); ymin=Math.min(ymin,n); ymax=Math.max(ymax,n); }}));
      if(!isFinite(ymin)||!isFinite(ymax)){ el.innerHTML='<div class="empty-state small">History values not chartable.</div>'; return; }
      if(ymin===ymax){ymax=ymin+1;}
      const padY=(ymax-ymin)*0.08; ymin-=padY; ymax+=padY;
      const x0=Math.min(...xs), x1=Math.max(...xs)||x0+1;
      const sx=x=>pad.l+(x-x0)/(x1-x0||1)*(W-pad.l-pad.r);
      const sy=y=>H-pad.b-(y-ymin)/(ymax-ymin||1)*(H-pad.t-pad.b);
      let svg=`<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block" role="img" aria-label="Training curves">`;
      svg+=`<rect x="0" y="0" width="${W}" height="${H}" fill="#FBFDFF" rx="12"/>`;
      for(let g=0;g<=4;g++){ const y=pad.t+g*(H-pad.t-pad.b)/4; const val=(ymax - g*(ymax-ymin)/4); svg+=`<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${(W-pad.r).toFixed(1)}" y2="${y.toFixed(1)}" stroke="#EDF2F7"/>`; svg+=`<text x="${pad.l-8}" y="${(y+4).toFixed(1)}" text-anchor="end" font-size="10" fill="#94A3B8">${val.toFixed(2)}</text>`; }
      const tickEvery = Math.max(1, Math.ceil(xs.length/10));
      xs.forEach((x,i)=>{ if(i%tickEvery!==0 && i!==xs.length-1) return; const px=sx(x); svg+=`<line x1="${px.toFixed(1)}" y1="${pad.t}" x2="${px.toFixed(1)}" y2="${(H-pad.b).toFixed(1)}" stroke="#F5F8FC"/>`; svg+=`<text x="${px.toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="10" fill="#94A3B8">${x}</text>`; });
      svg+=`<text x="${(W/2).toFixed(0)}" y="${H-2}" text-anchor="middle" font-size="10" fill="#94A3B8">Epoch</text>`;
      series.forEach((sDef)=>{
        const pts = hist.filter(r=>r[sDef.k]!=null && !Number.isNaN(Number(r[sDef.k]))).map(r=>({x:Number(r.epoch??0), y:Number(r[sDef.k])}));
        const poly = pts.map(p=>`${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
        svg+=`<polyline fill="none" stroke="${sDef.color}" stroke-width="2.5" points="${poly}"/>`;
        pts.forEach(p=>{ svg+=`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.8" fill="${sDef.color}"><title>${esc(sDef.label)} ? epoch ${p.x}: ${p.y.toFixed(4)}</title></circle>`; });
      });
      series.forEach((sDef,i)=>{ const lx=pad.l + i*150; const ly=14; svg+=`<rect x="${lx}" y="${ly-8}" width="14" height="3" rx="2" fill="${sDef.color}"/>`; svg+=`<text x="${lx+20}" y="${ly-2}" font-size="11" fill="#475569" font-weight="700">${esc(sDef.label)}</text>`; });
      svg+='</svg>';
      const meta = (state.metrics && state.metrics.training_meta) || {};
      const best = meta.best_val_macro_f1!=null ? `Best val macro-F1: ${Number(meta.best_val_macro_f1).toFixed(4)} (from saved v6 history).` : 'Source: v6 saved history.json.';
      el.innerHTML = `<div style="font-size:12px;color:#64748B;margin-bottom:10px">${best} Hover points for epoch values.</div>` + svg;
      return;
    }
    el.innerHTML='<div class="empty-state small">Training history not available as chartable data.</div>';
  }

  async function runIntel(){
    const f = state.intel.file;
    const err = $('#intelError'); err.classList.add('hidden');
    if(!f){ err.textContent='Please select an audio file.'; err.classList.remove('hidden'); return; }
    const btn = $('#intelAnalyzeBtn'); btn.disabled=true; btn.innerHTML='<span class="spinner"></span> Analyzing...';
    try{
      const form = new FormData(); form.append('audio', f, f.name); form.append('adaptive','true');
      const res = await apiPost('/api/audio-intel', form);
      state.intel.result = res;
      $('#intelResult').classList.remove('hidden');
      $('#intelDur').textContent = fmtSec2(res.duration_sec);
      const active = res.vad_mask ? (res.vad_mask.filter(v=>v>0.5).length / res.vad_mask.length * 100) : null;
      $('#intelSpeech').textContent = active!=null ? active.toFixed(1)+'%' : 'N/A';
      $('#intelSnrB').textContent = res.quality_before?.snr_est_db!=null ? res.quality_before.snr_est_db.toFixed(1)+' dB' : 'N/A';
      $('#intelSnrA').textContent = res.quality_after?.snr_est_db!=null ? res.quality_after.snr_est_db.toFixed(1)+' dB' : 'N/A';
      if(res.waveform_original) drawWave($('#intelWaveOrig'), Float32Array.from(res.waveform_original), {color:'#2563EB'});
      if(res.waveform_processed) drawWave($('#intelWaveProc'), Float32Array.from(res.waveform_processed), {color:'#06B6D4'});
      drawSpec($('#intelSpec'), res.spectrogram);
      drawVad($('#intelVad'), res.vad_mask, res.rms_frames);
    }catch(e){ err.textContent='Analysis failed: '+e.message; err.classList.remove('hidden'); }
    finally{ btn.disabled=false; btn.innerHTML='Analyze Audio'; }
  }
  function drawSpec(canvas, spec){
    if(!canvas||!spec||!spec.data) return;
    const ctx = canvas.getContext('2d');
    const dpr=window.devicePixelRatio||1; const w=canvas.clientWidth||800; const h=260;
    canvas.width=Math.floor(w*dpr); canvas.height=Math.floor(h*dpr); ctx.scale(dpr,dpr);
    ctx.fillStyle='#0F172A'; ctx.fillRect(0,0,w,h);
    const data = spec.data; const mels=data.length; const frames=data[0]?.length||0;
    if(!mels||!frames) return;
    let mn=Infinity,mx=-Infinity; for(const row of data) for(const v of row){ if(v<mn) mn=v; if(v>mx) mx=v; }
    const rng=(mx-mn)||1;
    const cellW=w/frames, cellH=h/mels;
    for(let m=0;m<mels;m++){
      for(let t=0;t<frames;t++){
        const v=(data[m][t]-mn)/rng;
        const r=Math.floor(15 + v*220);
        const g=Math.floor(20 + v*200);
        const b=Math.floor(80 + (1-v)*140);
        ctx.fillStyle=`rgb(${r},${g},${Math.min(255,b)})`;
        ctx.fillRect(t*cellW, h-(m+1)*cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
    ctx.fillStyle='rgba(255,255,255,0.8)'; ctx.font='11px Inter'; ctx.fillText('80 mel bins (log-mel)', 10, 16);
  }
  function drawVad(canvas, mask, rms){
    if(!canvas||!mask) return;
    const ctx=canvas.getContext('2d'); const dpr=window.devicePixelRatio||1; const w=canvas.clientWidth||800; const h=120;
    canvas.width=Math.floor(w*dpr); canvas.height=Math.floor(h*dpr); ctx.scale(dpr,dpr);
    ctx.fillStyle='#F8FBFF'; ctx.fillRect(0,0,w,h);
    const n=mask.length; const bw=w/n;
    for(let i=0;i<n;i++){ ctx.fillStyle = mask[i]>0.5 ? 'rgba(34,197,94,0.35)' : 'rgba(203,213,225,0.25)'; ctx.fillRect(i*bw,0,Math.ceil(bw),h); }
    if(rms && rms.length){
      const maxR = Math.max(...rms,0.001);
      ctx.strokeStyle='#2563EB'; ctx.lineWidth=2; ctx.beginPath();
      rms.forEach((v,i)=>{ const x=i*bw+bw/2; const y=h-10-(v/maxR)*(h-20); if(i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
      ctx.stroke();
    }
    ctx.fillStyle='#64748B'; ctx.font='11px Inter'; ctx.fillText('Green = speech active ? Line = RMS energy', 10, 16);
  }

  function bindUI(){
    $('#openDashboardBtn').addEventListener('click', ()=>showApp('overview'));
    $('#startDetectingBtn').addEventListener('click', ()=>showApp('studio'));
    $('#exploreTechBtn').addEventListener('click', ()=>$('#capabilitiesSection').scrollIntoView({behavior:state.motion?'smooth':'auto'}));
    $('#previewTryBtn').addEventListener('click', ()=>showApp('studio'));
    $('#finalCtaBtn').addEventListener('click', ()=>showApp('overview'));
    $('#brandHome').addEventListener('click', showLanding);
    $('#sideBrandHome').addEventListener('click', showLanding);
    $('#backToLandingBtn').addEventListener('click', showLanding);
    $('#mobileMenuBtn').addEventListener('click', ()=>$('#navLinks').classList.toggle('open'));
    $('#mobileSidebarBtn').addEventListener('click', ()=>$('#sidebar').classList.toggle('open'));
    $('#sidebarCollapse').addEventListener('click', ()=>$('#sidebar').classList.toggle('collapsed'));

    $$('.nav-link[data-scroll]').forEach(a=>a.addEventListener('click', (e)=>{ e.preventDefault(); const id=a.dataset.scroll; const el=document.getElementById(id); if(el) el.scrollIntoView({behavior:state.motion?'smooth':'auto'}); }));

    $$('.side-item[data-page]').forEach(btn=>btn.addEventListener('click', ()=>goPage(btn.dataset.page)));
    $('#goStudioCard').addEventListener('click', ()=>goPage('studio'));
    $('#goMultiCard').addEventListener('click', ()=>goPage('multilingual'));
    $('#ovViewHistory').addEventListener('click', ()=>goPage('history'));

    $('#motionToggle').addEventListener('click', toggleMotion);
    $('#motionToggleSide').addEventListener('click', toggleMotion);

    wireDrop($('#studioDrop'), $('#studioFile'), 'studio');
    $('#studioBrowseBtn').addEventListener('click', (e)=>{ e.stopPropagation(); $('#studioFile').click(); });
    $('#studioAnalyzeBtn').addEventListener('click', runStudio);
    $('#studioThr').addEventListener('input', e=>$('#studioThrVal').textContent=Number(e.target.value).toFixed(2));
    $('#studioMargin').addEventListener('input', e=>$('#studioMarginVal').textContent=Number(e.target.value).toFixed(2));
    attachAudioPlayer({audio:$('#studioAudio'), playBtn:$('#studioPlayBtn'), seek:$('#studioSeek'), timeLabel:$('#studioTime'), canvas:$('#studioWave'), getData:()=>state.studio.buffer});
    wireMic({btn:$('#studioMicBtn'), stopBtn:$('#studioRecStop'), status:$('#studioRecStatus'), timeEl:$('#studioRecTime'), kind:'studio'});

    wireDrop($('#multiDrop'), $('#multiFile'), 'multi');
    $('#multiBrowse').addEventListener('click', (e)=>{ e.stopPropagation(); $('#multiFile').click(); });
    $('#multiAnalyzeBtn').addEventListener('click', runMulti);
    $('#multiWin').addEventListener('input', e=>$('#multiWinVal').textContent=Number(e.target.value).toFixed(1));
    $('#multiHop').addEventListener('input', e=>$('#multiHopVal').textContent=Number(e.target.value).toFixed(1));
    $('#multiThr').addEventListener('input', e=>$('#multiThrVal').textContent=Number(e.target.value).toFixed(2));
    $('#multiMargin').addEventListener('input', e=>$('#multiMarginVal').textContent=Number(e.target.value).toFixed(2));
    $('#multiMode').addEventListener('change', e=>{ const vad = e.target.value==='vad_region'; $('#multiWin').disabled = vad; $('#multiHop').disabled = vad; });
    attachAudioPlayer({audio:$('#multiAudio'), playBtn:$('#multiPlayBtn'), seek:$('#multiSeek'), timeLabel:$('#multiTime'), canvas:$('#multiWave'), getData:()=>state.multi.buffer, getSegments:()=>state.multi.result?.segments||[], getDuration:()=>state.multi.result?.duration_sec||$('#multiAudio').duration||0});
    $('#multiAudio').addEventListener('timeupdate', ()=>{
      const a=$('#multiAudio'); const dur=a.duration||state.multi.result?.duration_sec||0;
      const c=$('#multiCursor'); if(c&&dur) c.style.left = (a.currentTime/dur*100)+'%';
    });
    wireMic({btn:$('#multiMicBtn'), stopBtn:$('#multiRecStop'), status:$('#multiRecStatus'), timeEl:$('#multiRecTime'), kind:'multi'});

    $('#intelBrowse').addEventListener('click', (e)=>{ e.stopPropagation(); $('#intelFile').click(); });
    $('#intelFile').addEventListener('change', ()=>{ const f=$('#intelFile').files?.[0]; if(f){ state.intel.file=f; $('#intelFileName').textContent=`${f.name} (${(f.size/1024).toFixed(1)} KB)`; }});
    $('#intelDrop').addEventListener('dragover', e=>{ e.preventDefault(); $('#intelDrop').classList.add('drag'); });
    $('#intelDrop').addEventListener('dragleave', ()=>$('#intelDrop').classList.remove('drag'));
    $('#intelDrop').addEventListener('drop', e=>{ e.preventDefault(); $('#intelDrop').classList.remove('drag'); const f=e.dataTransfer.files?.[0]; if(f){ state.intel.file=f; $('#intelFileName').textContent=`${f.name} (${(f.size/1024).toFixed(1)} KB)`; }});
    $('#intelDrop').addEventListener('click', (e)=>{ if(e.target.id==='intelBrowse' || e.target.closest('button')) return; $('#intelFile').click(); });
    $('#intelAnalyzeBtn').addEventListener('click', runIntel);

    $('#historySearch').addEventListener('input', renderHistory);
    $('#historyLang').addEventListener('change', renderHistory);
    $('#historyType').addEventListener('change', renderHistory);
    $('#historyClear').addEventListener('click', async ()=>{ if(confirm('Clear all prediction history?')){ await apiPost('/api/history/clear', new FormData()); loadHistory(); }});
    $('#historyExportCsv').addEventListener('click', ()=>window.open('/api/history/export?format=csv','_blank'));
    $('#historyExportJson').addEventListener('click', ()=>window.open('/api/history/export?format=json','_blank'));
  }

  async function init(){
    applyMotion();
    bindUI();
    initReveal();
    animateCounters(document);
    initParticles();
    initWaveBars();
    loadModelInfo();
    loadMetrics();
    loadHistory();
  }

  if(document.readyState==='loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
