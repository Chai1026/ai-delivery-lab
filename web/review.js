'use strict';
const el = id => document.getElementById(id);
const lab = JSON.parse(el('evidence').textContent);
const doc = document.documentElement;
const locationUrl = () => new URL(window.location.href);
const portfolio = doc.dataset.portfolio === 'true';
const repo = doc.dataset.repository;
const en = locationUrl().searchParams.get('lang') === 'en';
const t = (zh, eng) => en ? eng : zh;
const int = n => Number(n).toLocaleString('en-US');
const percent = x => x === null ? '—' : (100 * x).toFixed(2) + '%';
const src = (href, label) => `<a href="${href}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`;
const text = (id, value) => {el(id).textContent = value};
const fmt = (n, scale=4) => n.toFixed(scale);
const caseNames = {
  valid:t('合格图','Valid edit'), substitute:t('换错商品','Wrong item'),
  damage:t('局部缺损','Missing patch'), color:t('底色不符','Wrong color')
};
const methodNames = {cnn:'CNN', cosine:t('像素余弦','Cosine'), svm:'SVM', centroid:t('质心','Centroid'),frozen:t('冻结编码器','Frozen'),lora:'LoRA'};
const classes = Object.keys(caseNames);
const state = { vision:{model:'cnn', i:0}, routing:{model:'svm'} };
let task, vision, config, data;
const slider = el('threshold');
const tint = ok => ok ? 'green' : 'orange';
const dot = color => `<i style="background:${color}"></i>`;

function header() {
  doc.lang = en ? 'en' : 'zh-CN';
  text('lang', t('English','中文'));
  el('lang').onclick = () => {
    const url=locationUrl();
    url.searchParams.set('lang',en?'zh':'en');
    window.location.assign(url.href);
  };
  if (portfolio) {
    el('brand').href = './index.html?lang=' + (en?'en':'zh') + '#about';
    text('brandTitle',t(' / 返回作品集',' / Portfolio'));
  } else text('brandTitle',t(' / AI 实验',' / AI lab'));
  if (repo === 'https://github.com/Chai1026/ai-delivery-lab') {
    el('repo').href=repo;
    el('repo').hidden=false;
  }
  text('kicker',t('个人模拟项目  /  公开数据离线评测','Personal simulations  /  Offline evaluation on public data'));
  el('visionTab').innerHTML = '<b>01</b>'+t('商品图质检','Image review');
  el('routingTab').innerHTML = '<b>02</b>'+t('工单分流','Ticket routing');
  text('reset',t('恢复验证阈值 ↺','Reset cutoff ↺'));
  text('fixedTitle',t('固定阈值下的测试结果','Held-out results at frozen cutoffs'));
  text('methodTitle',t('实验怎么做，阈值怎么选？','How were the models tested and cutoffs chosen?'));
  text('dataTitle',t('数据来源与许可','Data and licenses'));
  text('footer',t('Chai · 个人实验，代码与复跑由 Codex 辅助。','Chai · Personal experiments with Codex assistance for code and reruns.'));
  text('up',t('回到顶部 ↑','Top ↑'));
  el('up').onclick = e => {e.preventDefault(); window.scrollTo(0,0)};
  el('credits').innerHTML = `<p>${src('https://github.com/zalandoresearch/fashion-mnist','Fashion-MNIST')} · Zalando Research · MIT. ${t('展示的是变换后的公开服饰样本，不含客户商品图。','The edited examples come from public fashion images.')}</p>
  <p>${src('https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data','BANKING77')} · Casanueva et al. (2020) · ${src('https://creativecommons.org/licenses/by/4.0/','CC BY 4.0')}. ${t('仅用英文语料训练与评测，展示聚合计数。','English data used for training and evaluation. Counts are aggregated.')}</p>`;
}

function meter(label, value, kind='mint', counts=null) {
  const w = value === null ? 0 : Math.max(0,Math.min(100,value*100));
  const ratio = counts?.[1] ? `<small>${int(counts[0])} / ${int(counts[1])}</small>` : '';
  return `<div class="meter" style="--meter:var(--${kind})"><div class="row"><p>${label} ${ratio}</p><span class="val">${percent(value)}</span></div>
    <div class="track"><span style="width:${w}%"></span></div></div>`;
}

function outcome(ok, message) {
  const frozen = +slider.value === config.fixed;
  const lead = frozen ? t('验证阈值','Frozen') : t('试调','What-if');
  const status = ok ? t('达到模拟标准','Meets target') : t('未达模拟标准','Below target');
  el('outcome').innerHTML = `<span class="${tint(ok)}">${lead} · ${status}</span><br>${message}`;
}

function renderPairs() {
  const items = data.examples;
  const i = state.vision.i;
  const item = items[i];
  const h = el('sample');
  const shot = (second, caption) => `<figure><div role="img" aria-label="${second?caseNames[item.case]:t('原始服饰图','Reference garment')}" class="picture"
     style="background-image:url(${PAIRS});background-position:${second?100:0}% ${items.length>1?100*i/(items.length-1):0}%"></div><figcaption>${caption}</figcaption></figure>`;
  if (!el('casePair')) {
    h.innerHTML = `<div class="row"><h2>${t('实际测试样例','Test examples')}</h2><div class="points"><button id="prev" aria-label="${t('上一个样例','Previous example')}">←</button><span id="progress"></span><button id="next" aria-label="${t('下一个样例','Next example')}">→</button></div></div>
      <div class="pair" id="casePair"></div><div id="sampleText"></div>`;
    for(const [id,step] of [['prev',-1],['next',1]]) el(id).onclick=()=>{
      state.vision.i=(state.vision.i+step+items.length)%items.length;
      renderPairs();update();
    };
  }
  text('progress',`${i+1} / ${items.length}`);
  el('casePair').innerHTML = shot(false,t('原图','Input')+' · #'+item.id)+shot(true, t('编辑后 · 目标底色','Edit · target')+`<i class="swatch" style="background:rgb(${item.requested.join(',')})"></i>`);
}

function visionLive(cut, row) {
  const item = data.examples[state.vision.i];
  const score = item.scores[state.vision.model];
  const pass = score >= cut;
  const truth = item.case === 'valid';
  const result = pass ? (truth?t('正确放行','Correct pass'):t('误放','False pass')) : (truth?t('合格图转人工','Valid edit sent to review'):t('拦截复核','Sent to review'));
  const why = score < 0 ? t('背景颜色未通过独立检查，直接转人工。','The background failed its separate color check.') :
    t(`一致性得分 ${fmt(score,5)}，${pass?'达到':'低于'}当前阈值。`,`Pair score ${fmt(score,5)} is ${pass?'at or above':'below'} the cutoff.`);
  el('sampleText').innerHTML = `<h3>${caseNames[item.case]} · <span class="${tint(pass===truth)}">${result}</span></h3><p>${why}</p>`;
  const n = data.audit.test;
  const [valid,swap,damage,color]=row;
  el('meters').innerHTML = meter(t('合格图通过率','Valid edits accepted'),valid/n)+
    meter(t('错品误放率','Wrong items missed'),swap/n,'orange')+
    meter(t('缺损误放率','Damage missed'),damage/n,'orange')+
    meter(t('错色误放率','Wrong colors missed'),color/n,'orange');
  const ok = valid/n >= .7 && Math.max(swap,damage,color)/n <= .05;
  outcome(ok,t(`每类 ${int(n)} 张。${int(n-valid)} 张合格图需复核，${int(swap+damage+color)} 张问题图被放行。`,
    `${int(n)} per case. ${int(n-valid)} valid edits need review. ${int(swap+damage+color)} flawed edits passed.`));
}

function renderFlow(model) {
  const tuning=['frozen','lora'].includes(model);
  const [first,second]=tuning?['frozen','lora']:['centroid','svm'];
  const [base,candidate]=[data.models[first],data.models[second]];
  const bars = (m,label)=>{
    const {automatic:a,mistakes:bad,review:r,total:n} = m.test;
    const widths = [a-bad,bad,r];
    return `<div class="chartRow"><span>${label}</span><strong>${int(r)} ${t('条复核','reviews')}</strong>
    <div class="stack" role="img" aria-label="${label} · ${widths.join(' / ')}">${widths.map(v=>`<span style="width:${v/n*100}%"></span>`).join('')}</div>
    <small>${t('分对','Correct')} ${int(a-bad)} · ${t('错分','Wrong')} ${int(bad)}</small></div>`;
  };
  const saved = base.test.review-candidate.test.review, extra = candidate.test.mistakes-base.test.mistakes;
  const note = saved>0 && extra>0 ?
    t(`${methodNames[second]} 少复核 ${int(saved)} 条，多错分 ${int(extra)} 条。如果处理一次错分的代价超过人工复核的 ${fmt(saved/extra,1)} 倍，${methodNames[first]}方案的估算成本更低。`,
      `${methodNames[second]} saves ${int(saved)} reviews and makes ${extra} more mistakes. The ${tuning?'frozen encoder':'centroid'} costs less if a mistake costs over ${fmt(saved/extra,1)} reviews.`) :
    t('对照人工复核和错分数量，根据业务成本选方案。','Compare the manual and error costs before choosing a model.');
  el('sample').innerHTML = `<div class="row"><h2>${t('人工要接手多少单？','How many manual reviews?')}</h2><span class="fine">${t('固定阈值','Frozen')}</span></div>
    <div class="key"><span>${dot('var(--mint)')}${t('分对','Correct')}</span><span>${dot('var(--orange)')}${t('错分','Wrong')}</span><span>${dot('#586a73')}${t('人工','Review')}</span></div>
    <div class="flow">${bars(base,methodNames[first])}${bars(candidate,methodNames[second])}</div>
    <div id="sampleText"><h3>${t('两种代价一起算','Cost trade-off')}</h3><p>${note}</p></div>`;
}

function routingLive(row) {
  const [a,bad]=row;
  const n = data.audit.test;
  const precision = a ? (a-bad)/a : null;
  el('meters').innerHTML=meter(t('自动分流占比','Auto-routed'),a/n,'mint',[a,n])+
    meter(t('自动分流中的正确率','Accuracy among auto-routed'),precision,'mint',[a-bad,a])+
    meter(t('转人工比例','Sent to review'),(n-a)/n,'blue',[n-a,n])+
    meter(t('错分占全部工单','Wrong among all tickets'),bad/n,'orange',[bad,n]);
  outcome(a>0 && precision>=.95 && a/n>=.30,
    t(`自动分流 ${int(a)} 条，其中 ${int(bad)} 条分错队列。另有 ${int(n-a)} 条转人工。`,
      `${int(a)} auto-routed, including ${int(bad)} wrong. ${int(n-a)} are held for review.`));
}

function update(){
  const i = +slider.value;
  const cut = config.grid[i];
  const pretty = fmt(cut,5);
  text('cutoff',pretty);
  el('cutoff').title=String(cut);
  slider.setAttribute('aria-valuetext',pretty);
  text('hint',i===config.fixed ? t('验证集选定，保留五位小数','Validation cutoff, rounded') : t('试调不改变原始报告','What-if only'));
  if(vision)visionLive(cut,config.values[i]);else routingLive(config.values[i]);
}

function select(model) {
  state[task].model=model;
  if(!vision)renderFlow(model);
  config=lab[task].series[model];
  for (const b of el('controlHead').querySelectorAll('button')) b.setAttribute('aria-pressed',String(model===b.dataset.method));
  slider.max=config.grid.length-1;
  slider.value=config.fixed;
  update();
}

function table(headers, rows) {
  el('table').innerHTML=`<table><thead><tr>${headers.map(v=>`<th scope="col">${v}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((v,i)=>`<td ${i?'data-label="'+headers[i]+'"':''}>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
function note(title,body){return `<section><h3>${title}</h3><p>${body}</p></section>`}
function fixed(){
  const names=vision?['cosine','cnn']:Object.keys(data.models);
  const two=data.models[names[1]].test;
  const model=t('方法','Method'),cut=t('阈值','Cutoff');
  if(vision){
    text('testN', t(`${int(data.audit.test)} 张原图 · 每张 4 种情况`,`${int(data.audit.test)} images · 4 cases each`));
    table([model,cut,t('合格通过','Valid pass'),t('错品误放','Wrong item'),t('缺损误放','Damage'),t('错色误放','Wrong color')],
      names.map(m=>[methodNames[m],fmt(data.models[m].cutoff),...classes.map(k=>percent(data.models[m].test.cases[k].rate))]));
    el('decision').innerHTML=note(t('判定标准','Acceptance criteria'),
      t('合格图通过率至少 70%，每类问题图误放率不超过 5%。三种错误分开看，避免简单的错色样例掩盖商品被换掉的问题。','At least 70% of valid edits must pass. Each defect type has a 5% false-pass cap so easy color checks cannot mask item substitutions.'))+
      note(t('上线建议','Release decision'),
      t(`CNN ${two.pass_gate?'达到':'未达到'}模拟标准，仍放过 ${int(two.cases.substitute.accepted)} 张错品。只建议辅助排序。真实拍摄的纹理、商标和透明材质需要另建盲测集。`,`The CNN ${two.pass_gate?'meets':'misses'} the simulated target but misses ${int(two.cases.substitute.accepted)} substitutions. Use it to prioritize reviews. Test real logos, textures and transparent items separately.`));
    el('methodBody').innerHTML=`<p>${t('先按原图分组，再构造换背景样本。训练集用 24,000 张服饰图，验证集 5,000 张，测试集 10,000 张。允许小幅位移和亮度变化。错误样本包括同品类替换、局部遮除、底色不符。','Split by source before editing. Train on 24,000 items, validate on 5,000, test on 10,000. Small translations and brightness changes are allowed. Defects include same-class replacements, missing patches and wrong colors.')}</p>
      <p>${t('未配准的像素余弦和配对 CNN 都用独立的纯色背景规则。先在验证集取满足各类误放上限的最低阈值，再在测试集统计。样例选各情形下第一张符合条件的测试图。','Both unaligned pixel cosine and the pair CNN use a separate flat-color check. Pick the lowest validation cutoff satisfying each defect limit, then measure on test. For each illustrated outcome we take its first matching test ID.')}</p>
      <p>${t('灰度服饰图与纯色背景是可控的模拟输入。实验没有调用 FLUX，也没有测量真实电商图片可用率。','The inputs are grayscale products on solid backgrounds. No FLUX outputs or commercial acceptance rates were measured.')}</p>`;
  } else {
    text('testN',t(`${int(data.audit.test)} 条英文工单 · 77 类`,`${int(data.audit.test)} English requests · 77 intents`));
    table([model,cut,t('全量准确率','All tickets'),t('自动占比','Coverage'),t('自动正确率','Auto accuracy'),t('错分','Wrong'),t('转人工','Review')],
      names.map(m=>{const s=data.models[m].test;return [methodNames[m],fmt(data.models[m].cutoff),percent(s.accuracy),percent(s.coverage),percent(s.precision),int(s.mistakes),int(s.review)]}));
    const ci=two.interval?two.interval.map(percent).join(' – '):'—';
    el('decision').innerHTML=note(t('判定标准','Acceptance criteria'),t('自动分流正确率至少 95%，同时覆盖至少 30% 的工单。SVM 如果强制给所有工单分类，准确率为 '+percent(two.accuracy)+'。','Target at least 95% accuracy on auto-routed cases and at least 30% coverage. Forced SVM accuracy on all tickets is '+percent(two.accuracy)+'.'))+
      note(t('上线建议','Release decision'),t(`SVM 自动分流正确率的 95% Wilson 区间为 ${ci}。先给客服推荐队列，并记录改派原因。转账等操作均由人处理。`,`The SVM auto-routing accuracy has a 95% Wilson interval of ${ci}. Start with queue suggestions and log corrections. No financial actions are taken.`));
    el('methodBody').innerHTML=`<p>${t('规范化工单后从训练侧排除与测试集重合、重复及标签冲突的样本。剩余 7,956 条训练、1,990 条验证。比较词级 TF-IDF 质心与词和字符特征的线性 SVM。','Remove normalized train/test overlaps, duplicates and conflicts from training. Train on 7,956 and validate on 1,990. Compare word TF-IDF centroids against a linear SVM with word and character features.')}</p>
      <p>${t('用前两名分数差衡量置信程度。它不是概率，各模型的阈值不可直接比较。验证集先满足正确率要求，再最大化覆盖。成本估算只计复核和返工，假定两种方案的单次成本相同。','Route by the gap between the top two scores. Gaps are model-specific and uncalibrated. Maximize validation coverage subject to the accuracy target. The cost model assumes the same unit review and error costs for both methods.')}</p>`;
    if(data.models.lora){
      const {frozen,lora}=data.models;
      const passes=lora.test.pass_gate;
      const impact = t(
        '冻结 MiniLM 只训分类头，全量准确率为 '+percent(frozen.test.accuracy)+'。加入 LoRA 后为 '+percent(lora.test.accuracy)+'。其中自动分流的正确率为 '+percent(lora.test.precision)+'，'+(passes?'达到模拟要求，仍须做业务盲测。':'未达要求，暂不替换现有方案。'),
        'With a frozen MiniLM the full-test accuracy is '+percent(frozen.test.accuracy)+'. With LoRA it is '+percent(lora.test.accuracy)+'. Auto-routed accuracy is '+percent(lora.test.precision)+(passes?'. Verify on real inputs before switching.':'. Below target. Hold the switch.'));
      el('decision').innerHTML+=note(t('微调值得吗？','Is tuning worth it?'),impact)
        +note(t('额外训练成本','Extra training work'),t(
          '分类头有 '+int(frozen.trainable)+' 个可训练参数，LoRA 另加 '+int(lora.trainable-frozen.trainable)+' 个。训练与逐轮验证分别耗时 '+frozen.fit_seconds+' 秒和 '+lora.fit_seconds+' 秒，不含共享特征提取。该时间仅供本次设备比较。',
          'The head trains '+int(frozen.trainable)+' parameters. LoRA adds '+int(lora.trainable-frozen.trainable)+'. Fit and validation took '+frozen.fit_seconds+'s and '+lora.fit_seconds+'s on this device, excluding shared encoding.'));
      el('methodBody').innerHTML+='<p>'+t('后续实验使用 MiniLM-L6-v2，比较冻结编码器与在最后两层 Query 和 Value 矩阵加入 rank 8 的 LoRA。两组都训练 6 轮，按验证集宏平均 F1 选版本，复用原测试集。','The follow-up reuses the original test set. Compare a frozen MiniLM-L6-v2 against rank-8 LoRA on query and value in the final two layers. Select by validation macro-F1 over six epochs.')+'</p>';
    }
  }
}

function show(){
  task=location.hash==='#routing'?'routing':'vision';
  vision=task==='vision';
  data=lab[task].data;
  for(const id of ['vision','routing'])el(id+'Tab').setAttribute('aria-current',id===task?'page':'false');
  el('controlHead').classList.toggle('four', !vision && data.models.lora !== undefined);
  text('headline',vision?t('换了背景，商品还是原来那件吗？','Did the edit change the product?'):t('哪些工单该交给人工？','Which tickets need a human?'));
  document.title=el('headline').textContent+' · Chai';
  text('summary',vision?t('用公开服饰图模拟换背景。对照原图和编辑图，调高放行阈值，看看能拦住哪些错图，又会让多少合格图转人工。','Compare a synthetic edit with its source. Raise the cutoff to catch more defects and see how many valid edits now need review.'):t('把英文客服请求分到 77 个队列。前两名得分接近时，系统把工单留给人工。试着调整分数差，看看错分和复核量怎么变。','Sort English requests into 77 queues. Close calls go to a person. Try changing the score gap to see how that affects mistakes and workload.'));
  el('sample').replaceChildren();
  if(vision)renderPairs();
  const buttons=(vision?['cosine','cnn']:Object.keys(data.models)).map(m=>`<button type="button" data-method="${m}">${methodNames[m]}</button>`).join('');
  el('controlHead').innerHTML=`<h2>${t('调整阈值','Try a cutoff')}</h2><div class="choice">${buttons}</div>`;
  for(const b of el('controlHead').querySelectorAll('button'))b.onclick=()=>select(b.dataset.method);
  text('thresholdLabel',vision?t('最低一致性得分','Minimum pair score'):t('前两名最低分差','Minimum score gap'));
  el('method').open=false;
  select(state[task].model);
  fixed();
}

header();
slider.oninput=update;
el('reset').onclick=()=>select(state[task].model);
window.addEventListener('hashchange',show);
show();
