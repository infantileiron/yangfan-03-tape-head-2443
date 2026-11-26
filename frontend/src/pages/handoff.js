import { api } from '../api/workspace.js';
import { table } from '../components/common/table.js';
import { empty, exportButton, heading } from '../components/common/heading.js';
import { status } from '../components/common/status.js';
import { auditActions } from '../constants/enums.js';
import { bindForm, notice } from '../hooks/forms.js';
import { escapeHtml as e, shortId, timeText } from '../utils/format.js';

function readingFields(row) {
  const columns = [
    { key: 'phase', label: '双轨相位差（°）', placeholder: row.readings?.phase ?? '' },
    { key: 'treble_loss', label: '高频相对损失（dB）', placeholder: row.readings?.treble_loss ?? '' },
  ];
  return columns.map(column => {
    const current = row.readings?.[column.key] ?? '';
    const ranged = current.includes('~');
    return `<label>${e(column.label)}<input name="${row.sample_id}:${column.key}" inputmode="decimal"
      placeholder="${e(column.placeholder)}" ${ranged ? '' : 'disabled'}></label>`;
  }).join('');
}

function supplementForm(run) {
  const result = run.effective || run.result;
  const pending = result.rows.filter(row => row.state === 'pending');
  if (!pending.length) return '';
  const reels = [...new Set(pending.map(row => row.reel))];
  const blocks = reels.map(reel => `<fieldset class="supplement-reel" data-reel="${e(reel)}">
    <legend>${e(reel)}</legend>
    ${pending.filter(row => row.reel === reel).map(row => `<div class="supplement-row">
      <h4>${e(row.sample_id)} · ${e(row.interval)} · 区间读数 ${e(row.range_note)}</h4>
      ${readingFields(row)}
    </div>`).join('')}
    <div class="form-error" data-error role="alert"></div>
    <button type="submit" class="quiet" name="reel" value="${e(reel)}">提交 ${e(reel)} 补测</button>
  </fieldset>`).join('');
  return `<details class="details supplement" open><summary>回填补测读数</summary>
    <p class="muted">区间读数横跨同速门槛的段需要补测。补测按卷提交，读数只收窄；同一份补测重试不会重复收录，冲突则整份退回。</p>
    <form id="supplement-form">${blocks}</form></details>`;
}

async function sendSupplement(run, form, button) {
  const reel = button.value;
  const fieldset = button.closest('fieldset');
  const segments = [];
  for (const block of fieldset.querySelectorAll('.supplement-row')) {
    const sample = block.querySelector('input').name.split(':')[0];
    const reading = { sample_id: sample };
    let filled = false;
    for (const input of block.querySelectorAll('input')) {
      const value = input.value.trim();
      if (!value) continue;
      reading[input.name.split(':')[1]] = value;
      filled = true;
    }
    if (filled) segments.push(reading);
  }
  const error = fieldset.querySelector('[data-error]');
  if (error) error.textContent = '';
  if (!segments.length) {
    if (error) error.textContent = '请至少填写一段补测读数。';
    return;
  }
  button.disabled = true;
  try {
    const saved = await api.supplement(run.id, { reel, segments });
    notice(saved.duplicate ? '这份补测已收录，未重复记录。' : '补测已收录并重判。');
    form.dispatchEvent(new CustomEvent('refresh', { bubbles: true }));
  } catch (problem) {
    if (error) error.textContent = problem.message;
    else notice(problem.message, 'error');
  } finally {
    button.disabled = false;
  }
}

export async function handoffPage(profile, account, id) {
  const [runs, reviews, audit] = await Promise.all([api.runs(), api.reviews(), api.audit()]);
  const completed = runs.filter(run => run.status === 'succeeded');
  const selected = completed.find(run => run.id === id) || completed[0];
  const run = selected && await api.run(selected.id);
  const review = run?.review;
  const result = run?.effective || run?.result;
  const selector = completed.map(item => `<option value="${item.id}" ${item.id === selected?.id ? 'selected' : ''}>${e(item.label)}</option>`).join('');
  const actions = review?.decision === 'approve' ?
    exportButton('/runs/' + run.id + '/handoff.csv', 'handoff.csv', '下载签发清单') : '';
  const canOperate = account.role === 'analyst' || account.role === 'reviewer';
  const supplement = canOperate && run ? supplementForm(run) : '';
  const form = run && account.role === 'reviewer' && !review ? `
    <form id="review-form">
      <p>选择要交接的样本，再填写复核结论。暂缓可不选样本。</p>
      ${table(profile.result_columns, result.rows.slice(0, 500), (row, column, value) => column.key === 'state' ? status(value) : e(value), true)}
      ${result.rows.length > 500 ? '<p>本页可签审前 500 条结果。完整计算结果可在结果页下载。</p>' : ''}
      <label>决定<select name="decision"><option value="approve">签发</option><option value="hold">暂缓</option></select></label>
      <label>复核说明<textarea name="note" minlength="2" maxlength="1000" required></textarea></label>
      <div class="form-error" data-error role="alert"></div><button type="submit">保存决定</button>
    </form>` : '';
  const supplements = result?.supplements || [];
  const supplementList = supplements.length ? `<div class="review-record"><strong>补测收录</strong>
      <ul>${supplements.map(item => `<li>${e(item.reel)} · ${item.count} 段 · ${e(timeText(item.updated_at))}</li>`).join('')}</ul></div>` : '';
  return {
    html: heading(profile.labels.handoff, profile.downstream, actions) +
      `<div class="board"><aside class="side"><h2>交接记录</h2>${reviews.map(item => `<a class="version" href="#handoff/${item.run_id}">
        <strong>${e(runs.find(candidate => candidate.id === item.run_id)?.label || shortId(item.run_id))}</strong><span>${status(item.decision)}</span></a>`).join('') || '<p>暂无记录</p>'}</aside>
      <section class="work">
      ${run ? `<label>已完成计算单<select id="choose-review">${selector}</select></label>
      <p><a href="#results/${run.id}">查看完整结果</a></p>
      ${supplement}
      ${supplementList}
      ${review ? `<div class="review-record">${status(review.decision)}
        <strong>${e(review.reviewer)}</strong><p>${e(review.note)}</p>
        <p class="muted">${review.samples.length} 条交接样本 · ${e(timeText(review.created_at))}</p></div>` :
        form || '<p>此计算单等待复核员签审。</p>'}` :
        empty('还没有可签审的计算单', '后台完成计算后，复核员可选中样本并记录签审结果。')}
      <h3>审计流水</h3>
      ${audit.length ? table([
        {key:'action',label:'动作'}, {key:'actor',label:'操作者'}, {key:'subject',label:'对象'}, {key:'created_at',label:'时间'},
      ], audit, (row, column, value) => {
        if (column.key === 'action') return e(auditActions[value] || value);
        if (column.key === 'subject') return e(shortId(value));
        if (column.key === 'created_at') return e(timeText(value));
        return e(value);
      }) : '<p class="muted">暂无审计事件。</p>'}</section></div>`,
    mount(root, refresh) {
      const pick = root.querySelector('#choose-review');
      if (pick) pick.onchange = () => { location.hash = '#handoff/' + pick.value; };
      const supplementFormNode = root.querySelector('#supplement-form');
      if (supplementFormNode) {
        supplementFormNode.addEventListener('submit', event => event.preventDefault());
        supplementFormNode.addEventListener('refresh', refresh);
        for (const button of supplementFormNode.querySelectorAll('button[type=submit]')) {
          button.onclick = async event => {
            event.preventDefault();
            await sendSupplement(run, supplementFormNode, button);
          };
        }
      }
      bindForm(root, 'review-form', async data => {
        await api.review(run.id, { decision: data.get('decision'), note: data.get('note'), samples: data.getAll('samples') });
        notice('已保存复核决定。');
        refresh();
      });
    },
  };
}
