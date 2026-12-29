import { chromium } from '../frontend/node_modules/playwright-core/index.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const BASE_URL = process.env.STUDIO_URL;
const TOKEN = process.env.STUDIO_TOKEN || '';
const PROJECT_ID = process.env.STUDIO_PROJECT_ID || 'ui_smoke_proj';

if (!BASE_URL) {
  console.error('STUDIO_URL env required');
  process.exit(1);
}

const chromePaths = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
];
const executablePath = chromePaths.find((p) => fs.existsSync(p));
if (!executablePath) {
  console.error('No system Chrome/Edge executable found');
  process.exit(1);
}

const errors = [];
const warnings = [];
let sseEventRequests = 0;

function trackBrowserErrors(page) {
  page.on('pageerror', (err) => errors.push(`PAGEERROR: ${err.message}`));
  page.on('response', (res) => {
    if (res.status() >= 400) {
      errors.push(`HTTP_${res.status()}: ${res.request().method()} ${res.url()}`);
    }
  });
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(`CONSOLE_ERROR: ${msg.text()}`);
    if (msg.type() === 'warning' && msg.text().toLowerCase().includes('willreadfrequently')) {
      warnings.push(`CANVAS_WARN: ${msg.text()}`);
    }
  });
}

async function exerciseLaunchpad(browser) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, reducedMotion: 'reduce' });
  trackBrowserErrors(page);
  page.setDefaultTimeout(7000);
  const ui = (id) => page.getByTestId(id);
  let workspaceBook;
  await page.route('**/api/workbench/bootstrap', async (route) => {
    const response = await route.fetch();
    const boot = await response.json();
    boot.projects = [];
    boot.jobs = [];
    boot.workspace_sources = { novels: workspaceBook ? [workspaceBook] : [], comics: [] };
    boot.backends.comfyui.recommended_default = {
      architecture: 'moss_image', model: 'test-moss.safetensors',
      clip_name: 'test-clip.safetensors', vae_name: 'test-vae.safetensors', reason: '本机已识别完整 MOSS-Image 环境',
    };
    await route.fulfill({ response, json: boot });
  });
  await page.goto(BASE_URL, { waitUntil: 'networkidle' });
  const launch = ui('empty-hero-generate-btn');
  await launch.waitFor();
  for (const [width, height] of [[1280, 720], [1440, 900]]) {
    await page.setViewportSize({ width, height });
    for (const theme of ['dark', 'light']) {
      if (await page.locator('html').getAttribute('data-theme') !== theme) await ui('theme-toggle-btn').click();
      await page.waitForSelector(`html[data-theme="${theme}"]`);
      const badges = ui('launchpad-capabilities').locator('li');
      assert.equal(await badges.count(), 3);
      assert.ok(await badges.evaluateAll((items) => items.every((item) =>
        getComputedStyle(item).cursor !== 'pointer' && !item.closest('button,a,[role=button]'))));
      for (const id of ['empty-hero-generate-btn', 'empty-hero-guided-btn', 'welcome-start-tour-btn']) {
        const metric = await ui(id).evaluate((el) => {
          const rect = el.getBoundingClientRect();
          // The decorative rotating ::before is wider than its button. Measure the rendered label.
          const label = el.querySelector('span');
          const text = label.getBoundingClientRect();
          const style = getComputedStyle(label);
          return { font: parseFloat(style.fontSize), x: rect.left, right: rect.right, bottom: rect.bottom,
            clipped: text.left < rect.left || text.right > rect.right || text.top < rect.top || text.bottom > rect.bottom
              || label.scrollWidth > label.clientWidth + 1 || label.scrollHeight > label.clientHeight + 1 };
        });
        assert.ok(metric.font >= 13 && !metric.clipped && metric.x >= 0 && metric.right <= width && metric.bottom <= height,
          `${id} ${theme} ${width}: ${JSON.stringify(metric)}`);
      }
      assert.ok(await ui('welcome-starter-stories').locator('p').evaluateAll((cards) =>
        cards.length >= 3 && cards.every((p) => parseFloat(getComputedStyle(p).fontSize) >= 13)));
    }
  }
  await launch.click();
  // R7 HIL Pre-Flight Confirmation Card, Consultative Genre Chips & Execution Mode Toggles
  await ui('wizard-hil-gates-section').waitFor();
  await ui('wizard-preflight-summary').waitFor();
  await ui('wizard-genre-reco-bar').waitFor();
  await ui('wizard-genre-reco-card').waitFor();
  await ui('wizard-genre-chip-urban_romance_webtoon').click();
  assert.equal(await ui('wizard-genre-chip-urban_romance_webtoon').getAttribute('aria-pressed'), 'true');
  assert.match(await ui('wizard-genre-reco-card').innerText(), /推荐理由|预期画面效果/);
  await ui('wizard-genre-chip-healing_scifi_watercolor').click();
  assert.equal(await ui('wizard-gate-mode-confirm').getAttribute('aria-pressed'), 'true');
  assert.ok(await ui('wizard-gate-checkbox-gate_3_bible').isChecked());
  assert.ok(await ui('wizard-gate-checkbox-gate_4_references').isChecked());
  await ui('wizard-gate-mode-auto').click();
  assert.equal(await ui('wizard-gate-mode-auto').getAttribute('aria-pressed'), 'true');
  await ui('wizard-gate-mode-confirm').click();
  assert.equal(await ui('wizard-gate-mode-confirm').getAttribute('aria-pressed'), 'true');
  await ui('wizard-easy-advanced-toggle').click();
  assert.equal(await ui('wizard-architecture-select').inputValue(), 'moss_image');
  assert.equal(await ui('wizard-model-select').inputValue(), 'test-moss.safetensors');
  assert.match(await ui('wizard-engine-recommendation').innerText(), /本机已识别完整/);
  await ui('wizard-architecture-select').selectOption('anima');
  const starter = ui('wizard-starter-story-starter_healing_scifi');
  await starter.click();
  assert.equal(await ui('wizard-architecture-select').inputValue(), 'anima');
  const story = ui('wizard-story-textarea');
  const summary = ui('wizard-story-preview');
  const sample = await story.inputValue();
  assert.match(await summary.innerText(), /示例故事/);
  const file = {
    name: '青苔与灯塔.txt', mimeType: 'text/plain',
    buffer: Buffer.from('第一章 风起\n雨夜门铃响了。她摘下了眼镜，慢慢站起身来。她推开木门。\n\n第二章 登塔\n海鸟掠过灯塔。灯光掠过白色的礁石。潮水退了。'),
  };
  const upload = page.waitForResponse((res) => res.url().includes('/uploads?category=novel'));
  await ui('wizard-novel-file').setInputFiles(file);
  const { inspection } = await (await upload).json();
  assert.equal(inspection.chapter_count, 2, 'The novel fixture must have two non-empty chapters');
  workspaceBook = { path: inspection.path, name: file.name };
  await summary.getByText(/首句 · 雨夜门铃响了/).waitFor();
  await summary.getByText(/她推开木门/).waitFor();
  assert.match(await summary.innerText(), /本地文件 · 青苔与灯塔.txt/);
  assert.equal(await starter.getAttribute('aria-pressed'), 'false');
  assert.equal(await ui('wizard-title-input').inputValue(), '青苔与灯塔');
  assert.ok(!(await story.inputValue()).includes(sample));
  assert.doesNotMatch(await story.inputValue(), /潮水退了/);
  await ui('wizard-chapter-end').selectOption('2');
  await summary.getByText(/潮水退了/).waitFor();
  assert.match(await summary.innerText(), /第 1–2 章/);
  const range = await story.inputValue();
  assert.ok(range.includes('雨夜门铃') && range.includes('潮水退了'));
  assert.ok((await summary.innerText()).includes(Array.from(range).length + ' 字'));
  await ui('wizard-chapter-start').selectOption('2');
  await summary.getByText(/海鸟掠过灯塔|第二章 登塔/).first().waitFor();
  assert.doesNotMatch(await story.inputValue(), /雨夜门铃/);
  await page.reload({ waitUntil: 'networkidle' });
  await launch.click();
  await starter.click();
  await page.getByRole('button', { name: file.name }).click();
  await summary.getByText(/她推开木门/).waitFor();
  assert.match(await summary.innerText(), /工作区书籍/);
  assert.equal(await starter.getAttribute('aria-pressed'), 'false');
  // A delayed chapter response must not undo an explicit edit.
  let finishPreview;
  const pendingPreview = new Promise((resolve) => { finishPreview = resolve; });
  await page.route('**/api/workbench/inspect-source', async (route) => {
    const response = await route.fetch();
    await pendingPreview;
    await route.fulfill({ response });
  }, { times: 1 });
  const previewResponse = page.waitForResponse((res) => res.url().endsWith('/inspect-source'));
  await ui('wizard-chapter-start').selectOption('2');
  assert.ok(await ui('wizard-launch-btn').isDisabled());
  await story.fill('开头确认。这里是新正文。结尾确认！');
  finishPreview();
  await (await previewResponse).finished();
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await story.inputValue(), '开头确认。这里是新正文。结尾确认！');
  assert.match(await summary.innerText(), /手动输入/);
  assert.match(await summary.innerText(), /开头确认。/);
  assert.match(await summary.innerText(), /结尾确认！/);
  assert.equal(await ui('wizard-chapter-start').count(), 0);

  await ui('wizard-mode-comic').click();
  const layout = ui('wizard-redraw-layout-mode');
  assert.deepEqual(await layout.locator('option').evaluateAll((options) => options.map((opt) => opt.value)),
    ['preserve', 'repanel', 'recompose']);
  assert.equal(await layout.inputValue(), 'preserve');
  const png = Buffer.from(await page.evaluate(() => document.createElement('canvas').toDataURL().split(',')[1]), 'base64');
  await ui('wizard-comic-file').setInputFiles([1, 2, 3, 4].map((n) => ({
    name: `frame-${n}.png`, mimeType: 'image/png', buffer: png,
  })));
  const mapping = ui('wizard-page-mapping');
  await mapping.waitFor();
  assert.match(await mapping.innerText(), /4 张源图 → 4 页/);
  await ui('wizard-suggest-repanel').click();
  const panels = ui('wizard-panels-per-page');
  assert.deepEqual(await panels.locator('button').allTextContents(), ['2', '3', '4', '5']);
  assert.match(await mapping.innerText(), /4 张源图 → 1 页 · 4 格\/页/);
  await layout.selectOption('recompose');
  await panels.getByRole('button', { name: '3' }).click();
  assert.match(await mapping.innerText(), /2 页 · 3 格\/页（末页 1 格）/);
  await ui('wizard-redraw-mode-bw_to_full_color').click();
  assert.equal(await layout.inputValue(), 'recompose');
  await layout.selectOption('repanel');
  await panels.getByRole('button', { name: '4' }).click();

  // Deliberately hold the cancel acknowledgement and exercise the no-page states.
  const job = { id: 'wave2-progress', status: 'running', stage: 'planning', overall_pct: 8, provider: 'comfyui',
    title: '长标题与解析进度'.repeat(20), stage_label: '正在解析参考源并规划分镜…', pages: [], logs: [] };
  let submitted;
  let releaseCancel;
  let cancelRequests = 0;
  const held = new Promise((resolve) => { releaseCancel = resolve; });
  await page.route('**/api/workbench/jobs', (route) => {
    submitted = route.request().postDataJSON();
    return route.fulfill({ status: 202, json: job });
  });
  await page.route('**/jobs/wave2-progress/events', (route) => route.fulfill({
    contentType: 'text/event-stream', body: `retry: 60000\nevent: snapshot\ndata: ${JSON.stringify(job)}\n\n`,
  }));
  await page.route('**/jobs/wave2-progress', (route) => route.fulfill({ json: job }));
  await page.route('**/jobs/wave2-progress/cancel', async (route) => {
    cancelRequests++;
    await held;
    job.status = 'cancelled';
    await route.fulfill({ json: { status: 'cancelled' } });
  });
  await ui('wizard-launch-btn').click();
  await ui('progress-no-pages').waitFor();
  assert.equal(submitted.redraw_layout_mode, 'repanel');
  assert.equal(submitted.panels_per_page, 4);
  assert.equal(submitted.pages, 1);
  assert.equal(submitted.page_range, '1-4');
  assert.equal(submitted.clip_name, 'test-clip.safetensors');
  assert.equal(submitted.vae_name, 'test-vae.safetensors');
  assert.ok(submitted.workflow_gates && typeof submitted.workflow_gates === 'object', 'R7 workflow_gates payload missing');
  assert.equal(submitted.workflow_gates.auto_approve, false);
  assert.ok(Array.isArray(submitted.workflow_gates.confirmed_gates) && submitted.workflow_gates.confirmed_gates.includes('gate_1_scope'));
  const drawer = ui('live-progress-drawer');
  assert.match(await drawer.innerText(), /正在解析参考源/);
  assert.doesNotMatch(await drawer.innerText(), /暂无批量绘制任务/);
  assert.equal(await drawer.locator('h3').getAttribute('title'), job.title);
  await ui('progress-cancel').click();
  assert.ok(await ui('progress-cancel').isDisabled());
  assert.match(await drawer.innerText(), /正在终止任务（等待当前 ComfyUI 步完成）/);
  releaseCancel();
  await drawer.getByText('任务已停止', { exact: true }).first().waitFor();
  assert.equal(cancelRequests, 1);
  assert.equal(await ui('progress-cancel').count(), 0);

  // R7 Paused-Gate Confirmation Banner & 1-click Confirm-Continue flow inside LiveProgressDrawer
  let confirmedGateBody = null;
  const pausedJob = {
    id: 'r7-paused-job',
    project_id: PROJECT_ID,
    status: 'running',
    stage: 'bible',
    overall_pct: 22,
    provider: 'comfyui',
    title: 'R7 暂停确认测试',
    stage_label: '正在提取人设与场景圣经…',
    pages: [],
    logs: [],
  };
  await page.unroute('**/api/workbench/jobs');
  await page.route('**/api/workbench/jobs', (route) => route.fulfill({ status: 202, json: pausedJob }));
  await page.route('**/jobs/r7-paused-job/events', (route) =>
    route.fulfill({
      contentType: 'text/event-stream',
      body: `retry: 60000\nevent: workflow_gate_paused\ndata: ${JSON.stringify({
        awaiting_gate: 'gate_3_bible',
        gate_id: 'gate_3_bible',
        stage_label: '已暂停等待确认：角色人设与场景圣经文字定稿',
      })}\n\n`,
    }),
  );
  await page.route('**/jobs/r7-paused-job', (route) =>
    route.fulfill({
      json: {
        ...pausedJob,
        status: 'paused',
        phase: 'awaiting_confirmation',
        awaiting_gate: 'gate_3_bible',
      },
    }),
  );
  await page.route(`**/api/workbench/projects/${encodeURIComponent(PROJECT_ID)}/workflow/gates`, async (route) => {
    if (route.request().method() === 'POST') {
      confirmedGateBody = route.request().postDataJSON();
      return route.fulfill({
        json: {
          ok: true,
          project_id: PROJECT_ID,
          auto_approve: false,
          pause_at_gates: ['gate_4_references'],
          confirmed_gates: ['gate_1_scope', 'gate_2_style_model_lora', 'gate_3_bible'],
          pending_gates: ['gate_4_references'],
          next_gate: 'gate_4_references',
          awaiting_gate: null,
          job: { ...pausedJob, status: 'done', overall_pct: 100, awaiting_gate: null, stage_label: '漫画生成完成！' },
        },
      });
    }
    return route.fulfill({
      json: {
        ok: true,
        project_id: PROJECT_ID,
        auto_approve: false,
        pause_at_gates: ['gate_3_bible', 'gate_4_references'],
        confirmed_gates: ['gate_1_scope', 'gate_2_style_model_lora'],
        pending_gates: ['gate_3_bible', 'gate_4_references'],
        next_gate: 'gate_3_bible',
        awaiting_gate: 'gate_3_bible',
      },
    });
  });
  await page.locator('[data-testid="live-progress-drawer"] button[aria-label="关闭进度抽屉"]').click();
  await launch.click();
  await starter.click();
  await ui('wizard-launch-btn').click();
  await ui('live-paused-gate-banner').waitFor();
  assert.match(await ui('live-paused-gate-banner').innerText(), /gate_3_bible|人设与场景圣经/);
  await ui('gate-jump-review-btn').waitFor();
  await ui('gate-auto-approve-rest-btn').waitFor();
  await ui('gate-confirm-continue-btn').click();
  await drawer.getByText('漫画生成完成！').first().waitFor();
  assert.equal(confirmedGateBody?.confirm_gate, 'gate_3_bible');
  await page.unroute(`**/api/workbench/projects/${encodeURIComponent(PROJECT_ID)}/workflow/gates`);
  await page.unroute('**/api/workbench/jobs');
  // Reuse the real project and vary only the original pagination metadata.
  await page.unroute('**/api/workbench/bootstrap');
  const base = '**/api/workbench/projects/' + encodeURIComponent(PROJECT_ID);
  let origin;
  await page.route(base, async (route) => {
    const response = await route.fetch();
    const detail = await response.json();
    Object.assign(detail.pages[0], origin);
    await route.fulfill({ response, json: detail });
  });
  await page.route(base + '/pages/1/scene', async (route) => {
    if (route.request().method() !== 'GET') return route.continue();
    const response = await route.fetch();
    const body = await response.json();
    Object.assign(body.scene, origin, { has_source_page: true, source_page_url: '/art/empty_studio_hero.webp' });
    await route.fulfill({ response, json: body });
  });
  for (const [numbers, expected] of [[[10], '原书 P10 → 工程 P1'], [[1, 2, 3, 4], '原源 #1–#4 → 工程 P1']]) {
    origin = { source_page_number: numbers[0], source_page_numbers: numbers };
    await page.goto(BASE_URL + '/?project=' + encodeURIComponent(PROJECT_ID), { waitUntil: 'networkidle' });
    if (!await ui('rail-pages-drawer-btn').isVisible()) await ui('studio-mode-pro').click();
    assert.ok((await ui('topbar-page-nav').innerText()).replace(/\s+/g, ' ').includes(expected));
    if (!await ui('left-pages-drawer').isVisible()) await ui('rail-pages-drawer-btn').click();
    assert.equal(await ui('page-origin-1').innerText(), expected);
    await ui('rail-pages-drawer-btn').click();
    await ui('canvas-source-compare-btn').click();
    assert.ok((await ui('source-compare-overlay').innerText()).includes(expected));
    await ui('source-compare-close-btn').click();
  }
  await page.close();
}

const browser = await chromium.launch({ executablePath, headless: true });
try {
  await exerciseLaunchpad(browser);
  const page = await browser.newPage({ viewport: { width: 1480, height: 920 } });
  trackBrowserErrors(page);
  page.on('request', (req) => {
    if (req.url().includes('/api/workbench/jobs/') && req.url().endsWith('/events')) {
      sseEventRequests += 1;
    }
  });

  await page.goto(`${BASE_URL}/?project=${encodeURIComponent(PROJECT_ID)}`, { waitUntil: 'networkidle' });
  await page.waitForSelector('[data-testid="manga-canvas-stage"]', { timeout: 10000 });
  await page.waitForSelector('[data-testid="studio-mode-toggle"]', { timeout: 10000 });
  await page.waitForSelector('[data-testid="page-qa-health-bar"]', { timeout: 10000 });
  await page.waitForSelector('[data-testid="panel-visual-qa-card"]', { timeout: 10000 });

  // 1. Verify Easy Mode default UX (hides intimidating raw diffusion knobs behind collapsible drawer!) & zero overflow at 1480x920
  const overflow1480 = await page.evaluate(() => ({
    scrollW: document.documentElement.scrollWidth,
    clientW: document.documentElement.clientWidth,
  }));
  if (overflow1480.scrollW > overflow1480.clientW + 2) {
    throw new Error(`Horizontal overflow at 1480x920: ${JSON.stringify(overflow1480)}`);
  }
  await page.waitForSelector('[data-testid="easy-advanced-params-toggle"]', { timeout: 5000 });
  if (await page.locator('[data-testid="inspector-architecture-select"]').isVisible()) {
    throw new Error('Easy Mode leaked raw Architecture selector before expanding Advanced drawer!');
  }

  // 1a. Milestone 7 ("PROJECT 2100"): Ambient Canvas Backdrop, Liquid Spring Pill, Cursor Glow Optics & Ctrl+K Command Deck
  const ambientInfo = await page.evaluate(() => {
    const el = document.querySelector('[data-testid="ambient-canvas-backdrop"]');
    if (!el) return null;
    const cs = getComputedStyle(el);
    return {
      pointerEvents: cs.pointerEvents,
      palette: el.getAttribute('data-ambient-palette'),
    };
  });
  if (!ambientInfo || ambientInfo.pointerEvents !== 'none') {
    throw new Error(`Project 2100 ambient-canvas-backdrop invalid: ${JSON.stringify(ambientInfo)}`);
  }
  await page.waitForSelector('[data-testid="studio-mode-toggle"] [data-testid="liquid-pill-indicator"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="quantum-canvas-field"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="director-timeline-strip"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="ai-director-orb"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="sound-toggle-btn"]', { timeout: 4000 });
  await page.click('[data-testid="sound-toggle-btn"]');
  await page.click('[data-testid="sound-toggle-btn"]');
  // Cinema Zen Focus Mode toggle (Tab or Dock button)
  await page.click('[data-testid="canvas-zen-mode-btn"]');
  await page.waitForTimeout(120);
  if (await page.locator('header').isVisible()) {
    throw new Error('Cinema Zen Focus Mode failed to hide TopBar');
  }
  await page.click('[data-testid="canvas-zen-mode-btn"]');
  await page.waitForSelector('header', { timeout: 3000 });

  // Cursor-tracked glow optics on [data-glow-card]
  const qaCardBox = await page.locator('[data-testid="panel-visual-qa-card"]').boundingBox();
  if (qaCardBox) {
    await page.mouse.move(qaCardBox.x + qaCardBox.width * 0.35, qaCardBox.y + qaCardBox.height * 0.4);
    await page.waitForTimeout(80);
    const glowTelemetry = await page.evaluate(() => {
      const el = document.querySelector('[data-testid="panel-visual-qa-card"]');
      if (!el) return null;
      return {
        active: el.getAttribute('data-glow-active'),
        mx: el.style.getPropertyValue('--mx'),
        my: el.style.getPropertyValue('--my'),
      };
    });
    if (!glowTelemetry || glowTelemetry.active !== '1' || !glowTelemetry.mx) {
      throw new Error(`Project 2100 cursor glow optics failed to track pointer: ${JSON.stringify(glowTelemetry)}`);
    }
  }

  // Ctrl+K Spatial Command Deck + fuzzy search + Escape + TopBar ⌘K button
  await page.keyboard.press('Control+k');
  await page.waitForSelector('[data-testid="command-palette-modal"]', { timeout: 4000 });
  await page.fill('[data-testid="command-palette-input"]', '阅读');
  await page.waitForSelector('[data-testid="command-item-act-reader"]', { timeout: 3000 });
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('Escape');
  await page.waitForTimeout(140);
  if (await page.locator('[data-testid="command-palette-modal"]').isVisible()) {
    throw new Error('CommandPaletteModal failed to close on Escape');
  }
  await page.click('[data-testid="topbar-cmdk-btn"]');
  await page.waitForSelector('[data-testid="command-palette-modal"]', { timeout: 4000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(140);

  // 1b. Verify '?' Keyboard Shortcuts Modal + 4-Stop Spotlight Tour + Escape dismissal + zoom hotkeys 1/2/3
  await page.keyboard.press('?');
  await page.waitForSelector('[data-testid="shortcuts-modal"]', { timeout: 4000 });
  await page.click('[data-testid="shortcuts-relaunch-tour-btn"]');
  await page.waitForSelector('[data-testid="spotlight-tour-card"]', { timeout: 4000 });
  await page.click('[data-testid="spotlight-tour-next-btn"]');
  await page.click('[data-testid="spotlight-tour-next-btn"]');
  await page.click('[data-testid="spotlight-tour-next-btn"]');
  await page.click('[data-testid="spotlight-tour-finish-btn"]');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="spotlight-tour-card"]').isVisible()) {
    throw new Error('SpotlightTourOverlay failed to close on finish');
  }
  await page.keyboard.press('?');
  await page.waitForSelector('[data-testid="shortcuts-modal"]', { timeout: 4000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="shortcuts-modal"]').isVisible()) {
    throw new Error('ShortcutsModal failed to close on Escape');
  }
  await page.keyboard.press('2');
  await page.keyboard.press('3');
  await page.keyboard.press('1');

  // 1b2. Milestone 2: Full-Book Storyboard Filmstrip Wall (G) + Whole-Book QA + Floating Character Reference Pinboard (R)
  await page.keyboard.press('g');
  await page.waitForSelector('[data-testid="filmstrip-wall-modal"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="filmstrip-page-card-1"]', { timeout: 4000 });
  // Project 2100: Verify 3D Holographic Tilt Optics on Filmstrip Card
  const tiltBox = await page.locator('[data-testid="filmstrip-page-card-1"]').boundingBox();
  if (tiltBox) {
    await page.mouse.move(tiltBox.x + tiltBox.width * 0.22, tiltBox.y + tiltBox.height * 0.22);
    await page.waitForTimeout(90);
    const tiltTelemetry = await page.evaluate(() => {
      const el = document.querySelector('[data-testid="filmstrip-page-card-1"]');
      if (!el) return null;
      return {
        active: el.getAttribute('data-tilt-active'),
        rx: el.style.getPropertyValue('--rx'),
        ry: el.style.getPropertyValue('--ry'),
      };
    });
    if (!tiltTelemetry || tiltTelemetry.active !== '1' || !tiltTelemetry.rx || !tiltTelemetry.ry) {
      throw new Error(`Project 2100 3D tilt optics failed on filmstrip card: ${JSON.stringify(tiltTelemetry)}`);
    }
  }
  await page.click('[data-testid="filmstrip-run-project-qa-btn"]');
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="filmstrip-overall-score"]');
      return el && el.textContent && el.textContent.includes('全书均分');
    },
    { timeout: 10000 },
  );
  await page.getByTestId('filmstrip-wall-modal').getByTestId('qa-review-items').waitFor({ timeout: 8000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="filmstrip-wall-modal"]').isVisible()) {
    throw new Error('FilmstripWallModal failed to close on Escape');
  }

  await page.keyboard.press('r');
  await page.waitForSelector('[data-testid="character-pinboard-dock"]', { timeout: 4000 });
  const overflowWithPinboard = await page.evaluate(() => ({
    scrollW: document.documentElement.scrollWidth,
    clientW: document.documentElement.clientWidth,
  }));
  if (overflowWithPinboard.scrollW > overflowWithPinboard.clientW + 2) {
    throw new Error(`Horizontal overflow with CharacterPinboardDock open: ${JSON.stringify(overflowWithPinboard)}`);
  }
  await page.keyboard.press('r');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="character-pinboard-dock"]').isVisible()) {
    throw new Error('CharacterPinboardDock failed to toggle off on R');
  }

  // 1b3. Milestone 3 + Wave B Rank #3 + Milestone 5 (#93): Immersive Manga Reader (V) — Living Motion Manga Panels + Spread / Single / Webtoon / Dynamic Animatic + gflow dry-run drawer + Escape
  await page.keyboard.press('v');
  await page.waitForSelector('[data-testid="manga-reader-modal"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="reader-spread-stage"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="reader-living-panels-toggle"]', { timeout: 4000 });
  await page.click('[data-testid="reader-living-panels-toggle"]');
  await page.click('[data-testid="reader-living-panels-toggle"]');
  await page.click('[data-testid="reader-mode-single"]');
  await page.waitForSelector('[data-testid="reader-single-stage"]', { timeout: 4000 });
  await page.click('[data-testid="reader-mode-webtoon"]');
  await page.waitForSelector('[data-testid="reader-webtoon-stage"]', { timeout: 4000 });
  await page.click('[data-testid="reader-mode-animatic"]');
  await page.waitForSelector('[data-testid="reader-animatic-stage"]', { timeout: 6000 });
  await page.waitForSelector('[data-testid="animatic-play-btn"]', { timeout: 5000 });
  await page.click('[data-testid="animatic-aspect-toggle"]');
  await page.click('[data-testid="animatic-play-btn"]');
  await page.waitForTimeout(150);
  await page.click('[data-testid="animatic-play-btn"]');
  // Milestone 5: Single-shot gflow cloud video upgrade drawer (DRY-RUN quote ONLY — NEVER confirm_spend!)
  await page.click('[data-testid="reader-gflow-upgrade-btn"]');
  await page.waitForSelector('[data-testid="reader-gflow-drawer"]', { timeout: 5000 });
  await page.click('[data-testid="gflow-preview-quote-btn"]');
  await page.waitForSelector('[data-testid="gflow-confirm-spend-box"]', { timeout: 25000 });
  await page.click('[data-testid="gflow-cancel-quote-btn"]');
  // First Escape closes ONLY the gflow drawer, keeping Reader open!
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="reader-gflow-drawer"]').isVisible()) {
    throw new Error('Milestone 5: Escape did not close reader-gflow-drawer');
  }
  if (!(await page.locator('[data-testid="manga-reader-modal"]').isVisible())) {
    throw new Error('Milestone 5: Escape on reader-gflow-drawer wrongly closed MangaReaderModal');
  }
  await page.click('[data-testid="reader-mode-spread"]');
  await page.click('[data-testid="reader-edit-page-btn"]');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="manga-reader-modal"]').isVisible()) {
    throw new Error('MangaReaderModal failed to close on Edit Page in Canvas');
  }
  await page.keyboard.press('v');
  await page.waitForSelector('[data-testid="manga-reader-modal"]', { timeout: 4000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="manga-reader-modal"]').isVisible()) {
    throw new Error('MangaReaderModal failed to dismiss on Escape');
  }

  // 1b4. Milestone 5 + Round 10 P1 guard: TopBar GPU VRAM Guard Pill + Popover (z-index > LiveProgressDrawer z-40!) + 1-Click Release + Auto-Release Policy + Studio Doctor VRAM button
  const topHeaderZ = await page.evaluate(() => Number(getComputedStyle(document.querySelector('header')).zIndex || 0));
  if (topHeaderZ < 45) {
    throw new Error(`Round 10 P1 regression: TopBar header z-index (${topHeaderZ}) must be >= 45 so VRAM/Doctor popovers stay above LiveProgressDrawer (z-40)!`);
  }
  await page.click('[data-testid="vram-status-btn"]');
  await page.waitForSelector('[data-testid="vram-status-popover"]', { timeout: 5000 });
  await page.click('[data-testid="vram-release-btn"]');
  await page.waitForTimeout(300);
  await page.selectOption('[data-testid="vram-idle-timeout-select"]', '60');
  await page.waitForTimeout(200);
  await page.selectOption('[data-testid="vram-idle-timeout-select"]', '120');
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);
  await page.click('[data-testid="engine-status-btn"]');
  await page.waitForSelector('[data-testid="doctor-vram-release-btn"]', { timeout: 5000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);

  // 1c. Verify 4-Domain Visual QA (Page + Panel) & 5-Format Publishing Export Modal (Flagship MP4 + AI Voiceover + gflow dry-run + PDF / Webtoon PNG / CBZ / HTML5)
  await page.click('[data-testid="page-qa-run-btn"]');
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="panel-qa-score-pill"]');
      return el && el.textContent && /\d+\s*分/.test(el.textContent);
    },
    { timeout: 8000 },
  );
  for (const card of ['page-qa-health-bar', 'panel-visual-qa-card']) {
    const review = page.getByTestId(card).getByTestId('qa-review-items');
    await review.waitFor({ timeout: 8000 });
    assert.match(await review.innerText(), /待人工抽检项/);
    assert.doesNotMatch(await page.getByTestId(card).innerText(), /可直接用于发布/);
  }
  await page.click('[data-testid="open-export-modal-btn"]');
  await page.waitForSelector('[data-testid="export-publish-modal"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="export-card-animatic-mp4"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="mp4-mode-living_manga"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="mp4-toggle-auto-hero"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="mp4-living-summary-bar"]', { timeout: 4000 });
  await page.click('[data-testid="mp4-auto-assign-living-btn"]');
  await page.waitForTimeout(350);
  // Project 2100 Round 2 + Milestone 8: Expand Built-in Procedural BGM Wave Orb & Comic SFX Soundboard Drawer
  await page.click('[data-testid="mp4-mastering-drawer-toggle"]');
  await page.waitForSelector('[data-testid="bgm-wave-orb"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="sfx-soundboard-card"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="mp4-toggle-sfx"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="bgm-preset-pill-sunset_melancholy"]', { timeout: 4000 });
  await page.click('[data-testid="bgm-preset-pill-sunset_melancholy"]');
  await page.click('[data-testid="mp4-mastering-drawer-toggle"]');
  await page.click('[data-testid="mp4-mode-panel_cinematic"]');
  await page.click('[data-testid="mp4-mode-living_manga"]');
  await page.click('[data-testid="mp4-aspect-9x16"]');
  await page.click('[data-testid="mp4-aspect-16x9"]');
  await page.click('[data-testid="animatic-voice-casting-toggle"]');
  await page.waitForSelector('[data-testid="animatic-voice-casting-drawer"]', { timeout: 5000 });
  await page.click('[data-testid="export-gflow-drawer-toggle"]');
  await page.waitForSelector('[data-testid="gflow-upgrade-panel"]', { timeout: 5000 });
  await page.waitForLoadState('networkidle');
  const quoteResponse = page.waitForResponse((r) => r.url().endsWith('/animatic/beat-gflow-video'), { timeout: 25000 });
  await page.click('[data-testid="gflow-preview-quote-btn"]');
  const quote = await quoteResponse;
  assert.equal(quote.request().postDataJSON().confirm_spend, false);
  assert.ok(quote.ok(), 'Dry-run preview failed: ' + quote.status());
  await page.waitForSelector('[data-testid="gflow-confirm-spend-box"]', { timeout: 25000 });
  await page.click('[data-testid="gflow-cancel-quote-btn"]');
  await page.waitForSelector('[data-testid="export-language-select"]');
  await page.waitForSelector('[data-testid="export-card-pdf"]');
  await page.waitForSelector('[data-testid="export-card-webtoon"]');
  await page.waitForSelector('[data-testid="export-card-cbz"]');
  await page.waitForSelector('[data-testid="export-card-animatic"]');
  await page.getByTestId('export-language-select').selectOption('en');
  await page.getByTestId('export-language-warning').waitFor();
  let exportPrompt = '';
  page.once('dialog', async (dialog) => { exportPrompt = dialog.message(); await dialog.dismiss(); });
  await page.getByTestId('export-run-pdf-btn').click();
  await page.getByTestId('export-run-pdf-btn').waitFor();
  await page.waitForFunction(() => !document.querySelector('[data-testid="export-run-pdf-btn"]').disabled);
  assert.match(exportPrompt, /EN 版尚未确认可发布/);
  await page.getByTestId('export-language-warning').getByRole('button').click();
  await page.click('[data-testid="export-run-all-btn"]');
  await page.waitForSelector('[data-testid="export-download-pdf-link"]', { timeout: 90000 });
  await page.waitForSelector('[data-testid="export-download-webtoon-link"]', { timeout: 15000 });
  await page.waitForSelector('[data-testid="export-download-cbz-link"]', { timeout: 15000 });
  await page.waitForSelector('[data-testid="export-download-animatic-link"]', { timeout: 15000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);

  // 1d. Verify Easy Mode 5-Step Journey Stepper + Pro Style Presets Grid
  await page.click('[data-testid="workspace-mode-pipeline"]');
  await page.waitForSelector('[data-testid="easy-5step-stepper"]', { timeout: 6000 });
  for (const idx of [1, 2, 3, 4, 5]) {
    await page.waitForSelector(`[data-testid="easy-step-btn-${idx}"]`, { timeout: 4000 });
  }
  await page.waitForSelector('[data-testid="pro-style-presets-grid"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="step1-easy-advanced-toggle"]', { timeout: 4000 });
  await page.click('[data-testid="workspace-mode-canvas"]');
  await page.waitForSelector('[data-testid="manga-canvas-stage"]', { timeout: 6000 });

  // 1e. Seamless Toggle Easy -> Pro Studio Mode for full precision verification
  await page.click('[data-testid="studio-mode-pro"]');
  await page.waitForSelector('[data-testid="inspector-architecture-select"]', { timeout: 10000 });

  // 2. Verify all 5 ComfyUI architectures in RightInspector (Pro Mode)
  const archValues = await page.locator('[data-testid="inspector-architecture-select"] option').evaluateAll((els) =>
    els.map((el) => el.value),
  );
  for (const requiredArch of ['anima', 'moss_image', 'sdxl', 'flux', 'custom']) {
    if (!archValues.includes(requiredArch)) {
      throw new Error(`Missing architecture '${requiredArch}' in RightInspector: ${archValues}`);
    }
  }
  await page.waitForSelector('[data-testid="inspector-pop-out-toggle"]');
  await page.waitForSelector('[data-testid="inspector-bg-focus-slider"]');

  // 3. Switch provider ComfyUI -> External API -> ComfyUI (must reset model, show API card, and have ZERO AGY option!)
  if ((await page.locator('[data-testid="inspector-provider-agy_image_generator"]').count()) !== 0) {
    throw new Error('Removed AGY image-generator provider button is still rendered in RightInspector!');
  }
  await page.click('[data-testid="inspector-provider-external_api"]');
  await page.waitForSelector('[data-testid="inspector-external-api-card"]');
  await page.click('[data-testid="inspector-provider-comfyui"]');
  await page.waitForSelector('[data-testid="inspector-architecture-select"]');
  const modelAfterSwitch = await page.locator('[data-testid="inspector-model-select"]').inputValue();
  if (modelAfterSwitch.startsWith('agy-') || modelAfterSwitch.startsWith('gemini-') || modelAfterSwitch.startsWith('gpt-')) {
    throw new Error(`Provider switch left incompatible model in ComfyUI dropdown: ${modelAfterSwitch}`);
  }

  // 4. QA-R1-01 + QA-R1-06 + Milestone 4 Wave A Rank #5: Regenerate -> versions strip + A/B Compare + Visual Director Chips!
  await page.click('[data-testid="regen-t2i-btn"]');
  await page.waitForTimeout(900);
  const rootStillMounted = await page.locator('[data-testid="manga-canvas-stage"]').isVisible();
  if (!rootStillMounted) {
    throw new Error('White-screen crash occurred after panel regenerate!');
  }
  await page.waitForSelector('[data-testid="inspector-ab-compare-btn"]', { timeout: 6000 });
  await page.click('[data-testid="inspector-ab-compare-btn"]');
  await page.waitForSelector('[data-testid="qa-before-after-modal"]', { timeout: 6000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="qa-before-after-modal"]').isVisible()) {
    throw new Error('A/B Version Compare modal failed to dismiss on Escape');
  }
  // Visual Director Chips (Shot / Angle / Lighting / Emotion) + Milestone 8 2.5D Living Panel Quick Card
  await page.waitForSelector('[data-testid="director-chips-card"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="living-panel-card"]', { timeout: 5000 });
  await page.click('[data-testid="living-mode-living_fx"]');
  await page.waitForSelector('[data-testid="living-fx-presets-grid"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="layer-depth-mini-preview"]', { timeout: 5000 });
  await page.click('[data-testid="living-preset-frame_break_pop"]');
  await page.waitForTimeout(150);
  await page.click('[data-testid="living-preset-atmosphere_depth"]');
  await page.waitForSelector('[data-testid="living-atmosphere-flavors"]', { timeout: 4000 });
  await page.waitForTimeout(150);
  await page.click('[data-testid="living-mode-static"]');
  await page.waitForTimeout(150);

  // Milestone 10 (#306): Style Lock v2 Studio Card (Anchor + 4 Shields + 0-VRAM Audit + Ink-Protected Harmonizer)
  await page.waitForSelector('[data-testid="style-lock-studio-card"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="panel-style-lock-badges"]', { timeout: 5000 });
  await page.click('[data-testid="style-lock-auto-pick-btn"]');
  await page.waitForTimeout(250);
  await page.route('**/style-coherence-audit', async (route) => {
    const response = await route.fetch();
    const audit = await response.json();
    if (!audit.outliers.length) {
      audit.outliers = ['P0', 'P1'].map((severity, index) => ({
        severity, panel_id: 'p1_' + (index + 1), page: 1, drift_sigma: 2, flags: [],
      }));
    }
    await route.fulfill({ response, json: audit });
  }, { times: 1 });
  await page.click('[data-testid="style-lock-run-audit-btn"]');
  await page.waitForSelector('[data-testid="style-lock-coherence-score"]', { timeout: 10000 });
  const outliers = await page.getByTestId('style-lock-outliers-list').innerText();
  assert.doesNotMatch(outliers, /P[012]\s*P\d+/);
  assert.match(outliers, /高优先|待复核/);
  assert.match(outliers, /第 1 页/);
  assert.match(outliers, /格 #\d/);
  await page.click('[data-testid="style-lock-harmonize-apply-btn"]');
  await page.waitForTimeout(300);
  await page.click('[data-testid="style-lock-harmonize-revert-btn"]');
  await page.waitForTimeout(250);

  // R5 Commercial Polish (0-VRAM apply + revert REST & UI round-trip)
  await page.waitForSelector('[data-testid="style-lock-polish-section"]', { timeout: 5000 });
  const polishApplyRes = page.waitForResponse((r) => r.url().includes('/polish') && r.request().method() === 'POST');
  await page.click('[data-testid="style-lock-polish-apply-btn"]');
  const polishApplyJson = await (await polishApplyRes).json();
  assert.equal(polishApplyJson.ok, true);
  if (polishApplyJson.has_backup) {
    await page.waitForSelector('[data-testid="style-lock-polish-backup-badge"]', { timeout: 5000 });
  }
  const polishRevertRes = page.waitForResponse((r) => r.url().includes('/polish') && r.request().method() === 'POST');
  await page.click('[data-testid="style-lock-polish-revert-btn"]');
  const polishRevertJson = await (await polishRevertRes).json();
  assert.equal(polishRevertJson.ok, true);
  assert.equal(polishRevertJson.reverted, true);
  await page.waitForTimeout(200);

  // R6 WYSIWYG Frontend Vertical Atomic Code Parity (PR3-7150 / RX-78-2 / v2.0 never break across columns!)
  const verticalParity = await page.evaluate(() => {
    const fn = window.__mfLayoutVerticalColumns;
    if (typeof fn !== 'function') return null;
    return {
      pr3: fn('PR3-71 50家庭型机器人', 8),
      rx: fn('型号RX-78-2版本v2.0启动', 8),
    };
  });
  assert.ok(verticalParity, 'Expected __mfLayoutVerticalColumns helper exposed on live canvas');
  assert.ok(verticalParity.pr3.flat().includes('PR3-7150'), `PR3-7150 split in canvas: ${JSON.stringify(verticalParity.pr3)}`);
  assert.ok(verticalParity.rx.flat().includes('RX-78-2'), `RX-78-2 split in canvas: ${JSON.stringify(verticalParity.rx)}`);
  assert.ok(verticalParity.rx.flat().includes('v2.0'), `v2.0 split in canvas: ${JSON.stringify(verticalParity.rx)}`);

  await page.locator('[data-testid^="director-chip-"]').first().click();
  await page.click('[data-testid="director-axis-lighting"]');
  await page.locator('[data-testid^="director-chip-"]').first().click();
  await page.click('[data-testid="director-chips-apply-btn"]');
  await page.waitForTimeout(350);

  // 5. Verify MOSS-Image auto-defaults in RightInspector when switching architecture -> moss_image -> anima
  await page.selectOption('[data-testid="inspector-architecture-select"]', 'moss_image');
  await page.waitForTimeout(150);
  const mossModelVal = await page.locator('[data-testid="inspector-model-select"]').inputValue();
  if (mossModelVal !== 'moss_image_sft_int8_convrot.safetensors') {
    throw new Error(`Expected MOSS-Image auto-default model, got '${mossModelVal}'`);
  }
  await page.selectOption('[data-testid="inspector-architecture-select"]', 'anima');

  // 6. UX-R1-09 + QA-R1-12 + UX-R2-01 + v2.0 Feature 1 + QA-V2-R1/R2 + v3.0 BB-UX-R1-01/03/04 & BB-QA-R1-02: Pro InpaintModal full check!
  // First add a speech bubble so we can assert Ctrl+Z inside InpaintModal NEVER leaks to background Canvas!
  await page.click('[data-testid="rail-add-speech"]');
  await page.waitForSelector('[data-testid="bubble-text-input"]');
  const initialBubbleText = await page.locator('[data-testid="bubble-text-input"]').inputValue();
  // Also test directional speech tail selector (BB-UX-R1-15)
  await page.click('[data-testid="bubble-tail-dir-bl"]');
  await page.click('[data-testid="inspector-tab-params"]');

  // BB-QA-R1-01 + BB-UX-R1-02: Double-click inline bubble editing check (verify contrast + typing all chars + Escape commits!)
  const stageBoxForDbl = await page.locator('[data-testid="manga-canvas-stage"]').boundingBox();
  if (stageBoxForDbl) {
    // Trigger inline edit via direct dblclick on active bubble center from scene JSON
    const sceneResp = await fetch(`${BASE_URL}/api/workbench/projects/${PROJECT_ID}/pages/1/scene`);
    const sceneJson = await sceneResp.json();
    const lastB = sceneJson.scene.bubbles[sceneJson.scene.bubbles.length - 1];
    if (lastB) {
      // Canvas fits page centered in stageBoxForDbl; locate bubble via Fabric viewport coords isn't needed if we double-click near top-right speech anchor
      const cw = sceneJson.scene.canvas_width || 1240;
      const ch = sceneJson.scene.canvas_height || 1754;
      const z = Math.max(0.15, Math.min(1.2, Math.min((stageBoxForDbl.width - 56) / cw, (stageBoxForDbl.height - 82) / ch)));
      const tx = (stageBoxForDbl.width - cw * z) / 2;
      const ty = Math.max(20, (stageBoxForDbl.height - ch * z) / 2 - 12);
      const bx = stageBoxForDbl.x + tx + lastB.x * z;
      const by = stageBoxForDbl.y + ty + lastB.y * z;
      await page.mouse.dblclick(bx, by);
      await page.waitForSelector('[data-testid="inline-bubble-editor"]', { timeout: 3000 });
      const inlineStyles = await page.locator('[data-testid="inline-bubble-editor"]').evaluate((el) => {
        const cs = getComputedStyle(el);
        return { color: cs.color, bg: cs.backgroundColor };
      });
      if (inlineStyles.color === inlineStyles.bg || inlineStyles.color !== 'rgb(17, 17, 17)') {
        throw new Error(`BB-UX-R1-02 regression: Bad inline bubble editor contrast (${JSON.stringify(inlineStyles)})`);
      }
      await page.keyboard.type('你好世界');
      await page.keyboard.press('Escape');
      await page.waitForTimeout(200);
      await page.click('[data-testid="inspector-tab-lettering"]');
      const committedVal = await page.locator('[data-testid="bubble-text-input"]').inputValue();
      if (committedVal !== '你好世界') {
        throw new Error(`BB-QA-R1-01 regression: Inline typing corrupted or lost on Escape! got='${committedVal}'`);
      }
      await page.click('[data-testid="inspector-tab-params"]');
    }
  }

  // Milestone 2 + #63 P2 #4: Canvas Floating Bubble Quick-Toolbar + 8-Way Tail Compass (Escape dismissal) + RightInspector 8-way sync + 1-Click Smart Anti-Face Bubble Layout
  await page.waitForSelector('[data-testid="bubble-quick-toolbar"]', { timeout: 4000 });
  await page.click('[data-testid="bubble-quick-style-shout"]');
  await page.click('[data-testid="bubble-compass-toggle"]');
  await page.waitForSelector('[data-testid="bubble-compass-grid"]', { timeout: 3000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(100);
  if (await page.locator('[data-testid="bubble-compass-grid"]').isVisible()) {
    throw new Error('#63 P2 #4 regression: Bubble 8-Way Compass did not close on Escape');
  }
  await page.click('[data-testid="bubble-compass-toggle"]');
  await page.waitForSelector('[data-testid="bubble-compass-grid"]', { timeout: 3000 });
  await page.click('[data-testid="bubble-compass-dir-t"]');
  await page.click('[data-testid="inspector-tab-lettering"]');
  await page.waitForSelector('[data-testid="bubble-tail-dir-t"]', { timeout: 3000 });
  const inspDirTClass = await page.locator('[data-testid="bubble-tail-dir-t"]').getAttribute('class');
  if (!inspDirTClass || !inspDirTClass.includes('bg-indigo-600')) {
    throw new Error(`RightInspector 8-way tail direction did not sync with compass 't': class='${inspDirTClass}'`);
  }
  // Milestone 4 Wave B Rank #4: Multi-Language Global Localization (中 -> EN -> 中 lossless round-trip!)
  await page.waitForSelector('[data-testid="lettering-language-card"]', { timeout: 4000 });
  await page.click('[data-testid="open-localization-modal-btn"]');
  await page.waitForSelector('[data-testid="localization-modal"]', { timeout: 5000 });
  await page.click('[data-testid="loc-target-en"]');
  let draftPrompt = '';
  page.once('dialog', async (dialog) => { draftPrompt = dialog.message(); await dialog.accept(); });
  await page.click('[data-testid="loc-run-translate-btn"]');
  await page.waitForFunction(
    () => {
      const enBtn = document.querySelector('[data-testid="loc-switch-active-en"]');
      return enBtn && enBtn.className.includes('studio-badge-emerald');
    },
    { timeout: 12000 },
  );
  assert.match(draftPrompt, /未校对/);
  const quality = page.getByTestId('loc-quality');
  assert.match(await quality.innerText(), /已填充 [1-9]\d*\/\d+/);
  assert.match(await quality.innerText(), /已校对 0\/\d+/);
  assert.equal(await quality.locator('.studio-badge-emerald').count(), 0);
  assert.match(await page.getByTestId('loc-risk-en').innerText(), /离线草稿/);
  assert.match(await page.getByTestId('loc-risk-en').innerText(), /离线回退/);
  const firstTranslation = await page.locator('[data-testid^="loc-row-"]').first().innerText();
  assert.ok(firstTranslation.includes('离线草稿') && firstTranslation.includes('待审'));
  await page.click('[data-testid="loc-switch-active-zh"]');
  await page.waitForFunction(
    () => {
      const zhBtn = document.querySelector('[data-testid="loc-switch-active-zh"]');
      return zhBtn && zhBtn.className.includes('studio-badge-emerald');
    },
    { timeout: 8000 },
  );
  let switchPrompt = '';
  page.once('dialog', async (dialog) => { switchPrompt = dialog.message(); await dialog.dismiss(); });
  await page.getByTestId('loc-switch-active-en').click();
  assert.match(switchPrompt, /尚未确认可发布/);
  assert.equal(await page.getByTestId('loc-switch-active-zh').getAttribute('aria-pressed'), 'true');
  const row = page.locator('[data-testid^="loc-row-"]').first();
  await row.locator('textarea').fill('The last train leaves at dawn.');
  await row.getByRole('button', { name: '保存校对' }).click();
  await row.getByText('人工校对', { exact: true }).waitFor({ timeout: 7000 });
  assert.match(await quality.innerText(), /已校对 1\//);
  assert.doesNotMatch(await row.innerText(), /待审/);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="localization-modal"]').isVisible()) {
    throw new Error('LocalizationModal failed to dismiss on Escape');
  }

  // Milestone 4 Wave A Rank #1: Manga Visual Juice Studio (Panel FX + Styled SFX + Vector Emotion Sticker)
  await page.waitForSelector('[data-testid="visual-juice-studio-card"]', { timeout: 4000 });
  await page.click('[data-testid="panel-fx-toggle-focus_lines"]');
  await page.waitForTimeout(350);
  await page.click('[data-testid="sticker-add-sweat_drop"]');
  await page.waitForTimeout(350);
  await page.click('[data-testid="sfx-preset-impact_red"]');
  await page.waitForSelector('[data-testid="bubble-quick-sfx-bar"]', { timeout: 4000 });
  await page.click('[data-testid="bubble-quick-sfx-gold_shock"]');

  // Milestone 4 Wave A Rank #2 & #5 + Milestone 9: Layout Director Popover (Mood + Diagonal Polygon Koma-wari Templates) & Named History Timeline Popover
  await page.click('[data-testid="canvas-layout-director-btn"]');
  await page.waitForSelector('[data-testid="layout-director-popover"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="layout-cat-koma_diagonal"]', { timeout: 4000 });
  await page.click('[data-testid="layout-cat-koma_diagonal"]');
  await page.waitForSelector('[data-testid="layout-template-trapezoid_shock_5p"]', { timeout: 4000 });
  const diagPolyCount = await page
    .locator('[data-testid="layout-template-trapezoid_shock_5p"] svg polygon')
    .count();
  if (diagPolyCount < 5) {
    throw new Error(`Expected >=5 SVG <polygon> elements on trapezoid_shock_5p preview, got ${diagPolyCount}`);
  }
  await page.click('[data-testid="layout-cat-all"]');
  await page.click('[data-testid="mood-pill-flashback"]');
  await page.waitForTimeout(350);
  await page.click('[data-testid="mood-pill-present"]');
  await page.waitForTimeout(350);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="layout-director-popover"]').isVisible()) {
    throw new Error('LayoutDirectorPopover failed to close on Escape');
  }
  await page.click('[data-testid="canvas-history-btn"]');
  await page.waitForSelector('[data-testid="canvas-history-popover"]', { timeout: 4000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="canvas-history-popover"]').isVisible()) {
    throw new Error('Canvas History Timeline popover failed to close on Escape');
  }

  await page.click('[data-testid="inspector-tab-params"]');
  await page.click('[data-testid="bubble-quick-font-inc"]');
  await page.click('[data-testid="bubble-quick-orient-btn"]');
  await page.click('[data-testid="bubble-smart-layout-btn"]');
  await page.waitForFunction(
    () => {
      const btn = document.querySelector('[data-testid="bubble-smart-layout-btn"]');
      return btn && !btn.hasAttribute('disabled');
    },
    { timeout: 8000 },
  );

  // Verify TopBar clickable Engine Status Popover + Milestone 3 Studio Doctor + Escape dismissal (BB-UX-R1-05 + BB-UX-R2-02)
  await page.click('[data-testid="engine-status-btn"]');
  await page.waitForSelector('[data-testid="engine-status-popover"]');
  await page.waitForSelector('[data-testid="studio-doctor-panel"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="studio-doctor-health-badge"]', { timeout: 6000 });
  await page.waitForSelector('[data-testid="studio-doctor-check-comfyui_connection"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="studio-doctor-check-manga_fonts"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="studio-doctor-check-civitai_api_key"]', { timeout: 5000 });
  await page.click('[data-testid="engine-recheck-btn"]');
  await page.waitForFunction(
    () => {
      const btn = document.querySelector('[data-testid="engine-recheck-btn"]');
      return btn && !btn.hasAttribute('disabled');
    },
    { timeout: 8000 },
  );
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);
  if (await page.locator('[data-testid="engine-status-popover"]').isVisible()) {
    throw new Error('BB-UX-R2-02 regression: Escape did not close TopBar engine popover');
  }

  const sceneBeforeInpaint = await (await fetch(`${BASE_URL}/api/workbench/projects/${PROJECT_ID}/pages/1/scene`)).json();
  const bubblesCountBeforeInpaint = sceneBeforeInpaint.scene.bubbles.length;

  await page.click('[data-testid="open-inpaint-btn"]');
  await page.waitForSelector('[data-testid="inpaint-modal"]');
  await page.waitForSelector('[data-testid="inpaint-local-instruction"]');
  const toolbarBox = await page.locator('[data-testid="inpaint-brush-toolbar"]').boundingBox();
  if (toolbarBox && toolbarBox.height > 46) {
    throw new Error(`InpaintModal brush toolbar wrapped onto multiple lines: height=${toolbarBox.height}`);
  }
  // BB-UX-R1-03 + BB-QA-R1-02: Test '['/']' brush size, Space+drag pan (must NOT paint!), Ctrl+Z mask undo (must NOT leak to Canvas!), sticky eraser reset, & Escape!
  const brushBefore = await page.locator('[data-testid="inpaint-brush-size"]').innerText();
  await page.keyboard.press(']');
  const brushAfter = await page.locator('[data-testid="inpaint-brush-size"]').innerText();
  if (brushBefore === brushAfter) {
    throw new Error(`BB-UX-R1-03 regression: ']' hotkey did not change brush size (${brushBefore})`);
  }
  // QA-V2-R2-01 + BB-UX-R1-01: Switch to wide 1536x640 panel p1_2 -> assert 0px left/right clipping, Space+drag pan does NOT paint, then brush paints left 15%!
  await page.selectOption('[data-testid="inpaint-target-select"]', 'panel:p1_2');
  await page.waitForTimeout(250);
  const wideStageBox = await page.locator('[data-testid="inpaint-paint-viewport"]').boundingBox();
  const wideCanvasBox = await page.locator('[data-testid="inpaint-canvas-frame"]').boundingBox();
  if (!wideStageBox || !wideCanvasBox) {
    throw new Error('QA-V2-R2-01: Missing inpaint-paint-viewport or inpaint-canvas-frame boundingBox');
  }
  if (
    wideCanvasBox.x < wideStageBox.x - 1 ||
    wideCanvasBox.x + wideCanvasBox.width > wideStageBox.x + wideStageBox.width + 1
  ) {
    throw new Error(
      `QA-V2-R2-01 regression: Wide 1536x640 panel clipped! stage=${JSON.stringify(wideStageBox)} canvas=${JSON.stringify(wideCanvasBox)}`,
    );
  }
  // Hold Space + drag across canvas -> MUST pan without painting (mask stays 0.0%)!
  await page.keyboard.down('Space');
  await page.mouse.move(wideCanvasBox.x + wideCanvasBox.width * 0.5, wideCanvasBox.y + wideCanvasBox.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(wideCanvasBox.x + wideCanvasBox.width * 0.35, wideCanvasBox.y + wideCanvasBox.height * 0.5, { steps: 4 });
  await page.mouse.up();
  await page.keyboard.up('Space');
  await page.waitForTimeout(100);
  const covAfterSpacePan = await page.locator('[data-testid="inpaint-mask-coverage"]').innerText();
  if (!covAfterSpacePan.includes('0.0%')) {
    throw new Error(`BB-UX-R1-01 regression: Space+drag painted mask instead of panning! coverage=${covAfterSpacePan}`);
  }

  // Paint stroke at left 15% of the wide canvas and confirm mask coverage > 0%, then Ctrl+Z MUST undo mask back to 0.0%!
  await page.mouse.move(wideCanvasBox.x + wideCanvasBox.width * 0.12, wideCanvasBox.y + wideCanvasBox.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(wideCanvasBox.x + wideCanvasBox.width * 0.22, wideCanvasBox.y + wideCanvasBox.height * 0.5, { steps: 6 });
  await page.mouse.up();
  await page.waitForTimeout(150);
  const wideCovText = await page.locator('[data-testid="inpaint-mask-coverage"]').innerText();
  const wideCovMatch = wideCovText.match(/([\d.]+)%/);
  if (!wideCovMatch || parseFloat(wideCovMatch[1]) <= 0) {
    throw new Error(`QA-V2-R2-01 regression: Painting left 15% of wide panel produced zero mask coverage: ${wideCovText}`);
  }
  await page.keyboard.press('Control+z');
  await page.waitForTimeout(120);
  const covAfterUndo = await page.locator('[data-testid="inpaint-mask-coverage"]').innerText();
  if (!covAfterUndo.includes('0.0%')) {
    throw new Error(`BB-QA-R1-02 regression: Ctrl+Z inside InpaintModal did not undo mask stroke! coverage=${covAfterUndo}`);
  }

  // BB-UX-R1-04: Select Eraser, switch target back to panel:p1_1 -> tool MUST reset to brush!
  await page.click('[data-testid="inpaint-tool-eraser"]');
  await page.selectOption('[data-testid="inpaint-target-select"]', 'panel:p1_1');
  await page.waitForTimeout(200);
  const brushClassAfterReset = await page.locator('[data-testid="inpaint-tool-brush"]').getAttribute('class');
  if (!brushClassAfterReset || !brushClassAfterReset.includes('bg-rose-600')) {
    throw new Error(`BB-UX-R1-04 regression: Sticky eraser did not reset to brush on target switch!`);
  }

  // Test Escape closes InpaintModal AND background Canvas bubbles were NOT undone by Ctrl+Z!
  await page.keyboard.press('Escape');
  await page.waitForTimeout(200);
  if (await page.locator('[data-testid="inpaint-modal"]').isVisible()) {
    throw new Error('BB-QA-R1-04 regression: Escape did not close InpaintModal');
  }
  const sceneAfterInpaintEsc = await (await fetch(`${BASE_URL}/api/workbench/projects/${PROJECT_ID}/pages/1/scene`)).json();
  if (sceneAfterInpaintEsc.scene.bubbles.length !== bubblesCountBeforeInpaint) {
    throw new Error(
      `BB-QA-R1-02 regression: Ctrl+Z leaked from InpaintModal to background Canvas! before=${bubblesCountBeforeInpaint} after=${sceneAfterInpaintEsc.scene.bubbles.length} (initial='${initialBubbleText}')`,
    );
  }

  // Re-open InpaintModal for full custom-param inpaint + Compare check
  await page.click('[data-testid="open-inpaint-btn"]');
  await page.waitForSelector('[data-testid="inpaint-modal"]');
  await page.waitForTimeout(200);

  await page.click('[data-testid="inpaint-invert-btn"]');
  const covText = await page.locator('[data-testid="inpaint-mask-coverage"]').innerText();
  if (!covText.includes('100.0%')) {
    throw new Error(`Expected mask coverage 100.0% after invert on empty mask, got: ${covText}`);
  }
  // QA-V2-R1-09: 0.01-precision denoise input (0.58)
  await page.fill('[data-testid="inpaint-denoise-input"]', '0.58');
  await page.fill('[data-testid="inpaint-local-instruction"]', '改为微笑表情');
  await page.click('[data-testid="inpaint-crop-only-toggle"]');
  await page.click('[data-testid="inpaint-tab-params"]');
  await page.waitForSelector('[data-testid="inpaint-steps-input"]');
  // QA-V2-R1-02: Unchecking keepOriginalSize MUST NOT wipe painted mask!
  await page.click('[data-testid="inpaint-keep-size-toggle"]');
  await page.waitForTimeout(150);
  const covAfterToggle = await page.locator('[data-testid="inpaint-mask-coverage"]').innerText();
  if (!covAfterToggle.includes('100.0%')) {
    throw new Error(`QA-V2-R1-02 regression: Unchecking keepOriginalSize wiped mask! coverage=${covAfterToggle}`);
  }
  // QA-V2-R1-08: Clearing Seed input MUST NOT produce NaN console warnings!
  await page.fill('[data-testid="inpaint-seed-input"]', '');
  await page.fill('[data-testid="inpaint-seed-input"]', '424242');
  await page.fill('[data-testid="inpaint-steps-input"]', '19');
  await page.fill('[data-testid="inpaint-cfg-input"]', '6');
  await page.click('[data-testid="inpaint-lora-add-btn"]');
  const firstPaint = page.waitForResponse((r) => r.url().endsWith('/inpaint/run'));
  await page.click('[data-testid="inpaint-submit-btn"]');
  await page.waitForSelector('[data-testid="inpaint-compare-view"]', { timeout: 10000 });
  // UX-V2-R1-05: Compare mode replaces paint toolbar with compare-mode info bar
  await page.waitForSelector('[data-testid="inpaint-compare-toolbar"]');
  const protection = await page.getByTestId('inpaint-protection-result').innerText();
  assert.match(protection, /保护区像素偏差: 0/);
  assert.match(protection, /重绘选区占比 100%/);
  await page.getByTestId('inpaint-compare-toolbar').getByRole('button', { name: 'A 原图' }).click();
  await page.getByTestId('inpaint-compare-toolbar').getByRole('button', { name: 'B 重绘' }).click();
  await page.getByTestId('inpaint-compare-toolbar').getByRole('button', { name: 'A/B 对比' }).click();
  assert.equal(await page.getByTestId('inpaint-done-btn').innerText(), '应用此次重绘');
  const applied = await (await firstPaint).json();
  await page.click('[data-testid="inpaint-done-btn"]');

  // Check a real protected area, then discard this second pass back to the applied version.
  await page.getByTestId('open-inpaint-btn').click();
  const mask = page.getByTestId('inpaint-mask-canvas');
  await mask.waitFor();
  await page.getByTestId('inpaint-tool-rect').click();
  const box = await mask.boundingBox();
  await page.mouse.move(box.x + box.width * 0.35, box.y + box.height * 0.35);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.55, { steps: 5 });
  await page.mouse.up();
  await page.getByTestId('inpaint-local-instruction').fill('修正局部表情');
  await page.getByTestId('inpaint-submit-btn').click();
  await page.getByTestId('inpaint-protection-result').waitFor({ timeout: 10000 });
  const partial = await page.getByTestId('inpaint-protection-result').innerText();
  assert.match(partial, /保护区像素偏差: 0/);
  const ratio = Number(partial.match(/重绘选区占比 ([\d.]+)%/)?.[1]);
  assert.ok(ratio > 0 && ratio < 100, partial);
  const rollback = page.waitForResponse((r) => r.url().endsWith('/rollback'));
  await page.getByRole('button', { name: '放弃并保留原图' }).click({ timeout: 5000 });
  const restored = await (await rollback).json();
  assert.equal(restored.generation_params.active_version, applied.generation_params.active_version);
  await page.getByTestId('inpaint-brush-toolbar').waitFor();
  await page.keyboard.press('Escape');
  await page.getByTestId('inpaint-modal').waitFor({ state: 'hidden' });

  // 7. Theme Dark -> Light (verify VRAM pill + MP4 Export card in Light Theme too!) -> Dark
  await page.click('[data-testid="theme-toggle-btn"]');
  const themeLight = await page.evaluate(() => document.documentElement.getAttribute('data-theme'));
  if (themeLight !== 'light') throw new Error(`Expected light theme, got ${themeLight}`);
  await page.click('[data-testid="vram-status-btn"]');
  await page.waitForSelector('[data-testid="vram-status-popover"]', { timeout: 4000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(100);
  await page.click('[data-testid="theme-toggle-btn"]');

  // 8. Generate Wizard Modal (Starter Stories quickstart + 4 Commercial Comic-Redraw modes & fidelity slider + 5 architectures + SSE stability)
  await page.click('[data-testid="hero-generate-btn"]');
  await page.waitForSelector('[data-testid="generate-wizard-modal"]');
  // Milestone 6: Verify Comic-to-Manga Redraw tab 4 Commercial Modes + Fidelity slider, then return to Novel tab
  await page.click('[data-testid="wizard-mode-comic"]');
  await page.waitForSelector('[data-testid="wizard-redraw-modes-grid"]', { timeout: 4000 });
  await page.getByTestId('wizard-redraw-layout-mode').selectOption('recompose');
  await page.getByTestId('wizard-panels-per-page').waitFor();
  await page.waitForSelector('[data-testid="wizard-redraw-mode-webcomic_to_anime_color"]', { timeout: 3000 });
  await page.click('[data-testid="wizard-redraw-mode-bw_to_full_color"]');
  await page.waitForSelector('[data-testid="wizard-redraw-fidelity-slider"]', { timeout: 3000 });
  await page.click('[data-testid="wizard-mode-novel"]');
  await page.waitForSelector('[data-testid="wizard-pacing-mode-group"]', { timeout: 4000 });
  await page.click('[data-testid="wizard-pacing-lyrical"]');
  await page.click('[data-testid="wizard-pacing-auto"]');
  await page.waitForSelector('[data-testid="wizard-starter-story-starter_healing_scifi"]', { timeout: 4000 });
  await page.click('[data-testid="wizard-starter-story-starter_healing_scifi"]');
  const starterTitleVal = await page.locator('[data-testid="wizard-title-input"]').inputValue();
  const starterStoryVal = await page.locator('[data-testid="wizard-story-textarea"]').inputValue();
  if (!starterTitleVal.trim() || starterStoryVal.trim().length < 20) {
    throw new Error(`Starter story click failed to prefill wizard: title='${starterTitleVal}' storyLen=${starterStoryVal.length}`);
  }
  const wizArchValues = await page.locator('[data-testid="wizard-architecture-select"] option').evaluateAll((els) =>
    els.map((el) => el.value),
  );
  for (const requiredArch of ['anima', 'moss_image', 'sdxl', 'flux', 'custom']) {
    if (!wizArchValues.includes(requiredArch)) {
      throw new Error(`Missing architecture '${requiredArch}' in Wizard: ${wizArchValues}`);
    }
  }
  // R9 Style Templates selector inside GenerateWizardModal
  if ((await page.locator('[data-testid="wizard-style-templates-section"]').count()) > 0) {
    await page.click('[data-testid="wizard-style-cat-western_euro"]');
    await page.waitForSelector('[data-testid="wizard-style-tpl-american_superhero_comic"]', { timeout: 4000 });
    await page.click('[data-testid="wizard-style-tpl-american_superhero_comic"]');
    assert.equal(await page.locator('[data-testid="wizard-style-tpl-american_superhero_comic"]').getAttribute('aria-pressed'), 'true');
    await page.click('[data-testid="wizard-style-cat-all"]');
    await page.click('[data-testid="wizard-style-tpl-healing_watercolor_moss"]');
    assert.equal(await page.locator('[data-testid="wizard-style-tpl-healing_watercolor_moss"]').getAttribute('aria-pressed'), 'true');
  }
  await page.fill('[data-testid="wizard-title-input"]', 'SSE稳定测试');
  await page.fill('[data-testid="wizard-story-textarea"]', '林晓说道：「我们出发吧！」夜晚的星空格外明亮。');
  const manualPost = page.waitForRequest((req) => req.url().endsWith('/workbench/jobs') && req.method() === 'POST');
  await page.click('[data-testid="wizard-launch-btn"]');
  const manual = (await manualPost).postDataJSON();
  assert.equal(manual.story, '林晓说道：「我们出发吧！」夜晚的星空格外明亮。');
  assert.ok(!manual.source_path && !manual.chapter && !manual.chapter_range);
  if (manual.style_template_id !== undefined) {
    assert.equal(manual.style_template_id, 'healing_watercolor_moss');
  }
  await page.waitForSelector('[data-testid="live-progress-drawer"]', { timeout: 10000 });
  // UX-R2-02: Verify LiveProgressDrawer top aligns pixel-exact at 48px below TopBar!
  const drawerBox = await page.locator('[data-testid="live-progress-drawer"]').boundingBox();
  if (drawerBox && Math.abs(drawerBox.y - 48) > 1.5) {
    throw new Error(`LiveProgressDrawer top misaligned with 48px TopBar: y=${drawerBox.y}`);
  }
  // R7 Real Live Pause -> Click "后续无需确认，全自动跑完" -> Resume to 100% 漫画生成完成！
  await page.waitForSelector('[data-testid="live-paused-gate-banner"]', { timeout: 15000 });
  const livePauseTxt = await page.locator('[data-testid="live-paused-gate-banner"]').innerText();
  if (!livePauseTxt.includes('gate_3_bible') && !livePauseTxt.includes('人设与场景圣经')) {
    throw new Error(`Unexpected R7 live paused gate banner text: ${livePauseTxt}`);
  }
  await page.click('[data-testid="gate-auto-approve-rest-btn"]');
  // Wait for resumed mock job to complete and verify QA-R2-02 stage_label updates to "漫画生成完成！" + zero SSE storm!
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="live-progress-drawer"]');
      return el && el.textContent && el.textContent.includes('100%') && el.textContent.includes('漫画生成完成');
    },
    { timeout: 25000 },
  );
  const doneDrawerText = await page.locator('[data-testid="live-progress-drawer"]').innerText();
  if (doneDrawerText.includes('正在写植嵌字')) {
    throw new Error(`QA-R2-02 regression: LiveProgressDrawer header stayed stuck on composing label:\n${doneDrawerText}`);
  }
  if (sseEventRequests > 3) {
    throw new Error(`SSE reconnect storm detected: ${sseEventRequests} /events requests!`);
  }
  await page.locator('[data-testid="live-progress-drawer"] button').first().click();

  // 9. AI Bridge Modal (99+ Command Bus tools)
  await page.click('[data-testid="ai-bridge-btn"]');
  await page.waitForSelector('[data-testid="ai-bridge-modal"]');
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="ai-bridge-modal"]');
      const txt = el?.textContent || '';
      const m = txt.match(/(\d+)\s*\/\s*(\d+)/);
      return Boolean(m && Number(m[1]) >= 99 && m[1] === m[2]);
    },
    { timeout: 6000 },
  );
  await page.locator('[data-testid="ai-bridge-modal"] button').first().click();

  // 9.1 BiRefNet Background-Only De-detailing controls in RightInspector
  await page.click('[data-testid="inspector-tab-params"]');
  await page.waitForSelector('[data-testid="inspector-bg-dedetail-card"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="inspector-bg-dedetail-toggle"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="inspector-bg-dedetail-run-btn"]', { timeout: 4000 });

  // 9a. Commercial Manga Font Library: verify `<style id="mf-studio-fonts">` injection & RightInspector font switcher
  const injectedFontCss = await page.evaluate(() => document.getElementById('mf-studio-fonts')?.textContent || '');
  if (!injectedFontCss.includes('MF_ChillRound') || !injectedFontCss.includes('MF_LXGWWenKai')) {
    throw new Error(`Missing @font-face injection in #mf-studio-fonts: ${injectedFontCss.slice(0, 200)}`);
  }
  await page.click('[data-testid="inspector-tab-lettering"]');
  await page.waitForSelector('[data-testid="lettering-font-scheme-card"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="scheme-speech-font-select"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="scheme-narration-font-select"]', { timeout: 4000 });
  await page.selectOption('[data-testid="scheme-speech-font-select"]', 'lxgw_wenkai');
  await page.click('[data-testid="apply-font-page-btn"]');
  await page.waitForTimeout(350);
  await page.click('[data-testid="inspector-tab-params"]');

  // BB-UX-R1-06 + Project 2100 R2: Dynamic Island Toast cleanly docked at top-[6px] VisionOS notch (NEVER overlaps manga page top edge!)
  const toastStackBox = await page.locator('[data-testid="studio-toast-stack"]').boundingBox();
  if (toastStackBox && (toastStackBox.y < 0 || toastStackBox.y > 90)) {
    throw new Error(`Dynamic Island Toast stack misplaced (y=${toastStackBox.y})`);
  }

  // 9c. v2.0 Feature 2 + v3.0 Pipeline Checks: 7 steps, Step 2 ref-sheet inpaint preload (BB-QA-R1-03), 1180x760 7-step visibility (BB-UX-R1-12), reload persistence (BB-QA-R1-11)!
  await page.click('[data-testid="workspace-mode-pipeline"]');
  await page.waitForSelector('[data-testid="pipeline-workspace"]', { timeout: 8000 });
  await page.waitForSelector('[data-testid="pipeline-stepper-bar"]', { timeout: 8000 });

  // BB-QA-R1-03 + BB-QA-R2-01: Even AFTER opening & closing Standalone Inpaint, clicking Step 2 Character 1 `涂抹局部重绘` MUST open preloaded with character_ref (NEVER standalone:current or empty dropzone)!
  await page.click('[data-testid="rail-standalone-inpaint-btn"]');
  await page.waitForSelector('[data-testid="inpaint-modal"]');
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);

  await page.click('[data-testid="pipeline-step-btn-bible"]');
  await page.waitForSelector('[data-testid="pipeline-step-bible"]');
  await page.click('[data-testid="pipeline-bible-extract-btn"]');
  await page.waitForSelector('[data-testid="bible-offline-notice"]', { timeout: 8000 });
  await page.click('[data-testid="pipeline-bible-gen-all-btn"]');
  await page.waitForSelector('[data-testid^="step2-char-inpaint-"]', { timeout: 12000 });
  // BB-QA-R3-01: Clicking by accessible name '涂抹局部重绘' MUST hit Step 2's character card (NOT LeftToolRail standalone icon!)
  await page.getByRole('button', { name: '涂抹局部重绘' }).first().click();
  await page.waitForSelector('[data-testid="inpaint-modal"]', { timeout: 8000 });
  await page.waitForSelector('[data-testid="inpaint-canvas-frame"]', { timeout: 8000 });
  const refSelectVal = await page.locator('[data-testid="inpaint-target-select"]').inputValue();
  if (!refSelectVal.startsWith('character_ref:')) {
    throw new Error(`BB-QA-R2-01 regression: Step 2 char ref inpaint opened wrong target: '${refSelectVal}'`);
  }
  const dropzoneVisible = await page.locator('[data-testid="inpaint-modal"]', { hasText: '拖放任意图像到此处' }).isVisible();
  if (dropzoneVisible) {
    throw new Error('BB-QA-R2-01 regression: Empty standalone dropzone visible when opening Step 2 char ref inpaint!');
  }
  await page.waitForFunction(() => {
    const c = document.querySelector('[data-testid="inpaint-mask-canvas"]');
    return c && c.width > 0 && c.height > 0;
  }, { timeout: 5000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(200);

  // Character Templates UI Smoke from Step 2: save extracted character -> open library -> Anti-Micro-Drift live lint + 1-click optimize -> search + tag filter -> Escape!
  await page.locator('[data-testid^="step2-save-char-template-"]').first().click();
  await page.waitForTimeout(500);
  await page.click('[data-testid="step2-open-char-templates-btn"]');
  await page.waitForSelector('[data-testid="character-templates-modal"]', { timeout: 10000 });
  await page.waitForSelector('[data-testid="char-tpl-search-input"]', { timeout: 8000 });
  await page.waitForSelector('[data-testid="char-tpl-consistency-notes"]', { timeout: 10000 });
  // Trigger live Anti-Micro-Drift warning chip + 1-click optimize!
  await page.fill('[data-testid="char-tpl-consistency-notes"]', '颈窝微细接缝指示灯，眼角泪痣');
  await page.waitForSelector('[data-testid^="drift-autoclean-btn-"]', { timeout: 4000 });
  await page.locator('[data-testid^="drift-autoclean-btn-"]').first().click();
  await page.waitForTimeout(300);
  const cleanedNotes = await page.locator('[data-testid="char-tpl-consistency-notes"]').inputValue();
  if (cleanedNotes.includes('泪痣')) {
    throw new Error(`Anti-Micro-Drift 1-click optimize failed to clean fragile feature: '${cleanedNotes}'`);
  }
  await page.waitForSelector('[data-testid="char-tpl-apply-btn"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="char-tpl-regen-btn"]', { timeout: 4000 });
  // Create a second blank template + test keyword search + reset filter
  await page.click('[data-testid="char-tpl-create-blank-btn"]');
  await page.waitForTimeout(350);
  await page.fill('[data-testid="char-tpl-search-input"]', '新人设模板');
  await page.keyboard.press('Enter');
  await page.waitForTimeout(300);
  await page.waitForSelector('[data-testid="char-tpl-reset-filters-btn"]', { timeout: 4000 });
  await page.click('[data-testid="char-tpl-reset-filters-btn"]');
  await page.waitForTimeout(250);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="character-templates-modal"]').isVisible()) {
    throw new Error('CharacterTemplatesModal failed to dismiss on Escape!');
  }

  for (const stepId of ['source', 'bible', 'storyboard', 'prompts', 'panels', 'postprocess', 'qa_export']) {
    await page.click(`[data-testid="pipeline-step-btn-${stepId}"]`);
    await page.waitForTimeout(100);
    if (stepId === 'postprocess') {
      await page.waitForSelector('[data-testid="step6-speech-font-select"]', { timeout: 4000 });
      await page.waitForSelector('[data-testid="step6-narration-font-select"]', { timeout: 4000 });
      await page.waitForSelector('[data-testid="step6-apply-fonts-btn"]', { timeout: 4000 });
      await page.waitForSelector('[data-testid="step6-bg-dedetail-card"]', { timeout: 4000 });
      await page.waitForSelector('[data-testid="pipeline-postprocess-bg-dedetail-btn"]', { timeout: 4000 });
    }
  }
  await page.waitForSelector('[data-testid="pipeline-step-qa"]');
  await page.click('[data-testid="pipeline-qa-validate-btn"]');
  await page.waitForTimeout(300);

  // BB-QA-R1-11: Step 3 persistence across browser reload!
  await page.click('[data-testid="pipeline-step-btn-storyboard"]');
  await page.waitForSelector('[data-testid="pipeline-step-storyboard"]');
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForSelector('[data-testid="pipeline-step-storyboard"]', { timeout: 8000 });

  // QA-V2-R1-01: Create brand-new project while in Pipeline mode -> Step 1 MUST show NEW project cleanly with zero race!
  await page.click('[data-testid="pipeline-step-btn-source"]');
  await page.waitForSelector('[data-testid="step1-architecture-select"]');
  await page.selectOption('[data-testid="step1-architecture-select"]', 'moss_image');
  await page.waitForSelector('[data-testid="step1-moss-low-vram"]');
  const step1MossModel = await page.locator('[data-testid="step1-model-select"]').inputValue();
  if (step1MossModel !== 'moss_image_sft_int8_convrot.safetensors') {
    throw new Error(`Step 1 MOSS-Image auto-default model mismatch: '${step1MossModel}'`);
  }

  // LoRA Hub Modal UI smoke from Step 1 (curated MOSS cards + single-row header close X check + preview thumb + lightbox Escape + 3 tabs + modal Escape)
  await page.click('[data-testid="step1-open-lora-hub-btn"]');
  await page.waitForSelector('[data-testid="lora-hub-modal"]', { timeout: 6000 });
  const loraCloseBox = await page.locator('[data-testid="lora-hub-close-btn"]').boundingBox();
  if (loraCloseBox && loraCloseBox.x < 800) {
    throw new Error(`P1 #5 regression: LoraHubModal close X wrapped to left (x=${loraCloseBox.x})`);
  }
  await page.waitForSelector('[data-testid="lora-card-moss_seinen_anime"]', { timeout: 6000 });
  await page.waitForSelector('[data-testid="lora-preview-thumb-civitai_moss_90s_aesthetic"]', { timeout: 6000 });
  await page.click('[data-testid="lora-preview-thumb-civitai_moss_90s_aesthetic"]');
  await page.waitForSelector('[data-testid="lora-preview-lightbox"]', { timeout: 4000 });
  // Escape closes ONLY the lightbox, leaving LoraHubModal open!
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="lora-preview-lightbox"]').isVisible()) {
    throw new Error('LoRA Preview Lightbox failed to dismiss on Escape!');
  }
  if (!(await page.locator('[data-testid="lora-hub-modal"]').isVisible())) {
    throw new Error('Escape on Preview Lightbox wrongly dismissed LoraHubModal too!');
  }
  await page.click('[data-testid="lora-hub-settings-toggle"]');
  await page.waitForSelector('[data-testid="lora-hub-settings-panel"]', { timeout: 4000 });
  await page.click('[data-testid="lora-tab-search"]');
  await page.waitForSelector('[data-testid="lora-search-source-civitai"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="lora-search-source-hf"]', { timeout: 4000 });
  await page.click('[data-testid="lora-tab-direct"]');
  await page.waitForSelector('[data-testid="lora-direct-url-input"]', { timeout: 4000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="lora-hub-modal"]').isVisible()) {
    throw new Error('LoraHubModal failed to dismiss on Escape!');
  }
  await page.click('[data-testid="step1-provider-external_api"]');
  await page.waitForSelector('[data-testid="pipeline-source-api-panel"]');
  await page.click('[data-testid="step1-provider-comfyui"]');
  await page.selectOption('[data-testid="step1-architecture-select"]', 'anima');
  await page.click('[data-testid="project-switcher-btn"]');
  await page.click('[data-testid="new-project-btn"]');
  await page.waitForSelector('[data-testid="project-settings-modal"]');
  await page.locator('[data-testid="project-settings-modal"] input[type="text"]').first().fill('无竞态新项目');
  await page.click('[data-testid="project-settings-save-btn"]');
  await page.waitForTimeout(600);
  const newProjTitleVal = await page.locator('[data-testid="pipeline-step-source"] input[type="text"]').first().inputValue();
  if (newProjTitleVal !== '无竞态新项目') {
    throw new Error(`QA-V2-R1-01 race regression: Step 1 showed '${newProjTitleVal}' instead of '无竞态新项目'`);
  }
  // Switch back to original UI smoke project cleanly
  await page.click('[data-testid="project-switcher-btn"]');
  await page.locator('button', { hasText: 'UI 烟雾测试工程' }).first().click();
  await page.waitForTimeout(450);

  // Check zero horizontal overflow AND ALL 7 steps visible without clipping at 1180x760 (BB-UX-R1-12)!
  await page.setViewportSize({ width: 1180, height: 760 });
  await page.waitForTimeout(200);
  const overflowPipe1180 = await page.evaluate(() => ({
    scrollW: document.documentElement.scrollWidth,
    clientW: document.documentElement.clientWidth,
  }));
  if (overflowPipe1180.scrollW > overflowPipe1180.clientW + 2) {
    throw new Error(`Horizontal overflow in Pipeline mode at 1180x760: ${JSON.stringify(overflowPipe1180)}`);
  }
  const step7Box1180 = await page.locator('[data-testid="pipeline-step-btn-qa_export"]').boundingBox();
  if (!step7Box1180 || step7Box1180.x + step7Box1180.width > 1180) {
    throw new Error(`BB-UX-R1-12 regression: Step 7 clipped at 1180x760: ${JSON.stringify(step7Box1180)}`);
  }
  await page.click('[data-testid="rail-standalone-inpaint-btn"]');
  await page.waitForSelector('[data-testid="inpaint-modal"]');
  await page.waitForSelector('[data-testid="inpaint-upload-btn"]');
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);

  // Switch back to Canvas mode at 1480x920
  await page.setViewportSize({ width: 1480, height: 920 });
  await page.click('[data-testid="workspace-mode-canvas"]');
  await page.waitForSelector('[data-testid="manga-canvas-stage"]', { timeout: 8000 });

  // R9 Style Templates: RightInspector StyleLock template strip + Unified Templates Modal (人设模板 | 画风模板)
  // Full live gallery -> category filter -> downloadable upgrade recs -> clone -> edit/save -> apply -> delete custom -> Escape!
  await page.click('[data-testid="inspector-tab-params"]');
  await page.waitForSelector('[data-testid="style-lock-template-bar"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="style-lock-switch-template-btn"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="style-lock-save-template-btn"]', { timeout: 4000 });

  await page.click('[data-testid="char-templates-btn"]');
  await page.waitForSelector('[data-testid="character-templates-modal"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="template-lib-tab-characters"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="template-lib-tab-styles"]', { timeout: 4000 });
  await page.click('[data-testid="template-lib-tab-styles"]');
  await page.waitForSelector('[data-testid="style-templates-panel"]', { timeout: 6000 });
  await page.waitForSelector('[data-testid="style-tpl-card-shonen_bw_screentone"]', { timeout: 6000 });
  const styleTplCardCount = await page.locator('[data-testid^="style-tpl-card-"]').count();
  if (styleTplCardCount < 12) {
    throw new Error(`R9 Style Templates gallery expected >=12 built-in templates, got ${styleTplCardCount}`);
  }
  await page.click('[data-testid="style-tpl-cat-western_euro"]');
  await page.waitForSelector('[data-testid="style-tpl-card-american_superhero_comic"]', { timeout: 4000 });
  await page.click('[data-testid="style-tpl-card-american_superhero_comic"]');
  await page.waitForSelector('[data-testid="style-tpl-recommended-downloads"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="style-tpl-prompts-section"]', { timeout: 4000 });
  const comicPromptTxt = await page.locator('[data-testid="style-tpl-prompt-natural"]').inputValue();
  if (!comicPromptTxt || comicPromptTxt.trim().length < 20) {
    throw new Error(`R9 Style Template natural prompt empty: '${comicPromptTxt}'`);
  }
  await page.click('[data-testid="style-tpl-cat-all"]');
  // Clone -> Edit custom name -> Save -> Apply to active project -> Delete custom (zero residue)
  await page.click('[data-testid="style-tpl-clone-btn"]');
  await page.waitForSelector('[data-testid="style-tpl-name-input"]', { timeout: 6000 });
  await page.fill('[data-testid="style-tpl-name-input"]', 'R9 冒烟自定义画风');
  await page.click('[data-testid="style-tpl-save-btn"]');
  await page.waitForTimeout(350);
  await page.click('[data-testid="style-tpl-apply-btn"]');
  await page.waitForTimeout(450);
  await page.click('[data-testid="style-tpl-delete-btn"]');
  await page.waitForTimeout(350);
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);
  if (await page.locator('[data-testid="character-templates-modal"]').isVisible()) {
    throw new Error('TopBar CharacterTemplatesModal (Style Templates tab) failed to dismiss on Escape!');
  }

  // R9 Ctrl+K Command Palette quick entry for Style Templates
  await page.keyboard.press('Control+k');
  await page.waitForSelector('[data-testid="command-palette-modal"]', { timeout: 4000 });
  await page.fill('[data-testid="command-palette-input"]', '画风模板');
  await page.waitForSelector('[data-testid="command-item-act-style-templates"]', { timeout: 3000 });
  await page.keyboard.press('Escape');
  await page.waitForTimeout(120);

  // R7/R8: AI Bridge Modal — Zero-Copy Auto-Enforcement Banner + Copyable Consultative Agent Workflow Template
  await page.click('[data-testid="ai-bridge-btn"]');
  await page.waitForSelector('[data-testid="ai-bridge-modal"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="agent-workflow-template-card"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="agent-zero-copy-banner"]', { timeout: 5000 });
  const zeroCopyTxt = await page.locator('[data-testid="agent-zero-copy-banner"]').innerText();
  if (!zeroCopyTxt.includes('零复制自动生效') || !zeroCopyTxt.includes('GEMINI.md')) {
    throw new Error(`R8 Zero-Copy banner content missing: ${zeroCopyTxt}`);
  }
  await page.waitForSelector('[data-testid="copy-agent-template-btn"]', { timeout: 5000 });
  await page.waitForSelector('[data-testid="agent-template-preview"]', { timeout: 5000 });
  const tplPreviewTxt = await page.locator('[data-testid="agent-template-preview"]').innerText();
  if (!tplPreviewTxt || tplPreviewTxt.length < 80 || !tplPreviewTxt.includes('无需确认')) {
    throw new Error(`R7 Agent template preview incomplete: len=${tplPreviewTxt?.length}`);
  }
  await page.click('[data-testid="agent-guide-mode-redraw"]');
  await page.click('[data-testid="agent-guide-mode-novel"]');
  await page.click('[data-testid="copy-agent-template-btn"]');
  await page.keyboard.press('Escape');
  await page.waitForTimeout(150);

  // 9b. Project Settings Modal & Continue/Regenerate Pages Modal interactive smoke!
  await page.click('[data-testid="project-settings-btn"]');
  await page.waitForSelector('[data-testid="project-settings-modal"]');
  await page.click('[data-testid="project-settings-tab-bible"]');
  await page.click('[data-testid="project-settings-tab-engine"]');
  await page.click('[data-testid="project-settings-save-btn"]');
  await page.waitForTimeout(350);

  await page.click('[data-testid="continue-pages-btn"]');
  await page.waitForSelector('[data-testid="continue-pages-modal"]');
  await page.click('[data-testid="regenerate-tab-btn"]');
  await page.click('[data-testid="continue-tab-btn"]');
  await page.locator('[data-testid="continue-pages-modal"] button').first().click();

  // 10. Human bubble add + AI WebSocket bubble_add + Ctrl+Z Undo
  await page.click('[data-testid="rail-add-speech"]');
  await page.waitForSelector('[data-testid="bubble-text-input"]');
  const invokeResp = await fetch(`${BASE_URL}/api/workbench/tools/invoke`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${TOKEN}` },
    body: JSON.stringify({
      name: 'bubble_add',
      arguments: { project_id: PROJECT_ID, page: 1, text: 'AI协同台词', kind: 'shout' },
      origin: 'ai',
    }),
  });
  if (!invokeResp.ok) throw new Error(`tools/invoke failed: ${invokeResp.status}`);
  await page.waitForTimeout(350);
  await page.click('[data-testid="undo-btn"]');
  await page.waitForTimeout(200);

  // 11. Responsive 1180x760: zero horizontal overflow + floating bar stays single-line (height <= 48px) + lettering font switcher fits cleanly
  await page.setViewportSize({ width: 1180, height: 760 });
  await page.waitForTimeout(250);
  await page.click('[data-testid="inspector-tab-lettering"]');
  await page.waitForSelector('[data-testid="lettering-font-scheme-card"]', { timeout: 4000 });
  await page.waitForSelector('[data-testid="bubble-font-select"]', { timeout: 4000 });
  const overflow1180 = await page.evaluate(() => ({
    scrollW: document.documentElement.scrollWidth,
    clientW: document.documentElement.clientWidth,
  }));
  if (overflow1180.scrollW > overflow1180.clientW + 2) {
    throw new Error(`Horizontal overflow at 1180x760: ${JSON.stringify(overflow1180)}`);
  }
  const fontSchemeBox = await page.locator('[data-testid="lettering-font-scheme-card"]').boundingBox();
  if (!fontSchemeBox || fontSchemeBox.x + fontSchemeBox.width > 1180.5) {
    throw new Error(`Font scheme card overflows 1180x760 viewport: ${JSON.stringify(fontSchemeBox)}`);
  }
  const barBox = await page.locator('[data-testid="canvas-floating-bar"]').boundingBox();
  if (barBox && barBox.height > 48) {
    throw new Error(`CanvasFloatingBar wrapped onto multiple lines at 1180x760: height=${barBox.height}`);
  }
  const topHeader1180 = await page.evaluate(() => {
    const h = document.querySelector('header');
    if (!h) return null;
    return { height: h.getBoundingClientRect().height, scrollW: h.scrollWidth, clientW: h.clientWidth };
  });
  if (topHeader1180 && (topHeader1180.height > 50 || topHeader1180.scrollW > topHeader1180.clientW + 2)) {
    throw new Error(`TopBar overflow/wrap at 1180x760: ${JSON.stringify(topHeader1180)}`);
  }

  if (errors.length > 0) {
    throw new Error(`Browser console/page errors:\n${errors.join('\n')}`);
  }
  if (warnings.length > 0) {
    throw new Error(`Canvas2D warnings:\n${warnings.join('\n')}`);
  }

  console.log(
    JSON.stringify({
      ok: true,
      viewports: { v1480: overflow1480, v1180: overflow1180 },
      floatingBarHeight1180: barBox?.height ?? 0,
      sseEventRequests,
      architectures: archValues,
      wizardArchitectures: wizArchValues,
      consoleErrors: 0,
      canvasWarnings: 0,
    }),
  );
} finally {
  await browser.close();
}
