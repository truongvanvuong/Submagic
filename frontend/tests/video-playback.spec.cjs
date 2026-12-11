const { test, expect } = require('@playwright/test');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

let videoPath;
let temporary;

test.beforeAll(() => {
  videoPath = process.env.SUBMAGIC_TEST_VIDEO;
  if (!videoPath) {
    temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'submagic-playback-'));
    videoPath = path.join(temporary, 'fixture.mp4');
    execFileSync(process.env.FFMPEG_PATH || 'ffmpeg', [
      '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=25',
      '-t', '12', '-c:v', 'libx264', '-threads', '2', '-preset', 'ultrafast',
      '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', videoPath,
    ]);
  }
});

test.afterAll(() => {
  // Delete only our mkdtemp directory directly beneath the resolved system temp root.
  if (temporary && path.dirname(path.resolve(temporary)) === path.resolve(os.tmpdir())
      && path.basename(temporary).startsWith('submagic-playback-')) {
    fs.rmSync(temporary, { recursive: true });
  }
});

async function mockColab(page, existing = false) {
  const streams = [];
  let uploadCount = 0;
  const project = {
    id: 'test-project', name: 'Video test', mode: 'ocr', language: 'ch',
    status: 'idle', progress: 0, segments: [], segment_count: 0,
    video_path: '/content/submagic-runtime/backend/data/projects/uploads/fixture.mp4',
    video_metadata: {
      file_size_bytes: fs.statSync(videoPath).size, width: 640, height: 360,
      duration_sec: 12, fps: 25, frame_count: 300, codec_name: 'h264',
    },
    roi_config: { main_roi: { x: 0.08, y: 0.78, w: 0.84, h: 0.18 }, exclusion_masks: [] },
    created_at: '2026-12-11T00:00:00Z', updated_at: '2026-12-11T00:00:00Z',
  };
  await page.route('**/api/**', async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith('/video')) {
      streams.push(url.pathname);
      return route.abort('internetdisconnected');
    }
    let body = {};
    if (url.pathname === '/api/projects') body = existing ? [project] : [];
    else if (url.pathname === '/api/projects/upload') body = { ...project, id: `upload-${++uploadCount}` };
    else if (url.pathname.startsWith('/api/projects/')) body = project;
    else if (url.pathname.includes('history')) body = [];
    await route.fulfill({ json: body });
  });
  await page.addInitScript(() => {
    window.revokedVideoUrls = [];
    const revoke = URL.revokeObjectURL.bind(URL);
    URL.revokeObjectURL = (url) => { window.revokedVideoUrls.push(url); revoke(url); };
  });
  await page.goto('/');
  return streams;
}

test('an uploaded video keeps playing with the Colab video stream unavailable', async ({ page }) => {
  const streams = await mockColab(page);
  await page.locator('input[type=file]').first().setInputFiles(videoPath);
  const video = page.locator('video');
  await expect(video).toHaveAttribute('src', /^blob:/);
  await expect.poll(() => video.evaluate((v) => v.readyState)).toBeGreaterThanOrEqual(2);
  expect(await video.evaluate((v) => [v.videoWidth, v.videoHeight, v.duration])).toEqual([640, 360, 12]);
  await video.evaluate((v) => { v.muted = true; return v.play(); });
  await expect.poll(() => video.evaluate((v) => v.currentTime), { timeout: 8000 }).toBeGreaterThan(3);
  expect(streams).toEqual([]);
  await page.screenshot({ path: test.info().outputPath('local-video-preview.png') });
});

test('replacing the uploaded video releases the old object URL', async ({ page }) => {
  await mockColab(page);
  await page.locator('input[type=file]').first().setInputFiles(videoPath);
  const video = page.locator('video');
  await expect(video).toHaveAttribute('src', /^blob:/);
  const oldUrl = await video.getAttribute('src');
  await page.locator('input[type=file]').first().setInputFiles(videoPath);
  await expect(video).not.toHaveAttribute('src', oldUrl);
  await expect.poll(() => page.evaluate(() => window.revokedVideoUrls)).toContain(oldUrl);
});

test('an existing project can play a local original without uploading it again', async ({ page }) => {
  await mockColab(page, true);
  let uploads = 0;
  page.on('request', (request) => { if (request.url().endsWith('/upload')) uploads++; });
  await page.getByTitle('Chọn dự án', { exact: true }).click();
  await page.getByText('Video test', { exact: true }).click();
  const video = page.locator('video');
  await expect(video).toHaveAttribute('src', '/api/projects/test-project/video');
  await page.getByLabel('Chọn video gốc trên máy để xem').setInputFiles(videoPath);
  await expect(video).toHaveAttribute('src', /^blob:/);
  await expect.poll(() => video.evaluate((v) => v.readyState)).toBeGreaterThanOrEqual(2);
  await video.evaluate((v) => { v.muted = true; return v.play(); });
  await expect.poll(() => video.evaluate((v) => v.currentTime), { timeout: 8000 }).toBeGreaterThan(3);
  expect(uploads).toBe(0);
});

test('choosing a different file is rejected without replacing the playing video', async ({ page }) => {
  await mockColab(page);
  await page.locator('input[type=file]').first().setInputFiles(videoPath);
  const video = page.locator('video');
  await expect(video).toHaveAttribute('src', /^blob:/);
  const before = await video.getAttribute('src');
  await page.getByLabel('Chọn video gốc trên máy để xem').setInputFiles({
    name: 'wrong-video.mp4', mimeType: 'video/mp4', buffer: Buffer.from('not the original video'),
  });
  await expect(page.getByText(/Tệp này khác dung lượng/)).toBeVisible();
  await expect(video).toHaveAttribute('src', before);
});

test('changing preview source preserves a paused playback position', async ({ page }) => {
  await mockColab(page);
  await page.locator('input[type=file]').first().setInputFiles(videoPath);
  const video = page.locator('video');
  await expect.poll(() => video.evaluate((v) => v.readyState)).toBeGreaterThanOrEqual(2);
  await video.evaluate((v) => { v.currentTime = 4; });
  await expect.poll(() => video.evaluate((v) => v.currentTime)).toBeGreaterThanOrEqual(4);
  const before = await video.getAttribute('src');
  await page.getByLabel('Chọn video gốc trên máy để xem').setInputFiles(videoPath);
  await expect(video).not.toHaveAttribute('src', before);
  await expect.poll(() => video.evaluate((v) => Math.abs(v.currentTime - 4))).toBeLessThan(0.1);
  expect(await video.evaluate((v) => v.paused)).toBe(true);
});

test('switching back to the server keeps the original project and releases the local URL', async ({ page }) => {
  await mockColab(page);
  await page.locator('input[type=file]').first().setInputFiles(videoPath);
  const video = page.locator('video');
  await expect(video).toHaveAttribute('src', /^blob:/);
  const before = await video.getAttribute('src');
  await page.getByRole('button', { name: 'Xem từ máy chủ', exact: true }).click();
  await expect(video).toHaveAttribute('src', '/api/projects/upload-1/video');
  await expect.poll(() => page.evaluate(() => window.revokedVideoUrls)).toContain(before);
});
