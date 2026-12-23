#!/usr/bin/env node
/**
 * Headless Playwright (Apache-2.0) + foliate-js (MIT) simulated-reader QA runner for folio.
 * Runs silently in background without stealing desktop focus.
 */

import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.epub': 'application/epub+zip',
  '.wasm': 'application/wasm',
}

function normalizeText(str) {
  return String(str || '')
    .toLowerCase()
    .replace(/[\s\p{P}\p{S}]+/gu, '')
}

function titleMatchesView(tocLabel, view) {
  const normToc = normalizeText(tocLabel)
  if (!normToc) return true
  const haystacks = [
    view.tocLabel,
    view.docTitle,
    view.firstHeading,
    ...(view.visibleHeadings || []),
    view.visibleTextSample,
  ].map(normalizeText)
  for (const h of haystacks) {
    if (!h) continue
    if (h.includes(normToc) || normToc.includes(h.slice(0, Math.min(h.length, normToc.length)))) {
      if (Math.min(h.length, normToc.length) >= 2) return true
    }
  }
  return false
}

function pickStratifiedTOC(tocItems) {
  const clickable = tocItems.filter(item => item && item.href && !/索引|index/i.test(item.label))
  const pool = clickable.length ? clickable : tocItems.filter(item => item && item.href)
  if (!pool.length) return []
  if (pool.length <= 3) {
    const tags = ['front', 'middle', 'back']
    return pool.map((item, i) => ({ tag: tags[i] || `ch${i}`, item }))
  }
  const indices = [
    { tag: 'front', idx: 0 },
    { tag: 'middle', idx: Math.floor(pool.length / 2) },
    { tag: 'back', idx: pool.length - 1 },
  ]
  const seen = new Set()
  const out = []
  for (const { tag, idx } of indices) {
    if (!seen.has(idx)) {
      seen.add(idx)
      out.push({ tag, item: pool[idx] })
    }
  }
  return out
}

function startLocalServer({ epubPath, foliateDir, readerHtmlPath }) {
  const epubBuf = fs.readFileSync(epubPath)
  const readerHtml = fs.readFileSync(readerHtmlPath)
  const foliateRoot = path.resolve(foliateDir)

  const server = http.createServer((req, res) => {
    try {
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1')
      const pathname = decodeURIComponent(reqUrl.pathname)

      if (pathname === '/favicon.ico') {
        res.writeHead(204)
        res.end()
        return
      }

      if (pathname === '/' || pathname === '/reader.html') {
        res.writeHead(200, { 'Content-Type': MIME_TYPES['.html'], 'Cache-Control': 'no-store' })
        res.end(readerHtml)
        return
      }

      if (pathname === '/book.epub') {
        res.writeHead(200, {
          'Content-Type': MIME_TYPES['.epub'],
          'Content-Length': epubBuf.length,
          'Accept-Ranges': 'bytes',
          'Cache-Control': 'no-store',
        })
        res.end(epubBuf)
        return
      }

      if (pathname.startsWith('/foliate-js/')) {
        const rel = pathname.slice('/foliate-js/'.length)
        const target = path.resolve(foliateRoot, rel)
        if (!target.startsWith(foliateRoot + path.sep) && target !== foliateRoot) {
          res.writeHead(403)
          res.end('Forbidden')
          return
        }
        if (!fs.existsSync(target) || !fs.statSync(target).isFile()) {
          res.writeHead(404)
          res.end('Not found')
          return
        }
        const ext = path.extname(target).toLowerCase()
        res.writeHead(200, {
          'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
          'Cache-Control': 'no-store',
        })
        fs.createReadStream(target).pipe(res)
        return
      }

      res.writeHead(404)
      res.end('Not found')
    } catch (err) {
      res.writeHead(500)
      res.end(String(err))
    }
  })

  return new Promise((resolve, reject) => {
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      resolve({
        server,
        baseUrl: `http://127.0.0.1:${addr.port}`,
      })
    })
  })
}

async function runViewportQA(browser, baseUrl, vp, job, shotsDir, shotCounter) {
  const issues = []
  const screenshots = []
  const consoleErrors = []

  const context = await browser.newContext({
    viewport: { width: vp.width, height: vp.height },
    deviceScaleFactor: vp.width <= 450 ? 2 : 1,
  })
  const page = await context.newPage()
  page.setDefaultTimeout(30000)

  page.on('pageerror', err => {
    consoleErrors.push(`pageerror: ${err.message}`)
  })
  page.on('console', msg => {
    if (msg.type() === 'error') {
      consoleErrors.push(`console.error: ${msg.text()}`)
    }
  })

  const takeShot = async ({ stage, label, theme = 'day', fontScale = 1.0, chapterTitle = null, notes = null }) => {
    shotCounter.n += 1
    const prefix = String(shotCounter.n).padStart(2, '0')
    const safeLabel = label.replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 42)
    const filename = `${prefix}_${vp.name}_${safeLabel}.png`
    const fullPath = path.join(shotsDir, filename)
    await page.screenshot({ path: fullPath, fullPage: false })
    const rec = {
      id: `shot_${prefix}`,
      viewport: vp.name,
      stage,
      label,
      path: fullPath,
      filename,
      theme,
      font_scale: fontScale,
      chapter_title: chapterTitle,
      notes,
    }
    screenshots.push(rec)
    return rec
  }

  const summary = {
    viewport: vp.name,
    width: vp.width,
    height: vp.height,
    cover_checked: false,
    cover_ok: true,
    toc_entries: 0,
    toc_jumps_tested: 0,
    toc_jumps_ok: 0,
    pages_audited: 0,
    overflow_pages: 0,
    blank_pages: 0,
    broken_images: 0,
    clipped_images: 0,
    dead_toc_hits: 0,
    fn_popups_tested: 0,
    fn_popups_ok: 0,
    xray_popups_tested: 0,
    xray_popups_ok: 0,
    backlinks_tested: 0,
    backlinks_ok: 0,
    themes_tested: [],
    font_stress_tested: false,
    font_stress_ok: true,
    index_backlink_tested: false,
    index_backlink_ok: true,
    console_errors: 0,
    details: {},
  }

  try {
    await page.goto(`${baseUrl}/reader.html`, { waitUntil: 'domcontentloaded' })
    await page.waitForFunction(() => Boolean(window.__FOLIO_QA__))

    // ------------------------------------------------------------------
    // Stage 1: Opening & Cover
    // ------------------------------------------------------------------
    const bookInfo = await page.evaluate(
      ({ url, maxColumns }) => window.__FOLIO_QA__.openBook(url, { theme: 'day', fontScale: 1.0, maxColumns }),
      { url: `${baseUrl}/book.epub`, maxColumns: vp.max_columns || 1 },
    )
    summary.cover_checked = true
    summary.toc_entries = (bookInfo.toc || []).length
    summary.details.title = bookInfo.title
    summary.details.section_count = bookInfo.sectionCount
    summary.details.cover_mode = bookInfo.coverMode
    summary.details.has_cover_image = bookInfo.hasCoverImage

    let coverOk = true
    if (bookInfo.coverMode === 'metadata_cover' && bookInfo.coverOverlay?.visible) {
      if (bookInfo.coverOverlay.broken || bookInfo.coverOverlay.clipped || bookInfo.coverOverlay.ratioDistortion > 0.08) {
        coverOk = false
        issues.push({
          category: 'cover',
          severity: 'error',
          viewport: vp.name,
          message: `Cover image anomaly: broken=${bookInfo.coverOverlay.broken}, clipped=${bookInfo.coverOverlay.clipped}, distortion=${bookInfo.coverOverlay.ratioDistortion}`,
          location: 'cover',
        })
      }
    } else if (bookInfo.initialView) {
      if (bookInfo.initialView.isBlank) {
        coverOk = false
        issues.push({
          category: 'cover',
          severity: 'error',
          viewport: vp.name,
          message: 'Opening page rendered completely blank',
          location: bookInfo.initialView.sectionHref || 'section:0',
        })
      }
      if ((bookInfo.initialView.brokenImages || []).length > 0) {
        coverOk = false
        issues.push({
          category: 'cover',
          severity: 'error',
          viewport: vp.name,
          message: `Broken image(s) on opening page: ${bookInfo.initialView.brokenImages.length}`,
          location: bookInfo.initialView.sectionHref || 'section:0',
        })
      }
    }
    summary.cover_ok = coverOk

    await takeShot({
      stage: 'cover',
      label: bookInfo.hasCoverImage ? 'cover' : 'opening',
      chapterTitle: bookInfo.title,
      notes: `cover_mode=${bookInfo.coverMode}`,
    })
    await page.evaluate(() => window.__FOLIO_QA__.dismissCoverOverlay())

    // ------------------------------------------------------------------
    // Stage 2 & 3: TOC Navigation + Continuous Page-Turn Audit
    // ------------------------------------------------------------------
    const sampledTOC = pickStratifiedTOC(bookInfo.toc || [])
    const maxPagesPerChapter = Number(job.max_pages_per_chapter ?? 3)
    const auditViewState = async (view, locationTag, captureOnAnomaly = true) => {
      if (!view || !view.ok) return
      summary.pages_audited += 1
      let shotFilename = null

      const ensureAnomalyShot = async reason => {
        if (!captureOnAnomaly || shotFilename) return shotFilename
        const rec = await takeShot({
          stage: 'anomaly',
          label: `anomaly_${reason}`,
          chapterTitle: view.tocLabel || view.firstHeading || locationTag,
          notes: `${locationTag}: ${reason}`,
        })
        shotFilename = rec.filename
        return shotFilename
      }

      if (view.overflowCount > 0) {
        summary.overflow_pages += 1
        const s = await ensureAnomalyShot('overflow')
        issues.push({
          category: 'overflow',
          severity: 'error',
          viewport: vp.name,
          message: `Horizontal overflow detected (${view.overflowCount} element(s)) on ${locationTag}`,
          location: `${view.sectionHref}#page-${view.page}`,
          screenshot: s,
        })
      }
      if (view.isBlank) {
        summary.blank_pages += 1
        const s = await ensureAnomalyShot('blank')
        issues.push({
          category: 'blank_page',
          severity: 'error',
          viewport: vp.name,
          message: `Blank page rendered at ${locationTag} (page ${view.page}/${view.pages})`,
          location: `${view.sectionHref}#page-${view.page}`,
          screenshot: s,
        })
      }
      if ((view.brokenImages || []).length > 0) {
        summary.broken_images += view.brokenImages.length
        const s = await ensureAnomalyShot('broken_img')
        issues.push({
          category: 'image',
          severity: 'error',
          viewport: vp.name,
          message: `Broken image(s) (naturalWidth===0) on ${locationTag}: ${JSON.stringify(view.brokenImages)}`,
          location: view.sectionHref,
          screenshot: s,
        })
      }
      if ((view.clippedImages || []).length > 0) {
        summary.clipped_images += view.clippedImages.length
        const s = await ensureAnomalyShot('clipped_img')
        issues.push({
          category: 'image',
          severity: 'warning',
          viewport: vp.name,
          message: `Clipped/oversized image(s) on ${locationTag}: ${JSON.stringify(view.clippedImages)}`,
          location: view.sectionHref,
          screenshot: s,
        })
      }
      if (view.deadTocDetected) {
        summary.dead_toc_hits += 1
        const s = await ensureAnomalyShot('dead_toc')
        issues.push({
          category: 'dead_toc',
          severity: 'error',
          viewport: vp.name,
          message: `Residual print-book dead TOC detected on ${locationTag} (dot_lines=${view.dotLeaderCount})`,
          location: view.sectionHref,
          screenshot: s,
        })
      }
    }

    let richestSectionIndex = 0
    for (let i = 0; i < sampledTOC.length; i++) {
      const { tag, item } = sampledTOC[i]
      summary.toc_jumps_tested += 1
      const jumped = await page.evaluate(href => window.__FOLIO_QA__.goToHref(href), item.href)
      const matched = jumped.ok && titleMatchesView(item.label, jumped)
      if (matched) {
        summary.toc_jumps_ok += 1
      } else {
        issues.push({
          category: 'toc_navigation',
          severity: 'error',
          viewport: vp.name,
          message: `TOC jump mismatch for ${JSON.stringify(item.label)} (${item.href}): landed on ${JSON.stringify(jumped.firstHeading || jumped.tocLabel || jumped.sectionHref)}`,
          location: item.href,
        })
      }
      if (i === 0 && typeof jumped.sectionIndex === 'number') {
        richestSectionIndex = jumped.sectionIndex
      }
      await auditViewState(jumped, `toc_${tag}`)

      // Capture representative chapter shots (front + middle on primary/all viewports)
      if (tag === 'front' || tag === 'middle') {
        await takeShot({
          stage: 'toc',
          label: `toc_${tag}`,
          chapterTitle: item.label,
          notes: `href=${item.href}, matched=${matched}`,
        })
      }

      // Continuous page-turn checks inside this chapter
      const startSec = jumped.sectionIndex
      for (let turn = 1; turn <= maxPagesPerChapter; turn++) {
        const turnRes = await page.evaluate(() => window.__FOLIO_QA__.nextPage())
        if (!turnRes.moved) break
        if (turnRes.after?.sectionIndex !== startSec) break
        await auditViewState(turnRes.after, `chapter_${tag}_p${turn + 1}`)
        if (tag === 'front' && turn === 1) {
          await takeShot({
            stage: 'pagination',
            label: `page_turn_1`,
            chapterTitle: item.label,
            notes: `section=${startSec}, page=${turnRes.after.page}`,
          })
        }
      }
    }

    // Also inspect any illustration page if present across the book
    const imgHit = await page.evaluate(() => window.__FOLIO_QA__.findElementAcrossBook('figure img, img'))
    if (imgHit.found) {
      const focusedImg = await page.evaluate(
        ({ idx }) => window.__FOLIO_QA__.focusElementInSection(idx, 'figure img, img'),
        { idx: imgHit.sectionIndex },
      )
      if (focusedImg.found) {
        const imgView = await page.evaluate(() => window.__FOLIO_QA__.inspectCurrentView())
        await auditViewState(imgView, `illustration_sec${imgHit.sectionIndex}`)
        await takeShot({
          stage: 'illustration',
          label: 'illustration',
          chapterTitle: imgView.tocLabel || imgView.firstHeading || null,
          notes: `section=${imgHit.sectionIndex}`,
        })
      }
    }

    // ------------------------------------------------------------------
    // Stage 4: Footnote & X-Ray Popup Real Click Testing
    // ------------------------------------------------------------------
    const testNoterefPopup = async ({ selector, kind, label }) => {
      const hit = await page.evaluate(sel => window.__FOLIO_QA__.findElementAcrossBook(sel), selector)
      if (!hit.found) return null

      richestSectionIndex = hit.sectionIndex
      const focused = await page.evaluate(
        ({ idx, sel }) => window.__FOLIO_QA__.focusElementInSection(idx, sel),
        { idx: hit.sectionIndex, sel: selector },
      )
      if (!focused.found) return null

      if (kind === 'fn') summary.fn_popups_tested += 1
      else summary.xray_popups_tested += 1

      // Attempt genuine Playwright mouse click at exact viewport coordinates inside the iframe
      let clickedByMouse = false
      if (focused.inViewport && focused.rect) {
        await page.mouse.click(focused.rect.cx, focused.rect.cy)
        clickedByMouse = true
        await page.waitForTimeout(380)
      }

      let popupState = await page.evaluate(() => window.__FOLIO_QA__.inspectPopup())
      if (!popupState.open) {
        await page.evaluate(sel => window.__FOLIO_QA__.triggerElementClickFallback(sel), selector)
        popupState = await page.evaluate(() => window.__FOLIO_QA__.inspectPopup())
      }

      const popupOk = Boolean(
        popupState.open &&
        popupState.textLength > 0 &&
        !popupState.overflowsViewport,
      )

      const shot = await takeShot({
        stage: 'popup',
        label,
        chapterTitle: `section ${hit.sectionIndex}`,
        notes: `kind=${kind}, open=${popupState.open}, mouse=${clickedByMouse}, chars=${popupState.textLength ?? 0}, overflow=${popupState.overflowsViewport ?? false}`,
      })

      if (popupOk) {
        if (kind === 'fn') summary.fn_popups_ok += 1
        else summary.xray_popups_ok += 1
      } else {
        issues.push({
          category: `${kind}_popup`,
          severity: 'error',
          viewport: vp.name,
          message: `${kind.toUpperCase()} popup failed: open=${popupState.open}, textLen=${popupState.textLength ?? 0}, overflow=${popupState.overflowsViewport ?? false}`,
          location: hit.href || `section:${hit.sectionIndex}`,
          screenshot: shot.filename,
        })
      }

      // Test back-link / return to body text
      if (popupState.open) {
        summary.backlinks_tested += 1
        const backRes = await page.evaluate(() => window.__FOLIO_QA__.clickPopupBackLink())
        if (backRes.closed) {
          summary.backlinks_ok += 1
        } else {
          issues.push({
            category: 'backlink',
            severity: 'warning',
            viewport: vp.name,
            message: `${kind.toUpperCase()} popup back-link did not close popup cleanly`,
            location: hit.href || `section:${hit.sectionIndex}`,
          })
          await page.evaluate(() => window.__FOLIO_QA__.closePopup())
        }
      }
      return hit
    }

    await testNoterefPopup({
      selector: 'a.fn-btn, a[role="doc-noteref"]:not(.xray-btn)',
      kind: 'fn',
      label: 'fn_popup',
    })

    await testNoterefPopup({
      selector: 'a.xray-btn',
      kind: 'xray',
      label: 'xray_popup',
    })

    // ------------------------------------------------------------------
    // Stage 5: Multi-Theme (Day / Sepia / Night) & Enlarged Font Stress Test
    // ------------------------------------------------------------------
    await page.evaluate(idx => window.__FOLIO_QA__.goToIndex(idx), richestSectionIndex)
    const themeMatrix = [
      { theme: 'day', fontScale: 1.0, shot: false },
      { theme: 'sepia', fontScale: 1.0, shot: true },
      { theme: 'night', fontScale: 1.0, shot: true },
      { theme: 'night', fontScale: 1.35, shot: true, isFontStress: true },
    ]

    for (const step of themeMatrix) {
      const view = await page.evaluate(
        ({ theme, fontScale }) => window.__FOLIO_QA__.setTheme(theme, fontScale),
        { theme: step.theme, fontScale: step.fontScale },
      )
      if (!summary.themes_tested.includes(step.theme)) {
        summary.themes_tested.push(step.theme)
      }
      await auditViewState(view, `theme_${step.theme}_${Math.round(step.fontScale * 100)}`, false)
      if (step.isFontStress) {
        summary.font_stress_tested = true
        if (view.overflowCount > 0 || view.isBlank) {
          summary.font_stress_ok = false
        }
      }
      if (step.shot) {
        await takeShot({
          stage: step.isFontStress ? 'font_stress' : 'theme',
          label: step.isFontStress ? `theme_${step.theme}_large_font` : `theme_${step.theme}`,
          theme: step.theme,
          fontScale: step.fontScale,
          chapterTitle: view.tocLabel || view.firstHeading || null,
          notes: `overflow=${view.overflowCount}, blank=${view.isBlank}`,
        })
      }
    }

    // Reset back to day theme 1.0x for index backlink check
    await page.evaluate(() => window.__FOLIO_QA__.setTheme('day', 1.0))

    // ------------------------------------------------------------------
    // Stage 6: Back-of-Book X-Ray Index Backlink Test
    // ------------------------------------------------------------------
    const indexHit = await page.evaluate(() => window.__FOLIO_QA__.findElementAcrossBook('a.xray-ref-link'))
    if (indexHit.found) {
      summary.index_backlink_tested = true
      const focusedRef = await page.evaluate(
        ({ idx }) => window.__FOLIO_QA__.focusElementInSection(idx, 'a.xray-ref-link'),
        { idx: indexHit.sectionIndex },
      )
      const indexShot = await takeShot({
        stage: 'xray_index',
        label: 'xray_index',
        chapterTitle: 'X-Ray Index',
        notes: `section=${indexHit.sectionIndex}, ref=${indexHit.href}`,
      })

      if (focusedRef.found) {
        if (focusedRef.inViewport && focusedRef.rect) {
          await page.mouse.click(focusedRef.rect.cx, focusedRef.rect.cy)
          await page.waitForTimeout(450)
        } else {
          await page.evaluate(() => window.__FOLIO_QA__.triggerElementClickFallback('a.xray-ref-link'))
        }
        const landed = await page.evaluate(() => window.__FOLIO_QA__.inspectCurrentView())
        const jumpedBack = landed.ok && landed.sectionIndex !== indexHit.sectionIndex && !landed.isXrayIndex
        summary.index_backlink_ok = jumpedBack
        if (!jumpedBack) {
          issues.push({
            category: 'xray_index_backlink',
            severity: 'error',
            viewport: vp.name,
            message: `Clicking X-Ray index backlink (${indexHit.href}) did not navigate back to body text (stayed at section ${landed.sectionIndex})`,
            location: indexHit.href,
            screenshot: indexShot.filename,
          })
        }
      } else {
        summary.index_backlink_ok = false
      }
    }
  } finally {
    summary.console_errors = consoleErrors.length
    if (consoleErrors.length > 0) {
      summary.details.console_errors = consoleErrors.slice(0, 10)
      issues.push({
        category: 'console_error',
        severity: 'warning',
        viewport: vp.name,
        message: `${consoleErrors.length} browser console/page error(s): ${consoleErrors[0].slice(0, 180)}`,
      })
    }
    await context.close()
  }

  return { summary, issues, screenshots }
}

async function main() {
  const jobPath = process.argv[2]
  if (!jobPath) {
    console.error('Usage: node runner.mjs <job.json>')
    process.exit(2)
  }
  const job = JSON.parse(fs.readFileSync(jobPath, 'utf-8'))
  const runtimeDir = path.resolve(job.runtime_dir)
  const foliateDir = path.join(runtimeDir, 'node_modules', 'foliate-js')
  const req = createRequire(path.join(runtimeDir, 'package.json'))
  const { chromium } = req('playwright-core')

  const shotsDir = path.resolve(job.screenshots_dir)
  fs.mkdirSync(shotsDir, { recursive: true })

  const readerHtmlPath = path.join(__dirname, 'reader.html')
  const { server, baseUrl } = await startLocalServer({
    epubPath: path.resolve(job.epub_path),
    foliateDir,
    readerHtmlPath,
  })

  let browser = null
  try {
    const launchOpts = {
      headless: true,
      args: [
        '--no-first-run',
        '--disable-background-networking',
        '--disable-default-apps',
        '--disable-extensions',
        '--disable-sync',
      ],
    }
    if (job.tmp_dir) {
      fs.mkdirSync(job.tmp_dir, { recursive: true })
      launchOpts.downloadsPath = path.join(job.tmp_dir, 'downloads')
      launchOpts.tracesDir = path.join(job.tmp_dir, 'traces')
    }
    if (job.browser?.executable_path) {
      launchOpts.executablePath = job.browser.executable_path
    } else if (job.browser?.channel) {
      launchOpts.channel = job.browser.channel
    }

    browser = await chromium.launch(launchOpts)

    const allSummaries = []
    const allIssues = []
    const allScreenshots = []
    const shotCounter = { n: 0 }

    for (const vp of job.viewports || []) {
      const res = await runViewportQA(browser, baseUrl, vp, job, shotsDir, shotCounter)
      allSummaries.push(res.summary)
      allIssues.push(...res.issues)
      allScreenshots.push(...res.screenshots)
    }

    const result = {
      ok: allIssues.every(it => it.severity !== 'error'),
      viewports: allSummaries,
      issues: allIssues,
      screenshots: allScreenshots,
    }
    fs.writeFileSync(path.resolve(job.result_path), JSON.stringify(result, null, 2), 'utf-8')
  } finally {
    if (browser) {
      try { await browser.close() } catch {}
    }
    await new Promise(resolve => server.close(() => resolve()))
  }
}

main().catch(err => {
  console.error(err?.stack || String(err))
  process.exit(1)
})
