(() => {
  const $ = (selector, root = document) => root.querySelector(selector);
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const intro = $('#intro');
  const skip = $('#skip');
  const fog = $('#fog');
  const count = $('#count');
  const hero = $('#top');
  let introFrame = 0;

  function finishIntro() {
    if (!intro || intro.hidden) return;
    cancelAnimationFrame(introFrame);
    intro.hidden = true;
    intro.setAttribute('aria-hidden', 'true');
    document.body.classList.remove('playing');
    document.documentElement.style.overflow = '';
    $('#day')?.style.setProperty('--sun', 1);
    document.querySelectorAll('[data-in]').forEach(el => {
      el.style.opacity = '';
      el.style.filter = '';
      el.style.transform = '';
    });
    const arc = $('#arc');
    if (arc) arc.setAttribute('stroke-dasharray', '307.6 427.3');
    if ($('#score')) $('#score').textContent = '72';
    try { sessionStorage.setItem('idocIntro', '1'); } catch (_) { /* storage can be unavailable */ }
  }

  const canPlayIntro = intro && !reducedMotion && !location.hash && window.scrollY < 10;
  let seenIntro = false;
  try { seenIntro = sessionStorage.getItem('idocIntro') === '1'; } catch (_) { /* storage can be unavailable */ }
  if (canPlayIntro && !seenIntro) {
    intro.hidden = false;
    intro.setAttribute('aria-hidden', 'false');
    document.body.classList.add('playing');
    document.documentElement.style.overflow = 'hidden';
    $('#day')?.style.setProperty('--sun', 0);
    const arc = $('#arc');
    const score = $('#score');
    const heroBox = hero?.getBoundingClientRect();
    const width = Math.max(1, Math.ceil((heroBox?.width || innerWidth) / 2));
    const height = Math.max(1, Math.ceil((heroBox?.height || innerHeight) / 2));
    if (fog) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      fog.width = Math.round(width * dpr);
      fog.height = Math.round(height * dpr);
      const ctx = fog.getContext('2d');
      ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
      const started = performance.now();
      const frame = now => {
        const elapsed = (now - started) / 1000;
        const progress = Math.min(1, elapsed / 2.2);
        const reveal = Math.max(0, Math.min(1, (elapsed - 1.15) / 1.0));
        if (ctx) {
          ctx.clearRect(0, 0, width, height);
          const radius = Math.max(width, height) * (.12 + progress * .72);
          const gradient = ctx.createRadialGradient(width * .52, height * .47, radius * .12, width * .52, height * .47, radius);
          gradient.addColorStop(0, 'rgba(190,205,235,.88)');
          gradient.addColorStop(.72, 'rgba(190,205,235,.72)');
          gradient.addColorStop(1, 'rgba(190,205,235,.12)');
          ctx.fillStyle = gradient;
          ctx.fillRect(0, 0, width, height);
          ctx.globalCompositeOperation = 'destination-out';
          const opening = Math.max(width, height) * reveal;
          const clear = ctx.createRadialGradient(width * .52, height * .47, opening * .15, width * .52, height * .47, opening);
          clear.addColorStop(0, 'rgba(0,0,0,1)');
          clear.addColorStop(1, 'rgba(0,0,0,0)');
          ctx.fillStyle = clear;
          ctx.fillRect(0, 0, width, height);
          ctx.globalCompositeOperation = 'source-over';
        }
        if (count) count.textContent = `[ ${String(Math.round(progress * 100)).padStart(2, '0')}% ]`;
        $('#day')?.style.setProperty('--sun', Math.min(1, Math.max(0, (elapsed - 1.45) / .8)));
        const shownScore = Math.round(72 * Math.min(1, Math.max(0, (elapsed - 1.5) / .9)));
        if (score) score.textContent = String(shownScore);
        if (arc) arc.setAttribute('stroke-dasharray', `${307.6 * shownScore / 72} 427.3`);
        document.querySelectorAll('[data-in]').forEach((el, index) => {
          if (elapsed > 1.25 + index * .12) {
            el.style.opacity = '1'; el.style.filter = 'none'; el.style.transform = 'none';
          }
        });
        if (elapsed < 2.55) introFrame = requestAnimationFrame(frame);
        else finishIntro();
      };
      introFrame = requestAnimationFrame(frame);
    } else {
      introFrame = window.setTimeout(finishIntro, 2600);
    }
    skip?.addEventListener('click', finishIntro, { once: true });
  } else if (intro) {
    intro.hidden = true;
    intro.setAttribute('aria-hidden', 'true');
    try { sessionStorage.setItem('idocIntro', '1'); } catch (_) { /* storage can be unavailable */ }
  }

  const nav = $('#nav');
  function updateNav() { nav?.classList.toggle('light', (hero?.getBoundingClientRect().bottom || 0) < 70); }
  window.addEventListener('scroll', updateNav, { passive: true });
  updateNav();

  const reveals = document.querySelectorAll('.reveal, [data-in]');
  if (reducedMotion || !('IntersectionObserver' in window)) {
    reveals.forEach(el => el.classList.add('on'));
  } else {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('on');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12 });
    reveals.forEach(el => observer.observe(el));
  }

  if (hero && !reducedMotion) {
    hero.addEventListener('pointermove', event => {
      const rect = hero.getBoundingClientRect();
      hero.style.setProperty('--pointer-x', `${event.clientX - rect.left}px`);
      hero.style.setProperty('--pointer-y', `${event.clientY - rect.top}px`);
    }, { passive: true });
  }

  const file = $('#file');
  const drop = $('#drop');
  const name = $('#fname');
  const submit = $('#go');
  const message = $('#msg');
  const form = $('#form');
  const pick = $('#pick');
  const documentType = $('#document-type');
  function updateSubmitState() {
    if (submit) submit.disabled = !(file?.files?.length && documentType?.value);
  }

  function updateFile(selected) {
    if (!selected) return;
    if (name) name.textContent = selected.name;
    updateSubmitState();
    if (message) message.textContent = '';
  }
  file?.addEventListener('change', () => updateFile(file.files?.[0]));
  documentType?.addEventListener('change', updateSubmitState);
  pick?.addEventListener('click', () => {
    file?.click();
  });

  if (drop) {
    for (const type of ['dragenter', 'dragover']) {
      drop.addEventListener(type, event => {
        event.preventDefault();
        drop.classList.add('is-dragging');
      });
    }
    for (const type of ['dragleave', 'drop']) {
      drop.addEventListener(type, event => {
        event.preventDefault();
        drop.classList.remove('is-dragging');
      });
    }
    drop.addEventListener('drop', event => {
      const selected = event.dataTransfer?.files?.[0];
      if (!selected || !file) return;
      try {
        const transfer = new DataTransfer();
        transfer.items.add(selected);
        file.files = transfer.files;
        updateFile(selected);
      } catch (_) {
        if (message) message.textContent = 'Use Choose a file to select this document.';
      }
    });
  }

  form?.addEventListener('submit', () => {
    if (submit) {
      submit.disabled = true;
      submit.textContent = 'Uploading…';
    }
    if (message) message.textContent = 'Uploading your document…';
  });

  if ($('.home-error')) {
    $('#upload')?.scrollIntoView({ behavior: 'auto' });
    $('.home-error')?.focus({ preventScroll: true });
  }

  // A restrained canvas illustration echoes the approved reference. It is static
  // when reduced motion is enabled and never obscures the page controls.
  function paint(canvas, daytime) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, rect.width);
    const height = Math.max(1, rect.height);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const cx = width * (daytime ? .73 : .72);
    const cy = height * (daytime ? .5 : .44);
    const glow = ctx.createRadialGradient(cx, cy, 8, cx, cy, Math.max(width, height) * .7);
    glow.addColorStop(0, daytime ? 'rgba(44,104,176,.25)' : 'rgba(27,66,127,.32)');
    glow.addColorStop(1, 'rgba(0,15,42,0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = daytime ? 'rgba(191,215,244,.08)' : 'rgba(137,173,223,.09)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 7; i++) {
      ctx.beginPath();
      ctx.ellipse(cx, cy, 95 + i * 52, 42 + i * 23, -.2, 0, Math.PI * 2);
      ctx.stroke();
    }
    for (let i = 0; i < 46; i++) {
      const x = (i * 137.5) % width;
      const y = (i * 79.3) % height;
      ctx.fillStyle = `rgba(220,232,250,${.16 + (i % 4) * .08})`;
      ctx.beginPath();
      ctx.arc(x, y, i % 9 === 0 ? 1.7 : .8, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  function redraw() { paint($('#night'), false); paint($('#day'), true); }
  redraw();
  window.addEventListener('resize', redraw, { passive: true });
})();
