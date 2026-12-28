/* 块级公式自适应缩放：宽于正文列的 display 公式等比缩小到列宽内，避免横向滚动 */
(function () {
  'use strict';

  function fitOne(c) {
    c.style.zoom = '';
    var cw = c.clientWidth;
    var sw = c.scrollWidth;
    if (!(cw > 0 && sw > cw + 1)) return;
    c.style.zoom = (cw / sw * 0.995).toFixed(4);
    for (var i = 0; i < 3 && c.scrollWidth > c.clientWidth + 1; i++) {
      var z = parseFloat(c.style.zoom) || 1;
      c.style.zoom = (z * c.clientWidth / c.scrollWidth * 0.99).toFixed(4);
    }
  }

  function fitAll() {
    var cs = document.querySelectorAll('.post-content mjx-container[display="true"]');
    for (var i = 0; i < cs.length; i++) {
      var c = cs[i];
      if (c.querySelector('mjx-lazy')) continue; /* 尚未渲染 */
      fitOne(c);
    }
  }

  var timer = null;
  function schedule() {
    if (timer) return;
    timer = setTimeout(function () { timer = null; fitAll(); }, 120);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', schedule);
  else schedule();

  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', schedule);

  /* MathJax（含 ui/lazy）异步渲染，前 30 秒内每秒兜底重跑一次 */
  var n = 0;
  var iv = setInterval(function () { schedule(); if (++n >= 30) clearInterval(iv); }, 1000);
})();
