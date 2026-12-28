/* 给定理/证明类段落加背景 class：按段首加粗标签识别。
   定义/定理/引理/命题/推论/注记/Box/算法 → thm-lead；证明/推导/直觉/第 N 步 → proof-lead */
(function () {
  'use strict';

  var THM = /^(定义|定理|引理|命题|推论|注记|Box|算法)\s*[0-9A-Za-z]/;
  var PROOF = /^(证明|推导|直觉|证明概要|证明梗概|第\s*\d+\s*步|步骤)/;

  function mark() {
    var ps = document.querySelectorAll('.post-content p');
    for (var i = 0; i < ps.length; i++) {
      var p = ps[i];
      if (p.classList.contains('thm-lead') || p.classList.contains('proof-lead')) continue;
      var f = p.firstElementChild;
      if (!f || f.tagName !== 'STRONG') continue;
      var t = (f.textContent || '').trim();
      if (THM.test(t)) p.classList.add('thm-lead');
      else if (PROOF.test(t)) p.classList.add('proof-lead');
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mark);
  else mark();
})();
