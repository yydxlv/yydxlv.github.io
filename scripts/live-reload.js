// 本地预览自动刷新（零依赖）。
//
// 只在 `hexo server` 下生效：`hexo generate`（GitHub Actions 生产构建）
// 不会注入这段脚本，线上站点不受影响。
//
// 原理：注入的脚本每 1.5 秒用 no-store 拉取当前页面的 HTML，
// 内容签名变了就 location.reload()。不需要第二个端口，也不依赖浏览器扩展。
//
// 用法：npx hexo server 后打开 http://localhost:4000 ，
// 在 VS Code 保存文件后浏览器自动刷新。

if (hexo.env.cmd === 'server') {
  const SCRIPT = `
<script>
(function () {
  var last = null;
  function sig(t) {
    var h = 5381, i = t.length;
    while (i) { h = (h * 33) ^ t.charCodeAt(--i); }
    return t.length + ':' + (h >>> 0);
  }
  function check() {
    fetch(location.href, { cache: 'no-store' })
      .then(function (r) { return r.text(); })
      .then(function (t) {
        var s = sig(t);
        if (last === null) { last = s; return; }
        if (s !== last) { location.reload(); }
      })
      .catch(function () {});
  }
  setInterval(check, 1500);
})();
</script>
`;

  hexo.extend.filter.register('after_render:html', function (str) {
    if (str.indexOf('</body>') === -1) return str;
    return str.replace('</body>', SCRIPT + '</body>');
  });
}
