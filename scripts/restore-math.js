// 行内公式还原。
//
// 背景：marked 会把行内公式里的 * 当成斜体强调（\beta_1^* → \beta_1^<em>），
// _ 当成下划线强调，破坏 LaTeX。所以 md 里行内公式存成 hex 占位符
// @@MI<hex>@@（只含 0-9a-f，marked 不会动），渲染完成后在这里解码还原成 $...$。
// 还原时做 HTML 转义：x_{<t} 里的 <t 会被浏览器当成标签开头，吞掉整段文本。
hexo.extend.filter.register('after_render:html', function (str) {
  if (str.indexOf('@@MI') === -1) return str;
  return str.replace(/@@MI([0-9a-f]+)@@/g, function (match, hex) {
    try {
      var tex = Buffer.from(hex, 'hex').toString('utf8');
      tex = tex.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      return '$' + tex + '$';
    } catch (e) {
      return match;
    }
  });
});
