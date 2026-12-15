// 给站内 CSS / JS 链接追加 ?v=<commit hash>，解决浏览器长期缓存导致的新样式不生效。
// hash 只在仓库内容变化时才变，所以未改动的资源仍走缓存。
const { execSync } = require('child_process');

let version;
try {
  version = execSync('git rev-parse --short HEAD', { stdio: ['ignore', 'pipe', 'ignore'] })
    .toString()
    .trim();
} catch (e) {
  // 取不到 git 信息时（无 .git 的环境）退回到时间戳
  version = Date.now().toString(36);
}

hexo.extend.filter.register('after_render:html', function (str) {
  return str
    .replace(/(href="\/css\/[^"?]+\.css)"/g, '$1?v=' + version + '"')
    .replace(/(src="\/js\/[^"?]+\.js)"/g, '$1?v=' + version + '"');
});
