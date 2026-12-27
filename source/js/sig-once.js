/* 侧栏签名逐字浮现效果：每个会话只在首次访问时播放一次，避免每次翻页都重播 */
(function () {
  try {
    if (sessionStorage.getItem('sig-played')) {
      document.documentElement.classList.add('sig-done');
    } else {
      sessionStorage.setItem('sig-played', '1');
    }
  } catch (e) {}
})();
