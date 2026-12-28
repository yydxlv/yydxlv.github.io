#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把薛定谔桥全书翻译的 10 篇分章帖子合并成单页文章，并删除分章帖子。"""
import os
import re

POSTS = os.path.join(os.getcwd(), 'source', '_posts')

CHAPTERS = [
    ('1', '静态 Schrödinger 桥问题', '2026-12-29-sb-ch1-static-schrodinger-bridge.md'),
    ('2', '动态 Schrödinger 桥问题', '2026-12-29-sb-ch2-dynamic-schrodinger-bridge.md'),
    ('3', '作为最优控制的 Schrödinger 桥问题', '2026-12-29-sb-ch3-optimal-control.md'),
    ('4', '构造 Schrödinger 桥', '2026-12-29-sb-ch4-building-schrodinger-bridges.md'),
    ('5', 'Schrödinger 桥问题的变体', '2026-12-29-sb-ch5-variations.md'),
    ('6', '用 Schrödinger 桥做生成式建模', '2026-12-29-sb-ch6-generative-modeling.md'),
    ('7', '从连续状态空间到离散状态空间', '2026-12-29-sb-ch7-discrete-state-space.md'),
    ('8', 'Schrödinger 桥生成式建模的应用', '2026-12-29-sb-ch8-applications.md'),
    ('9', '结论', '2026-12-29-sb-ch9-conclusion.md'),
]

CH0 = '2026-12-29-sb-ch0-preface-notation.md'
OUT = os.path.join(POSTS, '2026-12-29-schrodinger-bridges-full-translation.md')
OVERVIEW = os.path.join(POSTS, '2026-12-28-schrodinger-bridges.md')
MARKER = '<span id="no-heading-num" hidden></span>'


def body_of(fn):
    s = open(os.path.join(POSTS, fn), encoding='utf-8').read().replace('\r\n', '\n')
    i = s.find(MARKER)
    assert i >= 0, fn
    s = s[i + len(MARKER):]
    lines = [ln for ln in s.split('\n') if not ln.startswith('> **全文翻译**')]
    return '\n'.join(lines).strip('\n')


def main():
    ch0 = body_of(CH0)
    i = ch0.find('\n## 前言')
    assert i > 0
    ch0 = ch0[:i].strip('\n')

    parts = [ch0]
    for n, t, fn in CHAPTERS:
        b = body_of(fn)
        b = re.sub(r'(?m)^## ', '### ', b)
        parts.append('## 第 %s 章 %s\n\n%s' % (n, t, b))

    fm = ('---\n'
          'title: "薛定谔桥基础：全文翻译"\n'
          'date: 2026-12-29 10:00:00\n'
          'categories: ["论文精读"]\n'
          'tags: ["Schrödinger 桥", "最优传输", "生成式建模"]\n'
          'mathjax: true\n'
          '---\n\n<!-- -->\n\n<!--more-->\n\n' + MARKER + '\n\n'
          '> **全文翻译**：译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》'
          '（arXiv 2603.18992）。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)'
          '　·　[全书导读](/2026/12/28/schrodinger-bridges/)\n\n')

    out = fm + '\n\n'.join(parts) + '\n'
    open(OUT, 'w', encoding='utf-8', newline='\n').write(out)

    # 更新导读文章里的链接行
    s = open(OVERVIEW, encoding='utf-8').read().replace('\r\n', '\n')
    i = s.find('**逐章全文翻译**')
    if i >= 0:
        j = s.find('\n', i)
        new = '**全文翻译**：[薛定谔桥基础：全文翻译](/2026/12/29/schrodinger-bridges-full-translation/)（摘要 + 第 1–9 章，单页）'
        s = s[:i] + new + s[j:]
        open(OVERVIEW, 'w', encoding='utf-8', newline='\n').write(s)

    # 删除分章帖子
    for _, _, fn in CHAPTERS:
        os.remove(os.path.join(POSTS, fn))
    os.remove(os.path.join(POSTS, CH0))

    print('merged post written:', len(out), 'chars')


if __name__ == '__main__':
    main()
