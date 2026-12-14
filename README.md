# yydxlv.github.io

个人博客，基于 Hexo 8 + [Next](https://theme-next.js.org/) 主题，通过 GitHub Actions 自动构建部署到 GitHub Pages。

## 写作

在 `source/_posts/` 下新建 Markdown 文件即可，命名 `YYYY-MM-DD-标题.md`：

```yaml
---
title: 文章标题
date: 2026-12-14 10:00:00
categories: [分类名]
tags: [标签名]
mathjax: true        # 需要数学公式时加上
---
```

正文开头保留 `<!-- -->` 和 `<!--more-->` 两行——它们让首页只显示标题链接，点击标题才进入全文。

推送到 `master` 后 GitHub Actions 会自动构建并发布（约 1–2 分钟）。

## 本地预览

```bash
npm install
npm run server     # http://localhost:4000
npm run build      # 生成到 public/
```

## 目录

| 路径 | 说明 |
|---|---|
| `_config.yml` | Hexo 站点配置（标题、作者、URL 结构、搜索索引） |
| `_config.next.yml` | Next 主题配置（布局、菜单、暗色模式、搜索、公式、评论） |
| `source/_posts/` | 文章 |
| `source/_data/body-end.njk` | giscus 评论注入脚本 |
| `source/images/` | 头像等静态资源 |
| `.github/workflows/deploy.yml` | 自动构建部署 |

## 功能

- 单栏极简布局（Muse）、暗色模式
- 全文搜索（本地索引，不依赖后端）
- 标签 / 分类 / 归档页
- 数学公式（MathJax，需在 front-matter 标注 `mathjax: true`）
- 代码高亮 + 复制按钮
- 评论：[giscus](https://giscus.app)（基于 GitHub Discussions）
