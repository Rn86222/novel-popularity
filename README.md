# novel-popularity

Goodreads の reader popularity と、LLM が推定する token-level surprisal の temporal structure との関係を分析する研究プロジェクト。

中心的な問いは、人気作品には LLM が推定する contextual predictability / information content の時間的変動に、非人気作品とは異なる特徴が存在するか、である。

- 研究方針・仮説・分析設計: [docs/RESEARCH.md](docs/RESEARCH.md)
- 開発規約: [CLAUDE.md](CLAUDE.md)

## セットアップ

[rye](https://rye.astral.sh/) を使用する（Python 3.12）。

```bash
rye sync
```

## コマンド

```bash
rye run fmt         # ruff format + import 整理
rye run lint        # ruff check
rye run typecheck   # mypy (strict)
rye run test        # pytest
rye run check       # lint + typecheck + test
```

## 構成

```
src/novel_popularity/   ライブラリコード
tests/                  pytest
docs/                   研究方針・設計判断の記録
data/                   入力データ（git 管理外）
outputs/                図表・特徴量・分析結果（git 管理外）
notebooks/              探索用
```
