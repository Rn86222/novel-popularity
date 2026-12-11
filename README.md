# novel-popularity

Goodreads の reader popularity と、LLM が推定する token-level surprisal の temporal structure との関係を分析する研究プロジェクト。

中心的な問いは、人気作品には LLM が推定する contextual predictability / information content の時間的変動に、非人気作品とは異なる特徴が存在するか、である。

## 文書

- [docs/GUTENBERG_REPORT.md](docs/GUTENBERG_REPORT.md) — 結果の報告書。用語の定義から結論まで、これ単体で完結している
- [docs/AOZORA.md](docs/AOZORA.md) — 青空文庫でこのパイプラインを走らせる手順。何を用意し、
  何を決める必要があり、この構成では何が測れないか。別のコレクションへ広げる場合のプロトコルは最終節にある
- [docs/FEATURE_REVIEW_2026-11.md](docs/FEATURE_REVIEW_2026-11.md) — surprisal のどの特徴量を見るべきかを見直した結果のまとめ（2026年11月）
- [docs/SURPRISAL_FEATURE_REVIEW.md](docs/SURPRISAL_FEATURE_REVIEW.md) — surprisal のどの特徴量を見るべきかを見直した結果のまとめ
- [docs/GECO_LONG_CONTEXT.md](docs/GECO_LONG_CONTEXT.md) — 読者が本の遠くの文脈を使って次の語を予測しているかを、視線計測で検証する計画（2026-11-12 実施。結果は FINDINGS.md）
- [docs/EXPECTATION_VIOLATION.md](docs/EXPECTATION_VIOLATION.md) — 確信を裏切る展開が小説を面白くするかを、続きを書かせて測る計画（保留。必要なデータが無い）
- [docs/PLOT_CONNECTEDNESS.md](docs/PLOT_CONNECTEDNESS.md) — 出来事が遠くまでつながった小説ほど評価が高いかを、区間の要約で測る計画（保留。測度が語の再出現と区別できない）
- [docs/STYLE_PREDICTABILITY.md](docs/STYLE_PREDICTABILITY.md) — surprisal と評価の関係が、語の頻度と文脈による予測しやすさのどちらから来るかを調べる計画（2026-11-12 実施。どちらも予測を改善しない）
- [docs/REFERENCES.md](docs/REFERENCES.md) — 先行研究と、実装が使う手法の出典
- [docs/FINDINGS.md](docs/FINDINGS.md) — 日付順の作業ログ。**外部向けではない**（後の項が前の項を撤回している箇所がある）
- [archive/README.md](archive/README.md) — 使わなくなった分析の索引。何を試して何が出なかったか
- [CLAUDE.md](CLAUDE.md) — 開発規約

## セットアップ

[rye](https://rye.astral.sh/) を使用する（Python 3.12）。

```bash
rye sync
```

`torch` は CUDA 12.6 ビルドに固定してある。ホストのドライバが CUDA 12.2 系で、PyPI 既定の
CUDA 13 ビルドは初期化に失敗するため（CUDA 12.x のマイナーバージョン互換で動作する）。

### 環境変数

モデルの重みも中間データも大きいため、置き場所を3つの環境変数で指定できる。

| 変数 | 何が入るか |
|---|---|
| `NOVEL_POPULARITY_DATA_DIR` | 入力データ（Goodreads のダンプ、コーパス） |
| `NOVEL_POPULARITY_OUTPUT_DIR` | 前処理済み本文・surprisal 系列・特徴量表・結果の CSV |
| `HF_HOME` | モデルの重み |

export していないシェルでは、上の2つはリポジトリ直下の `data/` と `outputs/` を指す。
`HF_HOME` は Hugging Face 側の既定に従う。

## コマンド

```bash
rye run fmt         # ruff format + import 整理
rye run lint        # ruff check
rye run typecheck   # mypy (strict)
rye run test        # pytest（GPU テストは除外）
rye run check       # lint + typecheck + test
rye run test -m gpu # 実モデルを使う統合テスト
```

## 構成

```
src/novel_popularity/   ライブラリコード（再利用される処理はすべてここ）
scripts/                実行可能な分析（現に使うもの）
tests/                  pytest
docs/                   報告書・文献・作業ログ
archive/                使わなくなったコード（rye run check の対象外）
data/                   入力データ（git 管理外）
outputs/                図表・特徴量・分析結果（git 管理外）
                          prose/<日付>_<前処理>/
                          scores/<日付>_<モデル>_<窓>_<前処理>/
                          設定ごとに別ディレクトリ。manifest.json に設定一式が入る
```

`data/` と `outputs/` の実体は、上記の環境変数でリポジトリ外を指せる。
