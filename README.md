# novel-popularity

小説の本文を言語モデルに通してトークンごとの surprisal の系列を作り、その系列を分析する研究プロジェクト。対象は Project Gutenberg（英語）と青空文庫（日本語）の小説。

系列をどう分析するかは設計し直している途中である。削除した旧コードと旧文書（特徴量による人気の予測、GECO、文体の分析など）は、タグ `v0-gutenberg-report` に残してある。

## 文書

- [docs/pipeline.md](docs/pipeline.md) — surprisal の系列の作り方と、各段の設定をどう決めたか
- [docs/measurement-log.md](docs/measurement-log.md) — 測定と結果の日付順の記録
- [docs/references.md](docs/references.md) — 先行研究と、実装が使う手法の出典
- [docs/research-plan.md](docs/research-plan.md) — 研究の問いと、それに答える実験
- [CLAUDE.md](CLAUDE.md) — 開発規約

## セットアップ

[rye](https://rye.astral.sh/) を使う（Python 3.12）。

```bash
rye sync
```

`torch` は CUDA 12.6 ビルドに固定してある。ホストのドライバが CUDA 12.2 系で、PyPI 既定の CUDA 13 ビルドは初期化に失敗するため（CUDA 12.x のマイナーバージョン互換で動作する）。

### 環境変数

| 変数 | 何が入るか |
|---|---|
| `NOVEL_POPULARITY_DATA_DIR` | 入力データ（Gutenberg の HTML、青空文庫の配布ファイル、Goodreads のダンプ） |
| `NOVEL_POPULARITY_OUTPUT_DIR` | 抽出した本の一覧・前処理済み本文・surprisal 系列 |
| `HF_HOME` | モデルの重みと Gutenberg の目録（`sedthh/gutenberg_english`） |

export していないシェルでは、上の2つはリポジトリ直下の `data/` と `outputs/` を指す。`HF_HOME` は Hugging Face 側の既定に従う。

## コマンド

```bash
rye run fmt         # ruff format + import 整理
rye run lint        # ruff check
rye run typecheck   # mypy (strict)
rye run test        # pytest（GPU テストは除外）
rye run check       # lint + typecheck + test
rye run test -m gpu # 実モデルを使う統合テスト

# surprisal の系列を作る（詳細は docs/pipeline.md）
rye run python scripts/fetch_gutenberg_html.py   # 選択の候補すべての HTML を rsync ミラーから取得
rye run python scripts/compute_surprisal.py --corpus aozora --model <HF の id> --n-books 200 --prose-only
rye run python scripts/compute_surprisal.py --corpus aozora --model <HF の id> --n-books 200
rye run python scripts/aggregate_units.py outputs/scores/<run>   # 文・段落・章ごとに集計
rye run python scripts/audit_extraction.py   # 候補すべての本文の取り出しを記録し、選択のキャッシュを埋める
rye run python scripts/carry_over_scores.py --from-scores outputs/scores/<run> --min-words <n> --max-words <n> --n-books <n>   # 本文が変わらない本の結果を新しい取り出しの版へ写す
rye run python scripts/list_scores.py [--text-id <id>]   # 計算済みの surprisal を、実行ごとの設定と冊数で一覧する

# Goodreads のダンプを取得する（人気の指標に使う場合）
rye run python scripts/fetch_goodreads.py
rye run python scripts/match_goodreads.py --min-words <n> [--max-words <n>]   # 選ばれる本すべてを Goodreads の作品に照合する
rye run python scripts/audit_matches.py outputs/goodreads/<run> --n <n> --seed <seed>   # 照合を読んで確かめるための標本と印を書き出す

# docs/research-plan.md の実験（引数は計画の記号に対応する。未定の値に既定値は置いていない）
rye run python scripts/compute_surprisal.py --corpus gutenberg --model <p_theta> --dtype <dtype> --window-size <n> --context-prefix <L> --entropy --min-words <n> [--max-words <n>] --n-books 100000 --only-matched <matches.parquet>   # S_tok・H_tok・U のもとになるトークンごとの surprisal と entropy（語数の範囲ごとに1回）
rye run python scripts/aggregate_units.py outputs/scores/<run>   # 文ごとの surprisal の平均・分散と entropy の平均
rye run python scripts/measure_semantic.py --matches <matches.parquet> --prose-run <slug> [<slug> ...] --min-words <W_min> --max-words <W_max> --model <p_theta> --dtype <dtype> --context-tokens <L> --n-sentences <m> --n-continuations <K> --max-new-tokens <T_max> --embedder <e> --batch-size <n> --seed <seed> [--window-tokens <W>] [--extend <K の小さい run>] [--random-order] [--reverse]   # 選んだ文の S_sem・H_sem（GPU、再開可）
rye run python scripts/build_features.py --matches <matches.parquet> [--scores outputs/scores/<run> ...] [--semantic outputs/semantic_measures/<run> ...] --volatility-chunk-words 500 --speed-chunk-words 250 --n-parts 5 --n-windows 100 --window-words 10000 --smoothing-width 3 --min-trend-length <lambda> --n-permutations <P> --seed <seed>   # 本ごとの系列の形の特徴量と二分割の特徴量
rye run python scripts/compare_reliability.py outputs/features/<run> [...] --n-boot <n> --level <share> --seed <seed>   # 特徴量の二分割の信頼性を並べる
rye run python scripts/estimate_contributions.py --features outputs/features/<run> --outcome ratings_count|average_rating [--min-ratings <n_min>] --folds <G> --repeats <C> --inner-folds <n> --alphas <a> ... --n-boot <N_boot> --seed <seed> [--jobs <n>]   # 単独・独自・重なりの寄与と信頼区間（再開可）
```

## 構成

```
src/novel_popularity/
  corpus/       コーパス（Gutenberg、青空文庫）の抽出と前処理
  surprisal/    言語モデルによる surprisal の計算
  measures/     文の選び方、意味的類似度による量（続きの生成）、文ごとのトークンの量の表、長さの調整
  analysis/     系列の形の特徴量、共変量、リッジ回帰による予測の改善とブートストラップ
  popularity/   本ごとの人気の指標（本文の外のデータ）
    goodreads/  Goodreads のダンプの取得・読み込み・Gutenberg との照合
    aozora.py   青空文庫の2022年アクセスランキングの読み込み
  pipeline.py   抽出 → 前処理 → surprisal の計算の各段と、その出力の置き場所
  config.py     データと出力の置き場所、実行ごとの設定の記録
  download.py   再開できるダウンロード
scripts/        実行するもの
tests/          pytest
docs/           文書
data/           入力データ（git 管理外）
outputs/        出力（git 管理外）
                  corpus/<日付>_<コーパス>_n<冊数>_seed<seed>/
                  prose/<日付>_<コーパス>_<前処理>/
                  scores/<日付>_<モデル>_<窓>_<前処理>/
                  goodreads/<日付>_<コーパス>_<照合の規則>/matches.parquet
                  semantic_measures/<日付>_<モデル>_<L・m・K>/<text_id>.parquet
                  features/<日付>_<測定>_<B・w>/books.parquet, halves.parquet
                  estimates/<日付>_<特徴量>_<指標>/intervals.csv ほか
                  設定ごとに別ディレクトリ。manifest.json に設定一式が入る
```

`/data/rn86/novel-popularity/outputs/scores/2026-08-22_qwen3-1.7b-base-ea980cb_w4096-c2048_sentences-sat-12l-sm-d70c72a/` は、Goodreads と照合できた Gutenberg 3,541冊を `Qwen/Qwen3-1.7B-Base` で計算したもので、今の選択とは選び方が違う。今後は使わないが、消さずに残してある。
