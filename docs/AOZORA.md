# 青空文庫で動かす

## この分析は何をしているか

小説の本文を因果言語モデルに通し、トークンごとの surprisal、すなわち −log P(x_t | x_<t) を nats 単位で得る。
1冊が1本の数値系列になる。
その系列から1冊あたり100個ほどの特徴量を作り、人気指標を予測できるかを著者単位の交差検証で測る。
報告するのは、書誌情報だけのベースラインに対して特徴量を足したときの R² の増分と、その手続きで検出できる効果の大きさである。

同じ手続きを Project Gutenberg と Goodreads で行った結果は [GUTENBERG_REPORT.md](GUTENBERG_REPORT.md) にある。
青空文庫版は、本文を青空文庫に、人気指標を2022年通年アクセスランキングに差し替えたものである。
必要な3つのクラスは `src/novel_popularity/aozora.py` にあり、走らせるだけならコードを書く必要は無い。
**surprisal の計算はまだ実行されていない。**

## 走らせる前に

アクセスランキングは、形式ごとの年間上位500件しか公開されていない。
501位以下はアクセス数0ではなく欠損なので、抽出した作品の大半は人気指標が付かずに落ちる。
ランキングに載っているのは600作品で、そのうち解析の条件（NDC が小説、20,000文字以上）を満たすのは **190作品・54著者**である。
既定値での件数なので、後述の「編集する価値のある箇所」を変えればこの件数も変わる。

ここから、性質の違う制約が2つ生じる。

**問いが変わる。**
報告書の分析では Gutenberg から一様に抽出しているため、ほとんど読まれていない本からよく読まれている本までが標本に入り、そのばらつきを説明できるかを測っている。
青空文庫版に残る190作品はいずれも上位500位に入るため、測れるのは「読まれる作品と読まれない作品を分けるもの」ではなく、「既によく読まれている作品の中で順位を分けるもの」である。
説明すべきばらつきの幅が狭い分だけ R² の増分は小さく出るため、報告書の数値と直接比較することはできない。

**検出力が下がる。**
190作品・54著者という規模は、報告書が評価件数を測った 3,368冊と比べてはるかに小さい。
効果があっても信頼区間がゼロを跨ぐ可能性がその分だけ上がる。
この構成で何が見えるかは、`run_power.py` が出す検出限界（`power_threshold.csv`）で決まる。
**走らせるなら、まずこれを見ること。**

平均評価に相当する列が目録に無いので、outcome は `log_ratings_count` だけになる。
著者の知名度は、同じランキングから作ると outcome を著者ごとに集約したものになるため、統制に使えない。

## 準備

3つの環境変数で置き場所を決める。

| 変数 | 何が入るか |
|---|---|
| `NOVEL_POPULARITY_DATA_DIR` | 入力データ |
| `NOVEL_POPULARITY_OUTPUT_DIR` | 前処理済み本文・surprisal 系列・特徴量表・結果の CSV |
| `HF_HOME` | モデルの重み |

export していないシェルでは、上の2つはリポジトリ直下の `data/` と `outputs/` を指す。

`NOVEL_POPULARITY_DATA_DIR/aozora/` に2つのファイルを置く。

| ファイル | 中身 |
|---|---|
| `cards(青空文庫テキストデータ).zip` | 本文の一括配布。17,156ファイル、Shift_JIS |
| `merged_combined_2022_title.csv` | 目録 `list_person_all_extended` に2022年通年アクセスランキングを結合した表 |

## コマンド

```bash
# 1. 前処理（GPU は要らない）
rye run python scripts/run_pilot.py --n-books 20000 --prose-only \
  --corpus novel_popularity.aozora:AozoraCorpus \
  --popularity novel_popularity.aozora:AozoraRanking \
  --preprocessor novel_popularity.aozora:AozoraLines

# 2. surprisal の計算と特徴量表（GPU が要る）
rye run python scripts/run_pilot.py --n-books 20000 \
  --corpus novel_popularity.aozora:AozoraCorpus \
  --popularity novel_popularity.aozora:AozoraRanking \
  --preprocessor novel_popularity.aozora:AozoraLines

# 3. 予測と検出限界
rye run python scripts/run_power.py
```

**3つのフラグは `run_pilot.py` のどの実行にも付ける。**
前処理は `--prose-only` を付けた実行でしか走らない。
`--n-books` はコーパスから一様無作為に抽出する冊数で、候補数を超える値を指定した場合は候補をすべて対象にする。
人気指標と突き合わせる前の数なので、解析対象の冊数ではない。

意図した設定で走っているかは、ログの次の2行で確認できる。

```
INFO sampled 1122 novels from aozora@... with seed 20260817
INFO 190 of 1122 candidates carry an outcome
```

surprisal の計算は `--shard <番号> --n-shards <台数>` で複数の GPU に分割できる。
分割して走らせた後、`--n-shards 1` でもう一度実行すると、全作品分の特徴量表が作られる。
出力は設定ごとに別のディレクトリへ書き出され、設定一式は各ディレクトリの `manifest.json` にある。
`run_power.py` は既定で最も新しい特徴量表を読み、結果の CSV（`power_observed` / `power_curve` / `power_threshold`）を同じ場所に書く。

## 編集する価値のある箇所

| 変えたいこと | 箇所 |
|---|---|
| 対象作品の範囲（NDC で小説に限定、長さの下限 20,000文字） | `AozoraCorpus` の引数 `fiction_only` と `min_chars`（下記） |
| 青空文庫記法の除去（ルビ・注記・奥付を落とし、外字は残す） | `aozora.py` の `strip_markup` |
| 段落と文末の判定、短い単位を落とす閾値 | `aozora.py` の `AozoraLines`。`min_unit_chars = 10` は青空文庫60冊で測った値 |
| surprisal を計算するモデルと窓 | `--model` / `--window-size` / `--context-prefix` |
| 1冊に要求する長さ、多スケール解析の窓幅 | `--leading-trim` / `--scales`（下記） |
| ベースラインを構成する統制列 | `run_power.py --controls`。既定は `n_tokens` / `original_publication_year` / `log_author_ratings_count` で、3つ目は作れないので警告とともに除かれる |
| 特徴量そのもの | `src/novel_popularity/features/` |

**長さの下限は2箇所にあり、連動している。**
解析に必要なトークン数は `--leading-trim` ＋ `max(--scales)` × 8 ＋ 1 で、既定では 6,144 ＋ 8,192 ＋ 1 である。
`AozoraCorpus` の `min_chars = 20_000` は、これを 0.694 トークン/文字（青空文庫の実測）で割った値のすぐ下に置いてある。
**`--leading-trim` か `--scales` を変えたら `min_chars` も動かすこと。**
下げても候補が増えなければ、解析対象になる作品は増えない。

`LEADING_TRIM` の既定 6,144 は「前付け 2,048 ＋ 窓 4,096」である。
**青空文庫の前付けは0文字で**（無作為に選んだ30作品はいずれも1文字目から本文が始まる）、2,048 は Gutenberg 向けの余裕なので、このコレクションでは根拠が無い。
`--scales` の値は英語で較正されており、1,024トークンは英語で約5,100文字、日本語で約1,480文字にあたる。
日本語でどの値を使うかは未決である。

`min_chars` と `fiction_only` はコマンドラインからは変えられない。
値を与えたインスタンスをモジュール属性として用意し、それを渡す。

```python
# your_module.py
from novel_popularity.aozora import AozoraCorpus

ShorterCorpus = AozoraCorpus(min_chars=17_000)
```

```bash
rye run python scripts/run_pilot.py --corpus your_module:ShorterCorpus ...
```

抽出結果のキャッシュ `pilot_corpus.parquet` はコーパスの `label` でしか照合されず、`label` に `min_chars` は入らない。
**抽出の条件を変えたら `--force` を付けるか、出力ディレクトリを分けること。**
設定の違う surprisal 系列や特徴量表は、1つの解析に混ぜてはならない。

## 別のコレクションで動かす

`--corpus` / `--popularity` / `--preprocessor` は、`novel_popularity.corpus.Corpus`・`novel_popularity.popularity.Popularity`・`novel_popularity.pipeline.Preprocessor` を満たす実装なら何でも受け取る。
`aozora.py` の3クラスが実装例である。
