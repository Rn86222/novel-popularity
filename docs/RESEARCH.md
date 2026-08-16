# Research Direction: Goodreads × LLM Surprisal × Popularity

## 研究概要

Goodreads Book Graph に収録された大量の小説を対象として、LLM が各作品を読んだ際の token-level surprisal の時系列を計算し、その temporal structure と作品の popularity の関係を分析する。

中心的な問いは、

> 人気作品には、LLM が推定する contextual predictability / information content の時間的変動に、非人気作品とは異なる特徴が存在するか？

である。

ここでいう surprisal は、人間にとっての「物語上の意外さ」そのものではなく、LLM にとっての token の予測困難性（model-estimated information content）として扱う。

## 研究上の位置づけ

現時点で確認されている関連研究には、以下の方向性がある。

- Wan & McAuley (2018), "Item Recommendation on Monotonic Behavior Chains"
  - Goodreads Book Graph を用いた代表的研究。
  - ユーザーの `want-to-read`、`read`、rating 等の行動を利用して推薦を扱う。
  - 本研究における Goodreads の popularity / reader behavior の利用方法を考える上で重要。

- Wan et al. (2019), "Fine-Grained Spoiler Detection from Large-Scale Review Corpora"
  - Goodreads の大規模レビューを NLP に利用。
  - 本研究で popularity とレビュー量等を関連づける際の背景となる。

- Tsipidi et al. (2024), "Surprise! Uniform Information Density Isn't the Whole Story: Predicting Surprisal Contours in Long-form Discourse"
  - token-level surprisal を文章中の information contour として扱う。
  - 長文における surprisal の temporal / discourse-level structure を扱っており、本研究の方法論的に特に重要。

- Mıhcı (2026), "There Is No Aesthetic Surprisal Arc: What Token Surprisal Does and Doesn't Reveal About Machine-Generated Text and Writing Quality"
  - token-level surprisal を平滑化し、global arc や spectral features 等を用いて writing quality との関係を検討。
  - 単純な global "aesthetic surprisal arc" には否定的な結果。
  - 本研究では quality ではなく reader popularity を outcome とすることで、関連する研究上の問いを設定できる可能性がある。

- Oh & Schuler (2023)
  - Transformer-based language model の surprisal と human reading behavior の関係を検討。
  - surprisal を人間の心理的な「意外さ」と同一視しないための重要な注意点。

現時点では、「Goodreads の popularity と、小説全体の LLM surprisal contour / temporal structure を直接結びつける研究」は主要文献上では明確には確認されておらず、この組み合わせ自体に研究上の空白がある可能性がある。

## 中心仮説

単純な仮説として、

> 人気作品ほど surprisal が高い／低い

と考えるのではなく、

> 人気作品では、平均 surprisal そのものよりも、surprisal の時間的な変動構造に特徴がある。

という仮説を優先する。

特に以下のような multi-scale temporal structure に注目する。

- surprisal の平均値
- surprisal の分散・変動性
- burstiness
- lag autocorrelation
- local peaks / valleys
- change points
- low-frequency structure
- high-frequency structure
- spectral entropy
- dominant frequency
- spectral slope
- 作品全体を正規化した global contour
- 異なる時間スケールでの fluctuation

## Goodreads における popularity

`average_rating` だけを popularity とみなさない。

Goodreads Book Graph では、少なくとも以下を区別して扱う。

- `ratings_count`
- `text_reviews_count`
- `read` に関連するユーザー数
- `want-to-read` に関連するユーザー数
- その他利用可能な reader interaction
- `average_rating`

primary popularity measure の候補としては、

`log(1 + ratings_count)`

のような log-transformed count をまず検討する。

ただし、以下を別々の outcome として分析することも重要。

- 読者規模
- rating の高さ
- review engagement
- want-to-read の多さ

重要なのは、

> highly rated ≠ highly popular

を明確に区別することである。

## 基本的なデータ構造

各作品 `b` に対して、

`S_b = (s_1, s_2, ..., s_T)`

という token-level surprisal sequence を得る。

各 token について、

`s_t = -log P(x_t | x_<t)`

とする。

作品ごとに sequence length が異なるため、作品間で temporal structure を比較するときには、必要に応じて作品内の位置を `[0, 1]` に正規化する。

例えば 100 bins に resample して、

`S_b(1), S_b(2), ..., S_b(100)`

として global contour を比較する。

## 初期の特徴量候補

### Level

- mean surprisal
- median surprisal
- quantiles
- trimmed mean

### Variability

- variance
- standard deviation
- coefficient of variation
- interquartile range
- mean absolute deviation

### Local dynamics

- successive-difference variance
- mean absolute successive difference
- local peak density
- peak height
- peak width
- valley density
- change-point statistics

### Temporal dependence

- lag-1 autocorrelation
- lag-k autocorrelation
- autocorrelation decay
- partial autocorrelation

### Frequency-domain features

- Fourier power spectrum
- low-frequency power
- high-frequency power
- low/high frequency power ratio
- dominant frequency
- spectral entropy
- spectral slope

### Global contour

作品を一定数の bins に正規化し、

- bin-wise mean
- bin-wise variance
- early/middle/late slope
- area under curve
- curvature
- location of global maxima/minima
- functional PCA components

などを検討する。

単純な平均 contour だけに依存しない。

## 重要な研究上の注意

### Surprisal と narrative surprise を区別する

LLM surprisal は、

> token が language model にとってどれだけ予測困難か

を測るものであり、

> 読者にとってどれだけ意外な出来事だったか

を直接測定するものではない。

したがって、論文では "narrative surprise" と安易に呼ばず、

- model-estimated information content
- contextual predictability
- token surprisal
- information contour

などの表現を基本とする。

### 単純な global arc に依存しない

作品全体の surprisal を一本の山型・谷型の curve に還元すると、構造を過度に単純化する可能性がある。

特に先行研究では、global "aesthetic surprisal arc" が writing quality を説明するとは限らないことが示唆されている。

したがって、本研究では global contour に加えて multi-scale temporal features を重視する。

### confound を強く意識する

surprisal は以下の要因の影響を受ける可能性がある。

- lexical frequency
- tokenization
- sentence length
- vocabulary
- genre
- publication year
- book length
- author
- series
- narrative viewpoint
- dialogue / narration の比率
- 固有名詞の多さ
- LLM の学習データへの exposure

特に popularity と genre、publication year、author popularity には強い相関が予想される。

## 必要な control variables

少なくとも以下を候補とする。

- book length
- publication year
- genre
- author popularity
- series membership
- author の平均 rating
- author の ratings count
- lexical statistics
- token count
- mean lexical frequency
- vocabulary richness

可能なら author-level random effects / fixed effects や genre-level controls も検討する。

## LLM に関する設計

surprisal は LLM に依存するため、単一モデルだけで結論を出さないことを目指す。

可能であれば複数の language model を比較し、

> popularity と temporal surprisal structure の関係が model-specific なのか、model-independent なのか

を検証する。

比較時には、

- tokenizer
- vocabulary
- context window
- model size
- causal LM かどうか
- 文脈長の制約

を記録する。

長編小説では context window の制約が特に重要。

## データリークへの注意

Goodreads の popular books は LLM の pretraining corpus に含まれている可能性が高い。

そのため、LLM surprisal が低い理由として、

> 作品そのもの、あるいは作品に関する大量の online text をモデルが事前学習している

可能性がある。

これは popularity との関係を人工的に強める可能性がある。

可能なら、

- 比較的新しい出版作品
- LLM の cutoff より後の作品
- 複数モデル
- exposure の異なる作品群

などを用いた robustness analysis を行う。

## 推奨する最初の実験

最初から複雑なモデルを作らず、以下の最小実験を行う。

1. Goodreads Book Graph から十分な冊数の英語小説を抽出する。
2. popularity を `log(1 + ratings_count)` で定義する。
3. popularity の上位・中位・下位から作品をサンプリングする。
4. 各作品について token-level surprisal を計算する。
5. 作品内の位置を正規化する。
6. 100 bins 程度に resample する。
7. popular / non-popular の mean contour を比較する。
8. mean、variance、burstiness、autocorrelation を比較する。
9. Fourier / spectral features を比較する。
10. genre、publication year、book length 等を control した回帰を行う。

この段階で effect が存在するかを確認してから、より複雑な representation や prediction model に進む。

## より発展的な分析

### Popularity prediction

`surprisal features → popularity`

という予測問題として定式化する。

比較対象として、

- metadata only
- lexical features only
- surprisal statistics only
- surprisal temporal features only
- metadata + lexical + surprisal

を比較する。

surprisal-based features が metadata-only baseline を超えるかを検証する。

### Functional data analysis

各作品の normalized surprisal contour を functional observation として扱う。

Functional PCA 等によって、

- rising/falling pattern
- early-vs-late information density
- oscillatory pattern

などの latent dimensions を抽出し、popularity との関係を調べる。

### Clustering

surprisal contour / spectral representation によって作品を clustering し、

> 特定の information-dynamic cluster に人気作品が過剰代表されるか

を検証する。

### Popularity を連続値として扱う

上位10% vs 下位10% のような二値分類だけでなく、

`log(ratings_count)`

を continuous outcome とする。

これにより arbitrary threshold に依存しない分析にする。

## 重要な帰無仮説

以下を明示的に検定する。

- H0: popularity と mean surprisal に関係はない。
- H0: popularity と surprisal variance に関係はない。
- H0: popularity と burstiness に関係はない。
- H0: popularity と temporal autocorrelation に関係はない。
- H0: popularity と spectral structure に関係はない。
- H0: popularity と normalized global contour に関係はない。

さらに、

> popularity との関係が genre / year / author popularity / book length を control した後にも残るか

を重要な robustness question とする。

## 研究上の中心的な仮説

現段階では以下を最も有望な仮説として保持する。

> 人気作品は、単純に information content が高い／低いのではなく、information content の temporal organization に特徴を持つ。

特に、

> 人気作品では、読者が処理する information の fluctuation が、単一スケールではなく複数の時間スケールにわたって組織されている可能性がある。

という multi-scale information dynamics 仮説を重視する。

## 最終的に目指す研究貢献

理想的には、

1. Goodreads Book Graph による大規模な reader popularity の定量化
2. LLM surprisal による小説の information dynamics の定量化
3. token-level sequence を book-level temporal representation に変換する方法の提案
4. popularity と surprisal temporal structure の統計的関係の検証
5. genre、author、publication year 等を考慮した robustness analysis
6. 「writing quality」ではなく「reader popularity」と information dynamics の関係について新しい empirical evidence を提示

を研究上の貢献とする。

## 現時点での研究タイトル案

"Information Dynamics and Literary Popularity: An Analysis of LLM Surprisal Contours in Goodreads Books"

または、

"Do Popular Books Have Distinctive Information Dynamics? A Large-Scale Analysis of LLM Surprisal and Goodreads Popularity"

## 今後の最優先タスク

1. 関連研究の体系的な literature review を行う。
2. Goodreads Book Graph の popularity 指標を確定する。
3. 利用可能な英語小説 corpus を確定する。
4. LLM と surprisal computation の方法を確定する。
5. 小規模な pilot study で surprisal contour を可視化する。
6. 人気作品・非人気作品の contour に視覚的な差が存在するか確認する。
7. effect size と statistical significance を検討する。
8. confound を統制した分析に進む。
9. 複数 LLM による robustness analysis を行う。
10. 必要に応じて spectral / functional representation を導入する。

## 研究の基本姿勢

単に「人気作品には美しい surprisal curve がある」という物語を探すのではなく、

> popularity と information dynamics の間に再現可能で統計的に頑健な関係が存在するか

を検証する。

特に negative result も重要な成果として扱う。

単純な global surprisal arc が存在しない場合でも、

- burstiness
- temporal dependence
- spectral structure
- multi-scale organization

のいずれかに popularity signal が存在する可能性を検討する。

## 未解決の設計論点

以下は方針として未決定であり、実装に入る前に決める必要がある。決定したものは本文側に反映し、この節から削除する。

### 1. 本文コーパスの入手経路（最優先）

Goodreads Book Graph はメタデータとレビューを提供するが、**小説の本文は含まない**。したがって本文は別経路で調達する必要があり、この選択が corpus の年代・ジャンル・規模、ひいては研究全体の外的妥当性を規定する。

特に、本文を合法的に入手しやすい経路（パブリックドメイン中心のアーカイブ等）は年代が古い側に強く偏るため、「LLM の cutoff より後の作品で leakage を検証する」という robustness 方針と両立しない可能性がある。leakage 対策をどこまで諦めるか、あるいは cutoff 後の作品をどう確保するかを、corpus 確定と同時に決める。

### 2. Context window / chunking による人工的な構造

長編を context window に分割して surprisal を計算する場合、surprisal は window 内の位置に対して系統的に減衰する。これは作品内位置に依存する周期的なアーティファクトを生み、本研究が測定対象とする temporal contour および spectral feature を直接汚染する。

confound リストの筆頭として扱い、以下を設計として固定する。

- chunk size と stride
- window 内位置の効果を除去するか（例: 各 chunk の先頭 n token を捨てる、window 内位置で回帰して残差を取る）
- chunk 境界をどう扱うか（章境界に揃えるか、固定長か）

### 3. 特徴量をどの系列上で計算するか

100 bins に resample した系列は、raw token 系列に対するローパスフィルタである。したがって burstiness、spectral slope、autocorrelation は、どの系列上で計算するかによって別物になる。

特徴量群ごとに「raw token 系列 / smoothing 後の系列 / 正規化 bin 系列」のいずれを用いるかを明示する。

### 4. 多重比較と検出力

特徴量が数十、outcome が複数あるため、探索的に検定を回すと偽陽性が確実に生じる。以下を事前に決める。

- primary hypothesis を少数に絞る（confirmatory）／それ以外は exploratory と明示する
- FDR 補正の方針
- 想定 effect size に対する必要サンプルサイズ

「negative result も成果として扱う」という基本姿勢は、この事前規定があって初めて機能する。

### 5. Goodreads の edition / work 集約

`ratings_count` は edition (`book_id`) 単位で記録され、同一作品が複数版に分散する。`work_id` 単位で集約しないと popularity を系統的に過小評価する。集約規則（版の統合、翻訳版の除外、audiobook の扱い）を決める。

### 6. 書誌情報の確定

- Oh & Schuler (2023): タイトル・掲載先が未記載
- Mıhcı (2026): 本研究の位置づけを直接左右するため、書誌情報と結論の精確な確認を優先する
