# 文献

文献と、本研究との関係を書く。関係は2種類ある。

- **先行研究** — 同じ問いを扱った研究。何を報告しており、本研究とどこが違うか
- **手法の出典** — 実装が使っている手法の一次文献。どのコードがどれに依拠しているか

## 先行研究における位置づけ

### 最も近い先行研究: 文章の進み方と、評価や人気の関係

問いの立て方が本研究と同じで、規模も同等の研究。

- Toubia, Berger & Eliashberg (2021), "How quantifying the shape of stories predicts their success", PNAS 118(26): e2011695118
  - 約50,000テキストについて、意味的進行を speed / volume / circuitousness の3測度で定量化し、成功との関係を検討。
  - **正の結果**を報告（速く進む映画・番組は好まれ、広く動く番組は好まれない）。
  - 測度は埋め込みベースであり surprisal ではないが、「文章の進み方の形が人気を予測する」という主張の作りは本研究と同じ。

- Zimmerman (2026), "Semantic Novelty Trajectories in 80,000 Books: A Cross-Corpus Embedding Analysis"（arXiv 2603.01791、査読前）
  - 81,526冊（PG19 28,730冊 + Books3 52,796冊）。段落の埋め込みを使い、内容の新しさが本の中でどう動くかを測っている。
  - **outcome が2つあり、結果が逆向きである（§4.5）。**
    - **読者評価**（Books3）: mean novelty との相関は **r = −0.002**、事実上ゼロ。n は報告されていない。
    - **ダウンロード数**（PG19、人気の代理）: circuitousness との相関は **r = +0.406** と正。ただし著者自身が作品長による交絡を指摘し（長い本は機械的に circuitousness が高くなり、かつダウンロードも多い）、段落数を統制すると偏相関は "drops substantially" と述べている。**統制後の値は報告されていない。**
  - **したがって「この種の測度は予測しない」という一括りの否定的結果ではない。** 否定的なのは評価（rating の高さ）の側であり、人気（読者規模）の側では統制前の正の相関が報告されている。本研究は評価の高さと読者規模を別の outcome として扱う。
  - 作品長の交絡は本研究でも実測した（タグ `v0-gutenberg-report` の `docs/FINDINGS.md` 2026-08-18）。
  - 前処理は空行区切りの段落分割と5語未満の破棄。本研究は当初これに倣ったが、現在は文境界を SaT で決めている（下記「コーパスと前処理」）。

- Fudolig, Alshaabi, Cramer, Danforth & Dodds (2023), "A decomposition of book structure through ousiometric fluctuations in cumulative word-time", Humanities and Social Sciences Communications（arXiv 2208.09496）
  - 書籍構造を変動成分に分解する試み。

### surprisal と物語

- Wilmot & Keller (2020), "Modelling Suspense in Short Stories as Uncertainty Reduction over Neural Representation", ACL 2020
  - suspense を surprise（後ろ向き）と uncertainty reduction（前向き）に分けて定式化し、後者が人間判断をよく予測すると報告。
  - 本研究が測る surprisal は前者に相当し、後者は実装していない。

- Tsipidi et al. (2024), "Surprise! Uniform Information Density Isn't the Whole Story", EMNLP 2024
  - **この研究は小説を扱っていない。** コーパスは English RST Discourse Treebank、すなわち Wall Street Journal の記事で、文書長は約500トークン。
  - 文書が文脈窓に収まるため、窓分割の問題に直面していない（`the surprisal of a unit conditioned on its entire preceding context, starting from the beginning of the document`）。
  - したがって長編小説の surprisal 計算に関する方法論的先行例ではない。
  - 従属変数には3・5・7トークンの移動平均を用いている（生のトークン surprisal をそのまま使っていない）。

- Mıhcı (2026), "There Is No Aesthetic Surprisal Arc"（**書誌情報が未確認**。掲載先も識別子も控えていない）
  - **コーパスは学生エッセイ2,590本であり、小説ではない。** global "aesthetic surprisal arc" に否定的な結論を報告している。

### surprisal の解釈上の注意

- Oh & Schuler (2023), "Why Does Surprisal From Larger Transformer-Based Language Models Provide a Poorer Fit to Human Reading Times?", TACL 11: 336-350
  - 大きいモデルの surprisal は human reading time を**より悪く**予測する（inverse scaling）。原因は大モデルが稀語・固有名詞をうまく予測してしまうこと。
  - 本研究はこれまで `Qwen3-1.7B-Base` を使った。規模の比較は行っていない。

- Oh & Schuler (2023), "Transformer-Based Language Model Surprisal Predicts Human Reading Times Best with About Two Billion Training Tokens", Findings of EMNLP 2023

- "The Inverse Scaling Effect of Pre-Trained Language Model Surprisal Is Not Due to Data Leakage"（arXiv 2506.01172。**著者名を控えていない**）
  - leakage-free データで学習した 28M / 70M / 162M でも inverse scaling が再現。**汚染説を否定。**

### Goodreads データ

- Wan & McAuley (2018), "Item Recommendation on Monotonic Behavior Chains", RecSys 2018
- Wan et al. (2019), "Fine-Grained Spoiler Detection from Large-Scale Review Corpora", ACL 2019
  - UCSD Goodreads Book Graph の出典。**利用時にこの2本の引用を求められている。**

### 本研究が新しい点

Goodreads の popularity と、小説全体にわたる LLM surprisal の時間構造を結びつけた研究は見つかっていない。ただし**文章の進み方と評価や人気を結びつける研究は、上記の通り既に大規模に行われている**。新しいのは枠組みではなく、そこで surprisal を使う点である。

先行研究の結果は outcome によって向きが違う。評価（rating の高さ）の側では否定的結果があり（Zimmerman 2026）、人気（読者規模）の側では統制前の正の相関が報告されているが統制後は不明である（同）。査読済みの Toubia et al. は正の結果だが、対象が映画・TV・学術論文で小説を含まない。

## 実装が依拠する手法とその出典

コードのどこが、どの文献の手法に依拠しているかの対応表。実装を読んで一次出典を突き合わせたものであり、実装時に参照した文献の記録ではない。出典を持たない箇所はその旨を書く。

### コーパスと前処理

- **文境界**（`corpus/sentences.py`）: Frohmann, Sterner, Vulić, Minixhofer & Schedl (2024), "Segment Any Text: A Universal Approach for Robust, Efficient and Adaptable Sentence Segmentation", EMNLP 2024（arXiv 2406.16678）。使用する `sat-12l-sm` はこの論文のモデルで、実装は wtpsplit（MIT）。
- **段落分割と5語未満の破棄**: Zimmerman (2026) の前処理に合わせたもの（上記）。現行は境界を SaT で決め、5語未満でも文末記号を持つ単位は残す点が異なる。
- **コーパス**: `sedthh/gutenberg_english` は Project Gutenberg のスナップショットであり、論文出典を持たない。PG の標準化コーパスとしては Gerlach & Font-Clos (2020), "A Standardized Project Gutenberg Corpus for Statistical Analysis of Natural Language and Quantitative Linguistics", Entropy 22(1): 126 がある。本研究はこれを使っていない。

### surprisal

- **surprisal を予測困難性の指標として使うこと**: Hale (2001), "A Probabilistic Earley Parser as a Psycholinguistic Model", NAACL 2001; Levy (2008), "Expectation-based syntactic comprehension", Cognition 106(3): 1126–1177。
- **窓分割**（`surprisal/chunking.py`）: strided sliding-window は Hugging Face の perplexity ドキュメントが載せる慣行であり、査読文献ではない。窓と context_prefix の値は実測で決めたもので、出典は無い（[PIPELINE.md](PIPELINE.md)）。
- **言語モデル**: Qwen Team (2025), "Qwen3 Technical Report"（arXiv 2505.09388）。全サイズが約36兆トークンで学習という記述の出典。
- **モデル規模が測定に効くこと**: 上記 Oh & Schuler (2023) の2本。
