# 先行研究と、手法の出典

本研究に関係する文献を、次の2つに分けて書く。

- **先行研究**（1〜4節）: 本研究の問いに近い研究と、実験の設計に関わる研究。
- **手法とデータの出典**（5節）: 実装と実験計画（[research-plan.md](research-plan.md)）が使っている手法とデータの一次出典。

書誌を一次資料で確認できなかったものは、その旨を書く。

## 1. 物語の推移と人気・評価

本文から作った推移（感情・意味・新しさの系列）と、作品の人気や評価の関係を調べた研究。LM の予測しにくさの推移と評価を結びつけた研究と、Goodreads を従属変数にした研究は見つからなかった。

- **Toubia, Berger, Eliashberg (2021), "How quantifying the shape of stories predicts their success", PNAS 118(26): e2011695118** ([RePEc](https://ideas.repec.org/a/nas/journl/v118y2021pe2011695118.html))
  - 約50,000のテキストで、意味の進み方を speed・volume・circuitousness の3つで定量化し、成功との関係を調べた。
  - 速く進む映画・番組は好まれ、広く動く番組は好まれない、と報告している。本文と指標の定義は確認できていない。
  - 対象は映画・TV・学術論文で、小説を含まない。
- **Knight, Rocklage, Bart (2024), "Narrative reversals and story success", Science Advances 10(34): eadl2013** ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11421681/))
  - 区間ごとの VADER の感情値の系列から反転点を検出した。
  - 映画 3,713本、TV 19,339話、小説 8,663冊（Gutenberg のダウンロード数）のすべてで、反転の回数と大きさが成功と正に関係した。
- **Zimmerman (2026), "Semantic Novelty at Scale: Narrative Shape Taxonomy and Readership Prediction in 28,606 Books", arXiv:2602.20647** ([arXiv](https://arxiv.org/abs/2602.20647))
  - 段落の SBERT 埋め込みと、それより前の全段落の埋め込みの平均とのコサイン距離を、意味的な新しさとした。
  - PG19 の 28,606冊で、新しさの推移の volume（推移の分散）は読者規模と偏相関 ρ = 0.32、speed は ρ = 0.19 だった。circuitousness（総経路長 ÷ 正味の変位）は、長さを統制しない ρ = 0.41 が統制後に 0.11 に下がった。
  - 読者規模の操作的な定義は要旨に書かれていない。
- **Berger, Kim, Meyer (2021), "What Makes Content Engaging? How Emotional Dynamics Shape Success", Journal of Consumer Research 48(2): 235–250** ([doi](https://doi.org/10.1093/jcr/ucab010))
  - 連続する区切り（主な分析は500語の区切り100個）ごとの感情の値の、隣り合う区切りの差の標準偏差をボラティリティとした。
  - 映画 4,000本以上で、ボラティリティは IMDb の評価と正に関係した（b = 9.31, p < .001, 偏 η² = .034）。長さ・ジャンル・感情の平均と標準偏差・頂点・終わり・公開年・予算を統制すると係数は約3分の1になったが有意だった。区切りの数や大きさ、重なりのある窓に変えても結果は同様だった。区切りの順序を入れ替える実験でも評価が変わった。
  - オンライン記事 32,085本では、それまでに読んだ段落のボラティリティが、読み続けることと正に関係した。
  - 向きの変わる回数をボラティリティの代わりに入れると効果はなく、全体の標準偏差はボラティリティより説明力が小さかった。
- **Laurino Dos Santos, Berger (2022), "The speed of stories: Semantic progression and narrative success", Journal of Experimental Psychology: General 151(8): 1833–1842** ([doi](https://doi.org/10.1037/xge0001171))
  - 隣り合う250語の区切りの埋め込みの 1 − cos を速さとし、本文を5つの部分に分けて部分ごとに平均した。
  - 映画 4万本以上とテレビ 1万話以上で、前半が遅く後半が速いものほど評価が高かった（部分の番号に対する速さの傾きの係数 1.15, SE .29, p < .001）。公開年・上映時間・ジャンル・予算・評価数を統制し、区切りの大きさ、部分の数、埋め込みを変えても結果は同様だった。
- **Zimmerman (2026), "Semantic Novelty Trajectories in 80,000 Books: A Cross-Corpus Embedding Analysis", arXiv:2603.01791** ([arXiv](https://arxiv.org/abs/2603.01791))
  - 81,526冊（PG19 28,730冊、Books3 52,796冊）で同じ新しさを測った。
  - Books3 の読者の評価と平均の新しさの相関は r = −0.002 だった。
  - PG19 のダウンロード数と circuitousness の相関は r = +0.406 だが、著者自身が長さによる交絡を指摘しており、段落数を統制した値は報告されていない。
  - Zimmerman の2本は、どちらも単著の査読前のプレプリントである。評価（Books3）とは無相関、読者規模・ダウンロード数（PG19）とは正の相関で、従属変数によって結論が変わっている。
- **Boyd, Blackburn, Pennebaker (2020), "The narrative arc: Revealing core narrative structures through text analysis", Science Advances 6(32): eaba2196** ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7413736))
  - 約4万の物語から narrative arc を抽出した。標準的な構造に従うことが人気と関係する証拠は得られなかった。

評価や人気との関係が報告されているのは推移の変化の量と反転で、平均的な新しさや標準的な構造への準拠では、関係がないか弱かった。

## 2. 文より大きい単位の surprisal を測る手法

### 2.1 トークンの surprisal の和の問題

文の surprisal を、文のトークンの surprisal の和 Σ_t −log p(w_t | w_<t, 文脈) で求めると、内容の意外さに、次の3つが加わる。

1. **同じ内容を表す複数の言い回しへの確率の分散。** Holtzman らは、同じ概念を表す複数の表層形（例："computer" と "PC"）が確率を分け合うため、正しい答えの文字列の確率が下がる現象を surface form competition と名付けた（Holtzman, West, Shwartz, Choi, Zettlemoyer, "Surface Form Competition: Why the Highest Probability Answer Isn't Always Right", EMNLP 2021, pp. 7038–7051）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.564/))。
2. **文の長さ。**
3. **文脈と無関係な語の珍しさ。**

トークンあたりの平均にする長さの正規化は、長さへの依存を除くが、言い回しの違いは除かない。Holtzman らの比較では、多くのデータセットで後述の PMI_DC に負けた。semantic entropy の論文でも、長さの正規化が効くかどうかはデータセットによって違った（CoQA では効き、TriviaQA では効かなかった）([arXiv](https://arxiv.org/html/2302.09664v3))。

人のデータでも、単純な和は最良の集約ではなかった。

- **wrap-up 効果:** Meister らは文末で読み時間が延びる現象を調べ、先行文脈の surprisal の k 乗の和を予測子にした。k>1 が多くのデータセットで k=1 に勝ったが、差が標準誤差の範囲に収まることも多かった（Meister, Pimentel, Clark, Cotterell, Levy, "Analyzing Wrap-Up Effects through an Information-Theoretic Lens", ACL 2022 Short Papers, pp. 20–28）([ACL Anthology](https://aclanthology.org/2022.acl-short.3))。
- **UID の再検討:** 文の容認性の評定は、surprisal の総量より文の中での情報量の不均一さでよりよく予測された（Meister, Pimentel, Haller, Jäger, Cotterell, Levy, "Revisiting the Uniform Information Density Hypothesis", EMNLP 2021, pp. 963–980）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.74/))。相関係数と最適な定義は、要旨しか読めず未確認である。
- **正規化した LM の確率と容認性:** Lau, Clark, Lappin は、文長と語頻度で正規化した LM の確率（SLOR など）で容認性の評定を予測した。2015年のワークショップ版では、正規化しない対数確率と評定の相関は 0.3〜0.5 程度だった ([ISCOL2015](https://www.openu.ac.il/ISCOL2015/downloads/ISCOL2015_submission12_c_5.pdf))。ジャーナル版（Cognitive Science、2017年とされる）の数値は未確認である。

### 2.2 手法の一覧

| 手法（出典） | 定義 | 何を測るか | 計算量 |
|---|---|---|---|
| トークンの surprisal の和・平均 | Σ_t −log p(w_t \| ·)、またはそれをトークン数で割ったもの | 言い回しを含む文全体の確率 | LM の計算1回 |
| PMI_DC（Holtzman et al. 2021） | log P(y \| x, domain) − log P(y \| domain) | 文脈によって確率がどれだけ上がったか | LM の計算2回 |
| sequentiality（Sap et al. 2022） | c(s_i, h) = −(1/\|s_i\|)[log p_LM(s_i \| T) − log p_LM(s_i \| T, s_{i−h:i−1})] | 直前の h 文が、その文の予測にどれだけ寄与するか | LM の計算2回 |
| information value（Giulianelli et al. 2023） | I(Y=y \| X=x) := d(y, A_x) | 文脈から LM が生成する文と、実際の文の距離 | 1文あたり10〜100本の生成と距離の計算 |
| similarity-adjusted surprisal（Meister et al. 2024） | h_z(r) = −log Σ_{r'} z(r, r') p(r') | 実際の文と似た文すべての確率の和の −log | 標本による推定（論文では50標本） |
| semantic entropy（Kuhn et al. 2023） | SE(x) = −Σ_c p(c \| x) log p(c \| x) | 生成の分布の、意味のまとまりについての不確かさ | 10本程度の生成と、最大 M(M−1)/2 回の含意判定 |
| Ely surprise・Ely uncertainty reduction（Wilmot & Keller 2020） | S_t = (e_t − e_{t−1})²、U_t = Σ_i P(e^i_{t+1})(e_t − e^i_{t+1})² | 前者は物語の表現の1文ごとの移動量、後者は次の文の候補の表現との距離の期待値 | 前者は埋め込みのみ、後者は1文先で100候補 |
| Bayesian surprise（Kumar et al. 2023） | 予測分布の KL ダイバージェンス | 読んだ後に続きの予測がどれだけ変わったか | 語彙上で求めるなら追加の LM の計算 |

### 2.3 各手法

**文脈ありとなしの確率の差をとる手法**

- **PMI_DC:** 答えの確率から、短い領域の文字列（COPA では "because"）だけを条件にした確率を引き、答えが文脈と無関係にもっている確率の高さを除く（Holtzman et al. 2021）。
- **sequentiality:** T は物語の話題の要約、h は直前の文の数（1〜9 と全履歴を試した）、|s_i| は文の長さで、物語のスコアは文のスコアの平均である。LM は GPT-3 175B で、OpenAI-GPT と GPT-2 でも同様の結果だった（Sap, Jafarpour, Choi, Smith, Pennebaker, Horvitz, "Imagined versus Remembered Stories: Quantifying Differences in Narrative Flow", arXiv:2201.02662, 2022）([arXiv](https://arxiv.org/html/2201.02662v2))。前の研究は Sap, Horvitz, Choi, Smith, Pennebaker, "Recollection versus Imagination: Exploring Human Memory and Cognition via Neural Language Models", ACL 2020, pp. 1970–1978 ([ACL Anthology](https://aclanthology.org/2020.acl-main.178/)) である。PNAS に "Quantifying the narrative flow of imagined versus autobiographical stories" の題で掲載されたと CMU のニュースが伝えているが、巻号と DOI は未確認である。

稀な語や長い文による確率の低さは、2つの項にほぼ同じように入るので、差をとると相殺されやすい。同じ内容を表す言い回しどうしへの確率の分散は除かれない。

**代わりの文を生成して実際の文と比べる手法**

- **information value:** 文脈 x のもとで LM から生成した代わりの発話の集合 A_x と、実際の発話 y との距離 d で予測しやすさを定義する（Giulianelli, Wallbridge, Fernández, "Information Value: Measuring Utterance Predictability as Distance from Plausible Alternatives", EMNLP 2023, pp. 5633–5653）([ACL Anthology](https://aclanthology.org/2023.emnlp-main.343/))。距離には、語彙（n-gram の重なり、n=1–3）、統語（品詞の n-gram の重なり）、意味（Sentence-BERT の埋め込みのコサイン距離・ユークリッド距離）がある。距離の分布は平均か最小で要約する。代わりの発話は11のデコードの設定で生成し、集合の大きさは10〜100とした。文脈を外した値との差 C(Y=y; X=x) := I(Y=y) − I(Y=y | X=x) を context informativeness と呼ぶ。著者らは限界として、計算量が surprisal よりはるかに大きいこと、距離関数の選択肢が限られていること、英語だけで検証したことを挙げている。
- **similarity-adjusted surprisal:** z は 0〜1 の類似度で、z が恒等関数なら通常の surprisal −log p(r) になる。実際の文と似た文の確率を足し合わせてから −log をとるので、言い回しどうしに分散した確率がまとめて数えられる（Meister, Giulianelli, Pimentel, "Towards a Similarity-adjusted Surprisal Theory", EMNLP 2024）([arXiv](https://arxiv.org/pdf/2410.17676))。z = 1 − d とおくと information value と狭義単調増加の関係にあることが示され（定理1）、任意の長さの有限の文字列にそのまま拡張されると明記されている。検証は単語を単位に行い、50標本のモンテカルロ推定を使った。生態学の多様性指数（Ricotta & Szeidl 2006）にもとづく。
- **semantic entropy:** 生成した文を双方向の含意で意味のまとまりに分け、まとまりの確率 p(c | x) = Σ_{s∈c} p(s | x) についてエントロピーをとる（Kuhn, Gal, Farquhar, "Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation", ICLR 2023）([arXiv](https://arxiv.org/html/2302.09664v3))。観測した1文の意外さではなく、生成の分布の不確かさである。QA でのみ評価されている。Nature 版（Farquhar et al. 2024 とされる）の書誌は未確認である。

**文の埋め込みの変化を測る手法**

- **Wilmot & Keller (2020):** 物語の文を単位に、確率の上の量（Hale surprise S_t = −log P(e_t)、次の文の候補の分布のエントロピーの減少 U_t = H_{t−1} − H_t）と、表現の上の量（Ely surprise、Ely uncertainty reduction）を定義した（Wilmot, Keller, "Modelling Suspense in Short Stories as Uncertainty Reduction over Neural Representation", ACL 2020, pp. 1763–1788）([ACL Anthology](https://aclanthology.org/2020.acl-main.161/))。確率は文の埋め込みのコサイン類似度に softmax をかけて求めた。次の文の候補はコーパスから取り出すか top-k=50 で生成し、1文先なら100、2文先なら50、3文先なら25とした。モデルは、単語のエンコーダの上に文と物語の RNN を重ねた階層モデルで、単語のエンコーダが GPT か GPT-2 かは未確認である。Ely surprise は前の文からの変化を測り、Ely uncertainty reduction は予測した次の文からのずれを測る。この論文の Hale surprise は、事前学習した LM のトークンの surprisal の和ではない。
- **Zimmerman (2026):** 1節を参照。LM の予測分布を使わない。

**予測分布の更新量を測る手法と、出来事・結末を単位にする手法**

- **Bayesian surprise:** Kumar らは、人が付けた出来事の境界が、GPT-2 の Bayesian surprise（観測の後に予測分布がどれだけ更新されたかを KL ダイバージェンスで測ったもの）の一時的な上昇と一致し、通常の surprisal とは一致しなかったと報告した（Kumar, Goldstein, Michelmann, Zacks, Hasson, Norman, "Bayesian Surprise Predicts Human Event Segmentation in Story Listening", Cognitive Science 47(10): e13343, 2023）([dblp](https://dblp.uni-trier.de/rec/journals/cogsci/KumarGMZHN23.html))。KL の正確な定義は未確認である。
- **100-Endings:** 各文の位置でそれまでの本文から結末を100回予測させ、実際の結末と一致しない割合を文ごとの緊張の曲線とした（Sui, Zhu, Cheng, West, So, Long, Holtzman, "Spoiler Alert: Narrative Forecasting as a Metric for Tension in LLM Storytelling", arXiv:2604.09854, 2026）([arXiv](https://arxiv.org/abs/2604.09854))。一致の判定の方法と予測に使ったモデルは未確認である。
- **Sui Generis スコア:** 同じ書き出しから20本の続きを生成し、ある区間の筋が他の生成に現れる割合の負の対数を重み付きで平均した（Xu, Jojic, Rao, Brockett, Dolan, "Echoes in AI: Quantifying lack of plot diversity in LLM outputs", PNAS 122(35): e2504966122, 2025）([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12415252/))。
- **文の削除による salience:** ある文を削除したときの後続の本文の対数尤度の差で文の重要度を定義し、長編小説に適用した（Wilmot, Keller, "Memory and Knowledge Augmented Language Models for Inferring Salience in Long-Form Stories", EMNLP 2021, pp. 851–865）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.65))。15万語を超える作品で、単一の GPU で4〜6時間かかった。

## 3. 人のデータとの対応

### 3.1 評定と読み時間

Giulianelli et al. (2023) の比較では、評定と読み時間で結果が分かれた。

- **対話の自然さの評定:** Spearman 相関は、Switchboard で information value（意味の距離）−0.702 に対し surprisal の集約（k=4 の超線形和）−0.506、DailyDialog で −0.584 対 −0.457 だった。
- **往復翻訳で劣化させた文の評定:** Wikipedia の文を往復翻訳で劣化させた CLASP では、surprisal の平均（−0.559）が information value（−0.234）を上回った。
- **読み時間:** Provo（視線計測）で surprisal 0.495 対 information value 0.421、Brown（自己ペース読み）で 0.220 対 0.223 だった。surprisal に information value を加えると、すべてのコーパスで当てはまりが改善した。

surprisal では大きいモデルほど読み時間への当てはまりが悪くなるが、information value ではモデルの大きさとともに予測力が下がらなかった。

### 3.2 脳波（単語単位）

- **Giulianelli, Opedal, Cotterell (2024):** 英語の小説から取った 1,726 の標的語と文脈の組で検証した。N400 と LAN では information value、P600 と EPNP では surprisal が最も強く、予測しやすさの評定と読み時間では surprisal が最良だった（"Generalized Measures of Anticipation and Responsivity in Online Language Processing", Findings of EMNLP 2024, pp. 11648–11669）([ACL Anthology](https://aclanthology.org/2024.findings-emnlp.682/))。
- **Michaelov, Bardolph, Van Petten, Bergen, Coulson (2024):** GPT-3 の surprisal は、単語ベクトルの意味の類似度や cloze 確率より N400 をよく説明した（"Strong Prediction: Language Model Surprisal Explains Multiple N400 Effects", Neurobiology of Language）([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025652/))。
- **similarity-adjusted surprisal（Meister et al. 2024）:** 埋め込みの類似度を使った版は、Natural Stories と Dundee では surprisal を超える予測力を加えたが、Provo と Brown では加えなかった。

### 3.3 物語の評定

- **Wilmot & Keller (2020):** WritingPrompts の物語（開発用・テスト用各100話）で、5人が文ごとに suspense の変化を評定した（Krippendorff の α はテストで 0.57）。Ely uncertainty reduction（生成した候補を使うもの）は ρ = .710 で、人どうしの一致 .711 と同じ水準だった。Hale surprise は .523、Ely surprise は .504 で、Hale uncertainty reduction はほぼ無相関だった。単語の重なり・GloVe・GPT の埋め込みの類似度による基準の指標は、すべて性能が低かった。
- **Xu et al. (2025):** 物語の区間ごとの意外さの評定（3段階）と Sui Generis スコアの Spearman 相関は 0.55 で、各評定者と他の3名の平均との相関 0.38〜0.49 を上回った。言い換えた後の順位相関は、perplexity が 0.55（有意でない）、Sui Generis が 0.75（有意）だった。

物語の文ごとの意外さの評定に、事前学習した LM のトークンの surprisal の和や平均を直接当てた研究は見つからなかった。

### 3.4 否定的な結果

- **sequentiality と出来事:** 大きな出来事を含む文は sequentiality が低く、その72%が「意外」と注釈されていたが、出来事の数との相関は r = −0.08 だった（Sap et al. 2022）。
- **転換点の予測:** 映画のあらすじに5種類の転換点を注釈した TRIPOD（Papalampidi, Keller, Lapata, "Movie Plot Analysis via Turning Point Identification", EMNLP-IJCNLP 2019, pp. 1707–1717）([ACL Anthology](https://aclanthology.org/D19-1180/)) で、Wilmot & Keller (2020) の教師なしの指標のうち最良のものは、位置の事前分布だけを使う基準にも届かなかった。
- **物語の転換を測るスコア:** LitBank の60の文章で、33の LM の surprisal・KL による更新・隠れ状態の変化を評価した。局所の表層の語句だけを見る分類器が、最良の LM のスコアの2倍以上の精度で転換を順位付けし、LM のスコアから表層の特徴を回帰で除くと性能がおよそ半分になった（Tang, "EventBound-Lit: What Do Narrative Transition Scores Measure?", arXiv:2612.18339, 2026。AAAI 2027 採択と記載）([arXiv](https://arxiv.org/abs/2612.18339))。

### 3.5 モデルの大きさと文脈の長さ

- **Oh & Schuler (2023), "Why Does Surprisal From Larger Transformer-Based Language Models Provide a Poorer Fit to Human Reading Times?", TACL 11: 336–350** ([arXiv](https://arxiv.org/abs/2212.12131))
  - 大きいモデルの surprisal ほど、読み時間への当てはまりが悪い。原因は、固有名などの低頻度語を正確に予測しすぎることである。
- **Oh & Schuler (2023), "Transformer-Based Language Model Surprisal Predicts Human Reading Times Best with About Two Billion Training Tokens", Findings of EMNLP 2023**
  - 題のとおり、学習データが約20億トークンのモデルの surprisal が、読み時間に最もよく当てはまったと報告している。
- **"The Inverse Scaling Effect of Pre-Trained Language Model Surprisal Is Not Due to Data Leakage", arXiv:2506.01172**
  - 著者名は未確認。学習データの漏れのないデータで学習した 28M・70M・162M のモデルでも、大きいモデルほど当てはまりが悪くなる傾向が再現された。
- **Kuribayashi, Oseki, Brassard, Inui (2022), "Context Limitations Make Neural Language Models More Human-Like", EMNLP 2022, pp. 10421–10436** ([ACL Anthology](https://aclanthology.org/2022.emnlp-main.712/))
  - 文の中の文脈を 2-gram まで切り詰めた方が、大きい GPT-2 の読み時間への当てはまりが有意に良くなった。
  - 比べたのは文の中の文脈で、段落や物語全体の文脈ではない。

## 4. 長編小説と言語モデル

### 4.1 遠い文脈の利用

- **Sun, Krishna, Mattarella-Micke, Iyyer (2021), "Do Long-Range Language Models Actually Use Long-Range Context?", EMNLP 2021, pp. 807–822** ([ACL Anthology](https://aclanthology.org/2021.emnlp-main.62/))
  - PG-19 で、2K トークンより遠い文脈は全体の perplexity をほとんど改善しなかった。
  - 改善が残るのは、遠くから写せる稀なトークン（固有名の2つ目以降のサブワードなど）に限られた。続く128トークンを同じ本の他の箇所と区別する課題には役立たなかった。
  - 490M パラメータ・最大 8,192 トークンのモデルでの結果である。系列長 8K で PG-19 の検証用データ（約300万トークン）全体を評価すると、RTX8000 1枚で約104時間かかるため、標本に縮めた。
- **RULER（Hsieh et al. 2024, arXiv:2404.06654）** ([GitHub](https://github.com/NVIDIA/RULER))
  - リーダーボードでの有効な文脈長は、Llama3.1-8B が 32K（公称 128K）、Qwen3-8B が 64K（公称 128K）である。
- **Karpinska, Thai, Lo, Goyal, Iyyer (2024), "One Thousand and One Pairs: A 'novel' challenge for long-context language models", EMNLP 2024** ([arXiv](https://arxiv.org/abs/2406.16264))
  - 最近の英語の小説67冊についての真偽判定で、評価したオープンウェイトのモデルはどれも偶然の水準を超えなかった。

### 4.2 学習データに本文が含まれること

- **Gao et al. (2020), "The Pile: An 800GB Dataset of Diverse Text for Language Modeling", arXiv:2101.00027** ([ar5iv](https://ar5iv.labs.arxiv.org/html/2101.00027))
  - Gutenberg（PG-19）を明示的に含み、2.5エポック分の重みで学習に使っている。
  - bits per byte の定義の出典でもある。
- **Chang, Cramer, Soni, Bamman (2023), "Speak, Memory: An Archaeology of Books Known to ChatGPT/GPT-4", EMNLP 2023, pp. 7312–7327** ([ACL Anthology](https://aclanthology.org/2023.emnlp-main.453/))
  - LLM がある本をどの程度記憶しているかは、その本の抜粋が web 上に出現する頻度と対応した。記憶の程度は、固有名を伏せた抜粋から名前を当てさせる name cloze で測った。
  - 有名な作品ほど記憶されて surprisal が低くなるので、人気との関係に交絡として入る。
- **Shi et al., "Detecting Pretraining Data from Large Language Models", arXiv:2310.16789**（採録先は未確認）([arXiv](https://arxiv.org/abs/2310.16789))
  - Min-K% Prob。学習に使われていないテキストには、極端に確率の低いトークンが少数含まれやすいという仮定にもとづく。
- Llama 3.1 8B と Qwen3-8B-Base のモデルカードは、学習データの具体的な内容を開示していない。

## 5. 手法とデータの出典

### 5.1 データ

- **Goodreads:** Wan & McAuley (2018), "Item Recommendation on Monotonic Behavior Chains", RecSys 2018。Wan et al. (2019), "Fine-Grained Spoiler Detection from Large-Scale Review Corpora", ACL 2019。UCSD Goodreads Book Graph の出典で、利用時にこの2本の引用を求められている（`popularity/goodreads/`）。
- **Project Gutenberg:** 目録は `sedthh/gutenberg_english` で、論文の出典はない。本文は Gutenberg の rsync ミラーの HTML から取る（[pipeline.md](pipeline.md)）。Gutenberg の標準化コーパスとして Gerlach & Font-Clos (2020), "A Standardized Project Gutenberg Corpus for Statistical Analysis of Natural Language and Quantitative Linguistics", Entropy 22(1): 126 があるが、本研究は使っていない。

### 5.2 本文の取り出しと分割

- **フィクション・散文の判定**（`corpus/novels.py`）: 米国議会図書館の Subject Headings Manual の H 1790・H 1095・H 1800・H 1780。
- **章の目印**（`corpus/chapter_markers.py`）: Chapter Captor（Pethe, Kim, Skiena, "Chapter Captor: Text Segmentation in Novels", EMNLP 2020）の `regex_util.py`（MIT）の規則に合わせた。書誌は一次資料で未確認である。
- **文の区切り**（`corpus/sentences.py`）: Frohmann, Sterner, Vulić, Minixhofer, Schedl (2024), "Segment Any Text: A Universal Approach for Robust, Efficient and Adaptable Sentence Segmentation", EMNLP 2024（arXiv:2406.16678）。使っている `sat-12l-sm` はこの論文のモデルで、実装は wtpsplit（MIT）。

### 5.3 surprisal の計算と集計

- **surprisal を予測しにくさの指標として使うこと:** Hale (2001), "A Probabilistic Earley Parser as a Psycholinguistic Model", NAACL 2001。Levy (2008), "Expectation-based syntactic comprehension", Cognition 106(3): 1126–1177。
- **窓の分割**（`surprisal/chunking.py`）: 窓をずらしながら計算する方法は Hugging Face の perplexity のドキュメントにある慣行で、査読文献ではない。窓と文脈の長さの値は実測で決めた（[pipeline.md](pipeline.md)）。
- **言語モデル:**
  - Shliazhko et al. (2022), arXiv:2204.07580（mGPT。1.3B のモデルが文脈長 512 で学習されたことの出典）。
  - Qwen Team (2025), "Qwen3 Technical Report", arXiv:2505.09388（全サイズが約36兆トークンで学習されたことの出典）。
  - llm-jp-3 の出典は調べていない。
- **単位ごとの集計**（`surprisal/aggregate.py`）: 単位の surprisal を、連鎖律によりトークンの surprisal の和として求める。トークンをその最後の文字が属する単位に入れる扱いは Pimentel & Meister (2024) の議論に沿う。bits per byte は Gao et al. (2020)。長さで割っても長さとの相関が残ることは Keller (2004)。この3本の書誌は [pipeline.md](pipeline.md) での引用によるもので、一次資料では未確認である。

### 5.4 実験計画（[research-plan.md](research-plan.md)）

- **意味的類似度で調整した surprisal:** Meister, Giulianelli, Pimentel (2024)（2.3節）。
- **UID の仮の定義（文の中の surprisal の分散）:** Meister et al. (2021)（2.1節）。
- **振れ幅・ボラティリティ・速さの推移の測り方:** 振れ幅は Zimmerman (2026) の段落の系列、ボラティリティは Berger, Kim, Meyer (2021) の500語の区切り、速さの推移は Laurino Dos Santos, Berger (2022) の250語の区切りと5つの部分に従う（1節）。
- **反転の数と大きさの測り方:** Knight, Rocklage, Bart (2024) の補足資料「Details on Trendet Reversal Measure Construction」。1万語の重なりのある窓100個、3点の移動平均、trendet による傾向の検出、末尾に平らな20点を足すこと、同じ向きの傾向が続くときの扱い、両端を含めた反転の大きさを、ここから取った。傾向とみなす最低の長さ（trendet の `window_size`）の値は補足資料に書かれていない。trendet は A. Bartolome del Canto (2020), https://github.com/alvarobartt/trendet（`identify_all_trends` を移植した）。
- **文の長さの影響を除く理由（長さで割っても長さとの相関が残る）:** Keller (2004)。書誌は [pipeline.md](pipeline.md) での引用によるもので、一次資料では未確認である。
- **文の埋め込み:** Reimers & Gurevych (2019), "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP-IJCNLP 2019。書誌は一次資料で未確認である。
