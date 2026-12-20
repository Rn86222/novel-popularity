# 文より大きい単位の surprisal を測る手法（文献調査）

文・発話・段落・出来事など、トークンより大きい単位について、言語モデル（LM）で予想しにくさを測る手法を調べた（2026年12月19日）。各手法の定義、人のデータとの対応、物語への適用、長編小説に適用するときの制約をまとめる。書誌を一次資料で確認できなかったものは、その旨を書く。

## 要約

- 文のトークンの surprisal の和 −log P(文 | 文脈) には、文の長さ、同じ内容を表す言い回しどうしへの確率の分散、文脈と無関係な語の珍しさが含まれる。
- これらを除く手法は、何を除くかで4つに分かれる。文脈ありとなしで確率の差をとる手法（語の珍しさを除く）、LM に代わりの文を生成させて実際の文と意味の距離を比べる手法（言い回しへの確率の分散を除く）、文の埋め込みの変化を測る手法、読んだ後の予測分布の更新量を測る手法である。
- 対話の自然さの評定と短編の文ごとの緊張感（suspense）の評定では、代わりの文との意味の距離を使う指標が、確率だけを使う指標を上回った。読み時間では、トークンの surprisal を集約した値が同等以上だった。
- 文献の結論は「和では文の意外さを表せない」ではなく、「和には長さや言い回しの成分が含まれ、意味の距離を使う指標はそれとは別の部分を説明する」である。
- LM の予測しにくさで物語の推移を測り、それを評価や人気と結びつけた研究は見つからなかった。Goodreads を従属変数にした研究も見つからなかった。
- 長編小説では、遠い文脈から得られる予測の改善はほとんどが固有名の再出現によること、パブリックドメインの小説が LM の学習データに含まれていること、代わりの文を生成する手法の計算量が大きいことが制約になる。

## 1. トークンの surprisal の和の問題

文の surprisal を、文のトークンの surprisal の和 Σ_t −log p(w_t | w_<t, 文脈) で求めると、次の3つが内容の意外さと一緒に入る。

1. **同じ内容を表す複数の言い回しへの確率の分散。** Holtzman らは、同じ概念を表す複数の表層形（例："computer" と "PC"）が確率を分け合うため、正しい答えの文字列の確率が下がる現象を surface form competition と名付けた。例として、"Whirlpool bath" はより一般的な "Bathtub" に確率を奪われ、"USA" が正解でも "U.S. of A." という稀な表層形では低い確率になる（Holtzman, West, Shwartz, Choi, Zettlemoyer, "Surface Form Competition: Why the Highest Probability Answer Isn't Always Right", EMNLP 2021, pp. 7038–7051）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.564/), [arXiv](https://arxiv.org/html/2104.08315v9))。
2. **文の長さ。** トークンが増えるたびに正の値が足される。
3. **文脈と無関係な語の珍しさ。** 文脈がなくても確率の低い語や言い回しを含む文は、和が大きくなる。

トークンあたりの平均にする長さの正規化は標準的な比較の基準で、生の確率より良い結果を出すことが多い。ただし Holtzman らの比較では、多くのデータセットで後述の PMI_DC に負けた。著者らは長さの正規化が効く理由として、各ステップで無関係な選択肢に確率が漏れる分を補正するという説と、BPE トークンの頻度がほぼ一様なのでトークン数が文脈なしの単語の対数確率の粗い近似になるという説を挙げているが、どちらも仮説にとどめている ([arXiv](https://arxiv.org/html/2104.08315v9))。semantic entropy の論文でも、長さで正規化した (1/N)Σ log p(s_i | s_<i) が有効かどうかはデータセットによって違い、CoQA では効いたが TriviaQA では効かなかった ([arXiv](https://arxiv.org/html/2302.09664v3))。長さの正規化は長さへの依存を除くが、内容の意外さと言い回しの意外さを分けるものではない。

人のデータでも、単純な和は最良の集約ではなかった。Meister らは文末で読み時間が延びる現象（wrap-up 効果）を調べ、先行文脈の surprisal を k 乗して足した inf^(k) を予測子にした。k=0 なら語数、k=1 なら surprisal の総和になる。文末・節末では inf^(k) が予測を改善し、k>0 は多くの場合 k=0（長さのみ）に勝ち、k>1 は多くのデータセットで k=1 に勝ったが、差が標準誤差の範囲に収まることも多かった（Clara Meister, Tiago Pimentel, Thomas Clark, Ryan Cotterell, Roger Levy, "Analyzing Wrap-Up Effects through an Information-Theoretic Lens", ACL 2022 Short Papers, pp. 20–28）([ACL Anthology](https://aclanthology.org/2022.acl-short.3), [arXiv](https://arxiv.org/html/2203.17213v2))。同じグループによる UID（情報量が均一に分布するという仮説）の再検討では、文の容認性の評定は、surprisal の総量より文の中での情報量の不均一さでよりよく予測された（Meister, Pimentel, Haller, Jäger, Cotterell, Levy, "Revisiting the Uniform Information Density Hypothesis", EMNLP 2021, pp. 963–980）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.74/))。この論文の相関係数と最適な k は、要旨しか読めず未確認である。古典的な容認性の研究では、Lau, Clark, Lappin が文長と語頻度で正規化した LM の確率（SLOR など）で容認性の評定を予測した。2015年のワークショップ版では、正規化しない対数確率と評定の相関は 0.3〜0.5 程度だった。ジャーナル版（Cognitive Science、2017年とされる）の数値は未確認である ([ISCOL2015 版](https://www.openu.ac.il/ISCOL2015/downloads/ISCOL2015_submission12_c_5.pdf))。

## 2. 手法

### 2.1 一覧

計算量の小さいものから順に並べる。式は原論文の記法に従う。

| 手法（出典） | 定義 | 何を測るか | 計算量 |
|---|---|---|---|
| トークンの surprisal の和・平均 | Σ_t −log p(w_t \| ·)、またはそれをトークン数で割ったもの | 言い回しを含む文全体の確率 | LM の計算1回 |
| PMI_DC（Holtzman et al. 2021） | log P(y \| x, domain) − log P(y \| domain) | 文脈によって確率がどれだけ上がったか | LM の計算2回 |
| sequentiality（Sap et al.） | c(s_i, h) = −(1/\|s_i\|)[log p_LM(s_i \| T) − log p_LM(s_i \| T, s_{i−h:i−1})] | 直前の h 文が、その文の予測にどれだけ寄与するか | LM の計算2回 |
| information value（Giulianelli et al. 2023） | I(Y=y \| X=x) := d(y, A_x) | 文脈から LM が生成する文と、実際の文の距離 | 1文あたり10〜100本の生成と距離の計算 |
| similarity-adjusted surprisal（Meister et al. 2024） | h_z(r) = −log Σ_{r'} z(r, r') p(r') | 実際の文と似た文すべての確率の和の −log | 標本による推定（論文では50標本） |
| semantic entropy（Kuhn et al. 2023） | SE(x) = −Σ_c p(c \| x) log p(c \| x) | 生成の分布の、意味のまとまりについての不確かさ | 10本程度の生成と、最大 M(M−1)/2 回の含意判定 |
| Ely surprise・Ely uncertainty reduction（Wilmot & Keller 2020） | S_t = (e_t − e_{t−1})²、U_t = Σ_i P(e^i_{t+1})(e_t − e^i_{t+1})² | 前者は物語の表現の1文ごとの移動量、後者は次の文の候補の表現との距離の期待値 | 前者は埋め込みのみ、後者は1文先で100候補 |
| Bayesian surprise（Kumar et al. 2023） | 予測分布の KL ダイバージェンス | 読んだ後に続きの予測がどれだけ変わったか | 語彙上で求めるなら追加の LM の計算 |

### 2.2 文脈ありとなしの確率の差をとる手法

PMI_DC（domain conditional PMI）は、答えの確率から、短い領域の文字列（COPA では "because"、CommonsenseQA では "the answer is:"）だけを条件にした確率を引き、答えが文脈と無関係にもっている確率の高さを除く ([arXiv](https://arxiv.org/html/2104.08315v9))。PMI は点ごとの相互情報量で、文脈を見たことで確率が何倍になったかの対数である。

物語で同じ構造を使ったのが Sap らの sequentiality である。T は物語の話題の要約、h は直前の文の数（1〜9 と全履歴を試した）、|s_i| は文の長さである。物語のスコアは文のスコアの平均で、LM は GPT-3 175B（OpenAI API）を使ったが、OpenAI-GPT と GPT-2 でも同様の結果だったと報告されている（Maarten Sap, Anna Jafarpour, Yejin Choi, Noah A. Smith, James W. Pennebaker, Eric Horvitz, "Imagined versus Remembered Stories: Quantifying Differences in Narrative Flow", arXiv:2201.02662 v2, 2022）([arXiv](https://arxiv.org/html/2201.02662v2))。前の研究は Sap, Horvitz, Choi, Smith, Pennebaker, "Recollection versus Imagination: Exploring Human Memory and Cognition via Neural Language Models", ACL 2020, pp. 1970–1978 である ([ACL Anthology](https://aclanthology.org/2020.acl-main.178/))。CMU のニュースは、本論文が PNAS に "Quantifying the narrative flow of imagined versus autobiographical stories" の題で掲載されたと伝えているが ([CMU LTI](https://www.lti.cs.cmu.edu/news-and-events/news/2023-05-11-artificial-intelligence.html))、巻号と DOI は未確認である。

この手法では、稀な語や長い文による確率の低さが2つの項にほぼ同じように入るので、差をとると相殺されやすい。一方、同じ内容を表す言い回しどうしへの確率の分散は、2つの項に同じ形で入るとは限らず、除かれない。長編小説や章を単位に sequentiality を使った研究は見つからなかった。

### 2.3 代わりの文を生成して実際の文と比べる手法

Giulianelli らの information value は、文脈 x のもとで LM から生成した代わりの発話の集合 A_x と、実際の発話 y との距離 d で予測しやすさを定義する（Mario Giulianelli, Sarenne Wallbridge, Raquel Fernández, "Information Value: Measuring Utterance Predictability as Distance from Plausible Alternatives", EMNLP 2023, pp. 5633–5653, DOI 10.18653/v1/2023.emnlp-main.343）([ACL Anthology](https://aclanthology.org/2023.emnlp-main.343/), [arXiv](https://arxiv.org/html/2310.13676))。距離は3種類ある。

- **語彙の距離:** 2つの発話が共有する異なる n-gram（n=1,2,3）の割合。
- **統語の距離:** 同じものを品詞の n-gram で求めたもの。
- **意味の距離:** Sentence-BERT の埋め込みのコサイン距離とユークリッド距離。

距離の分布は、平均（期待距離）か最小（最も近い代わりの発話までの距離）で要約する。代わりの発話は、ancestral sampling、temperature、nucleus、locally typical の計11のデコードの設定で生成し、集合の大きさは10〜100、生成は1発話で打ち切った。文脈を外した I(Y=y) := I(Y=y | X=ε) との差 C(Y=y; X=x) := I(Y=y) − I(Y=y | X=x) を context informativeness と呼ぶ。意味の距離を使えば、言い回しの違いを無視して内容の違いだけを測ることが原理的に可能である。著者らは限界として、複数の完全な発話を生成するので LM の計算1回で済む surprisal よりはるかに計算量が大きいこと、距離関数の選択肢が限られていること、英語だけで検証したことを挙げている ([arXiv](https://arxiv.org/html/2310.13676))。

Meister, Giulianelli, Pimentel は、生態学の多様性指数（Ricotta & Szeidl 2006）をもとに similarity-adjusted surprisal h_z(r) = −log Σ_{r'} z(r, r') p(r') を定義した（"Towards a Similarity-adjusted Surprisal Theory", EMNLP 2024）([arXiv](https://arxiv.org/pdf/2410.17676))。z は 0〜1 の類似度で、z が恒等関数（自分自身とだけ類似度1）なら通常の surprisal −log p(r) になる。実際の文と似た文すべての確率を足し合わせてから −log をとるので、同じ内容を表す言い回しどうしに分散した確率がまとめて数えられる。著者らは、z = 1 − d とおくと information value と similarity-adjusted surprisal が狭義単調増加の関係にあることを示し（定理1）、この結果が任意の長さの有限の文字列にそのまま拡張されると明記している。検証は単語を単位に行い、語彙全体の和の計算が重い場合は50標本のモンテカルロ推定を使った。

Kuhn らの semantic entropy は、生成した文を双方向の含意（2文が互いに相手を含意するかを NLI モデルで判定する）で意味のまとまりに分け、まとまりの確率 p(c | x) = Σ_{s∈c} p(s | x) についてエントロピーをとる（Lorenz Kuhn, Yarin Gal, Sebastian Farquhar, "Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation", ICLR 2023。採録先は arXiv のコメント欄による）([arXiv](https://arxiv.org/html/2302.09664v3))。これは観測した1文の意外さではなく、生成の分布の不確かさである。観測した文が属するまとまりの確率の −log をとれば意味についての surprisal になり、similarity-adjusted surprisal で z を含意の有無（0か1）にした場合にあたる。著者らは QA だけで評価しており、要約などは今後の課題としている。物語の文では双方向に含意し合う同義の文がほとんど生成されないため、まとまりがほぼ1文ずつになり、通常の surprisal に近づくと考えられる（この点は文献にある主張ではなく推論である）。Nature 版（Farquhar et al. 2024 とされる）の書誌は未確認である。

### 2.4 文の埋め込みの変化を測る手法

Wilmot と Keller は、物語の文を単位に、意外さを確率の上の量と表現（ベクトル）の上の量に分けた（David Wilmot, Frank Keller, "Modelling Suspense in Short Stories as Uncertainty Reduction over Neural Representation", ACL 2020, pp. 1763–1788, DOI 10.18653/v1/2020.acl-main.161）([ACL Anthology](https://aclanthology.org/2020.acl-main.161/))。

- **確率の上の量:** Hale surprise S_t = −log P(e_t) と、次の文の候補の分布のエントロピーの減少 U_t = H_{t−1} − H_t。
- **表現の上の量:** Ely surprise S_t = (e_t − e_{t−1})² は、文脈を含む物語の表現が1文でどれだけ動いたかを表す。Ely uncertainty reduction U_t = Σ_i P(e^i_{t+1})(e_t − e^i_{t+1})² は、次の文の候補の表現との距離の期待値である。

確率は文の埋め込みのコサイン類似度に softmax をかけて求め、次の文の候補はコーパスから取り出すか、top-k=50 で生成した。候補の数は、1文先なら各ステップ100、2文先なら50、3文先なら25に減らした。著者らは、先読みの長さに対して生成の計算量が指数的に増えるためだと書いている ([本文 PDF](https://aclanthology.org/2020.acl-main.161.pdf))。モデルは、単語のエンコーダの上に文の RNN と物語の RNN を重ねた階層モデルである。単語のエンコーダと候補の生成器が GPT か GPT-2 かは未確認である ([ar5iv](https://ar5iv.labs.arxiv.org/html/2004.14905))。

Ely surprise は予測からのずれではなく前の文からの変化を測る量である。予測した次の文からのずれを測るのは、Ely uncertainty reduction と、意味の距離を使う information value である。また、この論文の Hale surprise は、物語のために学習した階層モデルが文の埋め込みに付けた確率にもとづく量で、事前学習した LM のトークンの surprisal の和ではない。

書籍の規模で埋め込みを使った研究として、Zimmerman は、段落の SBERT 埋め込みと、それより前の全段落の埋め込みの平均とのコサイン距離を意味的な新しさ（semantic novelty）とし、PG19 の数万冊に適用した ([arXiv 2602.20647](https://arxiv.org/abs/2602.20647), [arXiv 2603.01791](https://arxiv.org/abs/2603.01791))。LM の予測分布を使わないので、surprisal とは別の量である。

### 2.5 予測分布の更新量を測る手法と、出来事・結末を単位にする手法

Kumar らは GPT-2 の次の単語の分布から予測誤差の系列を作り、人が付けた出来事の境界が、Bayesian surprise（観測の後に予測分布がどれだけ更新されたかを KL ダイバージェンスで測ったもの）の一時的な上昇と一致し、通常の surprisal とは一致しなかったと報告した（Manoj Kumar, Ariel Goldstein, Sebastian Michelmann, Jeffrey M. Zacks, Uri Hasson, Kenneth A. Norman, "Bayesian Surprise Predicts Human Event Segmentation in Story Listening", Cognitive Science 47(10), e13343, 2023）([Princeton](https://collaborate.princeton.edu/en/publications/bayesian-surprise-predicts-human-event-segmentation-in-story-list/), [dblp](https://dblp.uni-trier.de/rec/journals/cogsci/KumarGMZHN23.html))。前の CogSci 2022 の発表でも、境界は KL の一時的な増加と結びついていた ([eScholarship](https://escholarship.org/uc/item/12c888dt))。どの位置の分布どうしの KL を何語先まで見たかという正確な定義は、本文を読めず未確認である。確率の上のエントロピーの減少（Hale 2006 の指標を Frank 2013 にならって文単位・表層の文字列上で求めたもの）は、Wilmot & Keller の suspense の予測では一貫して性能が低かった ([PDF](https://aclanthology.org/2020.acl-main.161.pdf))。

さらに大きい単位では、生成を使う2つの指標がある。

- **100-Endings:** Sui らは、各文の位置でそれまでの本文だけから結末を100回予測させ、実際の結末と一致しない割合を文ごとの緊張の曲線とした（Peiqi Sui, Yutong Zhu, Tianyi Cheng, Peter West, Richard Jean So, Hoyt Long, Ari Holtzman, "Spoiler Alert: Narrative Forecasting as a Metric for Tension in LLM Storytelling", arXiv:2604.09854, 2026）([arXiv](https://arxiv.org/abs/2604.09854))。一致の判定の方法と予測に使ったモデルは未確認である。
- **Sui Generis スコア:** Xu らは、同じ書き出しから20本の続きを生成し、ある区間の筋が他の生成に現れる割合の負の対数を重み付きで平均した。トークンの確率は使わない（Weijia Xu, Nebojsa Jojic, Sudha Rao, Chris Brockett, Bill Dolan, "Echoes in AI: Quantifying lack of plot diversity in LLM outputs", PNAS 122(35), e2504966122, 2025）([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12415252/))。

Wilmot と Keller の続編は、ある文を削除したときの後続の本文の、長さで正規化した平均対数尤度の差（文あり − 文なし）で文の salience（重要度）を定義し、長編小説に適用した（"Memory and Knowledge Augmented Language Models for Inferring Salience in Long-Form Stories", EMNLP 2021, pp. 851–865）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.65), [ar5iv](https://ar5iv.labs.arxiv.org/html/2109.03754))。

## 3. 人のデータとの対応

### 3.1 評定と読み時間

最も直接の比較は、Giulianelli らの2023年の論文にある。

- **対話の自然さの評定:** 文脈の後に置いた次の発話の候補の自然さを1〜5で評定したデータで、各指標の最良の変種の Spearman 相関は、Switchboard で information value（意味の距離）−0.702 に対し surprisal の集約（k=4 の超線形和）−0.506、DailyDialog で −0.584 対 −0.457 だった。
- **往復翻訳で劣化させた文の評定:** Wikipedia の文を往復翻訳で劣化させた CLASP では逆で、surprisal の平均が −0.559 で、information value（統語の距離）の −0.234 を上回った。
- **読み時間:** 視線計測の Provo では surprisal の分散 0.495 対 information value（統語の距離）0.421、自己ペース読みの Brown では 0.220 対 0.223 で、ほぼ同等だった ([arXiv](https://arxiv.org/abs/2310.13676))。

混合効果モデルでは、最良の surprisal の予測子に information value を加えると、すべてのコーパスで当てはまりが改善し、改善の大部分は意味の距離によるものだった。対話の自然さでは、context informativeness の説明力が文脈なしの information value のほぼ2倍だった。CLASP では文脈なしの推定の方が強く、著者らは、往復翻訳による表層の不自然さに評定が引きずられたと解釈している。刺激の表層が不自然なら表層の確率が効き、表層が自然なら意味の水準の指標が差をとらえる、という結果である。小説の本文は後者に近いと考えられるが、小説で直接確かめた研究はない。また、surprisal では大きいモデルほど読み時間への当てはまりが悪くなる傾向が知られているが、information value の予測力はパラメータ数とともに下がらなかった（モデル間の差は一貫しないとも書かれている）。

### 3.2 脳波（単語単位）

Giulianelli, Opedal, Cotterell は、surprisal を「次の単位が来た後の反応」を測る responsive な指標と「来る前の不確かさ」を測る anticipatory な指標の特殊な場合として一般化し、英語の小説から取った 1,726 の標的語と文脈の組で検証した（"Generalized Measures of Anticipation and Responsivity in Online Language Processing", Findings of EMNLP 2024, pp. 11648–11669）([ACL Anthology](https://aclanthology.org/2024.findings-emnlp.682/), [arXiv](https://arxiv.org/html/2409.10728v2))。N400（意味的な予期の違反で生じる脳波の成分）と LAN では information value が最も強く、P600 と EPNP では surprisal が上回り、予測しやすさの評定と読み時間では surprisal が最良の responsive な指標だった。標的は次の語で、文全体ではない。

similarity-adjusted surprisal は、Natural Stories と Dundee では埋め込みの類似度を使った版が surprisal を超える予測力を加えたが、Provo と Brown では加えなかった。刺激が長い（談話の文脈が広い）データセットほど予測力が高い傾向だった ([arXiv](https://arxiv.org/pdf/2410.17676))。後続の "Incremental Alternative Sampling as a Lens into the Temporal and Representational Resolution of Linguistic Prediction"（Giulianelli, Wallbridge, Cotterell, Fernández）は PsyArXiv のプレプリント（doi 10.31234/osf.io/fhp84）として確認できる ([Sciety](https://sciety.org/articles/activity/10.31234/osf.io/fhp84_v2))。Journal of Memory and Language 148 (2026) に掲載されたという情報と、複数の文からなる刺激では予測の先読みの長さを7まで伸ばすほど自己ペース読みの予測力が上がったという結果は、二次資料でしか確認しておらず未確認である ([linglib](https://hawkrobe.github.io/linglib/docs/Linglib/Phenomena/Processing/Studies/GiulianelliEtAl2026.html))。

単語単位の N400 については、GPT-3 の surprisal が、単語ベクトルの意味の類似度や cloze 確率より N400 をよく説明したという報告もある（Michaelov, Bardolph, Van Petten, Bergen, Coulson, "Strong Prediction: Language Model Surprisal Explains Multiple N400 Effects", Neurobiology of Language, 2024）([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025652/))。比べた指標の範囲が違うので矛盾とは言えないが、結論は一つに定まっていない。

### 3.3 物語の評定

短編の文ごとの suspense の評定では、Ely uncertainty reduction（生成した候補を使うもの）が ρ = .710 で、人どうしの一致 .711 と同じ水準だった。Hale surprise は .523、Ely surprise は .504 で、Hale uncertainty reduction はほぼ無相関だった。データは WritingPrompts の開発用・テスト用各100話（25〜75文）で、5人の評定者が文ごとに suspense の変化を5段階で評定した。Krippendorff の α はテストで 0.57 である。単語の重なり・GloVe の類似度・GPT の埋め込みの類似度による基準の指標はすべて性能が低く、感情価による重み付けは常に性能を下げた ([PDF](https://aclanthology.org/2020.acl-main.161.pdf), [ar5iv](https://ar5iv.labs.arxiv.org/html/2004.14905))。対話の自然さと物語の suspense という独立した2つの研究で、代わりの続きを用意して意味の表現の上で距離をとる指標が、確率だけを使う指標より強いという同じ向きの結果が出ている。

物語の区間ごとの意外さの評定（予想どおり・中立・意外の3段階）では、Sui Generis スコアと平均評定の Spearman 相関が 0.55 で、各評定者と他の3名の平均との相関 0.38〜0.49 を上回った。10話で行った言い換えへの頑健性の検査では、言い換えた後の順位相関が perplexity で 0.55（有意でない）、Sui Generis で 0.75（有意）で、表層を変えると perplexity の順位が崩れることを示した ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12415252/))。物語の文ごとの意外さの評定に、事前学習した LM のトークンの surprisal の和や平均を直接当てた研究は見つからなかった。

### 3.4 否定的な結果

- **sequentiality と出来事:** 大きな出来事を含む文は sequentiality が低く（文脈から予測しにくく）、その72%が「意外」と注釈されていたが、realis の出来事の数との相関は r = −0.08 と小さかった ([arXiv](https://arxiv.org/html/2201.02662v2))。
- **転換点の予測:** 映画のあらすじに5種類の転換点を注釈した TRIPOD（Papalampidi, Keller, Lapata, "Movie Plot Analysis via Turning Point Identification", EMNLP-IJCNLP 2019, pp. 1707–1717）([ACL Anthology](https://aclanthology.org/D19-1180/)) で、Wilmot & Keller の教師なしの指標のうち最良のものは DD 7.78 で、位置の事前分布だけを使う理論上の基準 7.47 にも届かなかった（値が小さいほど良い）([ar5iv](https://ar5iv.labs.arxiv.org/html/2004.14905))。
- **物語の転換を測るスコア:** Tang は LitBank の60の文章・1,301の文の間で、33のオープンウェイトの LM の surprisal・KL による更新・隠れ状態の変化を評価した。局所の表層の語句だけを見る分類器が、最良の LM のスコアの2倍以上の精度で転換を順位付けし、LM のスコアから表層の特徴を回帰で除くと性能がおよそ半分になった（Yupeng Tang, "EventBound-Lit: What Do Narrative Transition Scores Measure?", arXiv:2612.18339, 2026。AAAI 2027 採択と記載）([arXiv](https://arxiv.org/abs/2612.18339))。単位を大きくした指標でも、章見出しや場面の転換を示す決まった語句のような表層の手がかりを拾っている可能性を統制する必要がある。

## 4. 物語の推移と評価・人気の関係

LM の予測しにくさで物語の推移を測り、評価と結びつけた研究は見つからなかった。近い研究は、感情や埋め込みの推移を使っている。

- **感情の推移の反転:** Knight, Rocklage, Bart は、区間ごとの VADER の感情値の系列から反転点を検出し、映画 3,713本、TV 19,339話、小説 8,663冊（Gutenberg のダウンロード数）のすべてで、反転の回数と大きさが成功と正に関係したと報告した（"Narrative reversals and story success", Science Advances 10(34), eadl2013, 2024）([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11421681/))。
- **意味的な新しさの推移と読者規模:** Zimmerman は PG19 の 28,606冊で、意味的な新しさの推移の volume（推移の分散）が読者規模と偏相関 ρ = 0.32、speed が ρ = 0.19 を示し、circuitousness（総経路長 ÷ 正味の変位）は長さを統制しない ρ = 0.41 が統制後に 0.11 に下がったと報告した（W. Frederick Zimmerman, "Semantic Novelty at Scale: Narrative Shape Taxonomy and Readership Prediction in 28,606 Books", arXiv:2602.20647, 2026）([arXiv](https://arxiv.org/abs/2602.20647))。読者規模の操作的な定義は要旨に書かれていない。
- **意味的な新しさと質の評価:** 同じ著者の別の論文では、新しさと読者の質の評価はほぼ無相関（r = −0.002）だった（"Semantic Novelty Trajectories in 80,000 Books: A Cross-Corpus Embedding Analysis", arXiv:2603.01791, 2026）([arXiv](https://arxiv.org/abs/2603.01791))。Zimmerman の2本は、どちらも単著の arXiv のプレプリントで、査読の状況は不明である。
- **標準的な構造への準拠:** Boyd, Blackburn, Pennebaker は約4万の物語から narrative arc を抽出したが、標準的な構造に従うことが人気と関係する証拠は得られなかった（"The narrative arc: Revealing core narrative structures through text analysis", Science Advances 6(32), eaba2196, 2020）([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7413736))。
- **Toubia, Berger, Eliashberg:** "How quantifying the shape of stories predicts their success", PNAS 118(26), e2011695118, 2021 ([RePEc](https://ideas.repec.org/a/nas/journl/v118y2021pe2011695118.html)) の結果の向きは、検索結果の要約でしか確認しておらず未確認である。

評価や人気との関係が報告されているのは、推移の変化の量と反転の数で、平均的な新しさや標準的な構造への準拠では関係がないか弱かった。Zimmerman の2本は同じ PG19 で、従属変数によって結論が変わっており、長さとの交絡も大きい。Goodreads を従属変数にした研究は見つからなかった。

## 5. 長編小説に適用するときの制約

### 5.1 遠い文脈の利用

Sun らは PG-19 で、2K トークンより遠い文脈は全体の perplexity をほとんど改善せず、改善が残るのは遠くから写せる稀なトークン（固有名の2つ目以降のサブワードなど）に限られ、文単位の予測課題（続く128トークンを同じ本の他の箇所と区別する）には役立たなかったと報告した（Sun, Krishna, Mattarella-Micke, Iyyer, "Do Long-Range Language Models Actually Use Long-Range Context?", EMNLP 2021, pp. 807–822）([ACL Anthology](https://aclanthology.org/2021.emnlp-main.62/), [PDF](https://aclanthology.org/2021.emnlp-main.62.pdf))。遠い文脈の効果は小説で最も大きかったが、これは 490M パラメータ・最大 8,192 トークンのモデルでの結果で、現在の 8B 程度・128K トークンのモデルで同じ分析をした一次文献は見つからなかった。

現在のモデルについては、RULER のリーダーボードで Llama3.1-8B の有効な文脈長は公称の 128K に対して 32K、Qwen3-8B は 64K とされている ([GitHub NVIDIA/RULER](https://github.com/NVIDIA/RULER), [arXiv](https://arxiv.org/abs/2404.06654))。最近の英語の小説67冊についての真偽判定の課題 NoCha では、評価したオープンウェイトのモデルはどれも偶然の水準を超えなかった（Karpinska, Thai, Lo, Goyal, Iyyer, "One Thousand and One Pairs: A 'novel' challenge for long-context language models", EMNLP 2024）([arXiv](https://arxiv.org/abs/2406.16264))。Qwen3-8B-Base のもともとの文脈長は 32,768 で、128K はモデルカードの外の拡張による ([Hugging Face](https://huggingface.co/Qwen/Qwen3-8B-Base))。

これらから、小説全体を文脈にしたトークンの surprisal の章や本の単位での変動は、登場人物の名前の初出・再出現や語彙の繰り返しに強く左右されると予想される。人のデータでは、文の中の文脈を 2-gram まで切り詰めた方が、大きい GPT-2 の読み時間への当てはまりが有意に良くなった（Kuribayashi, Oseki, Brassard, Inui, "Context Limitations Make Neural Language Models More Human-Like", EMNLP 2022, pp. 10421–10436）([ACL Anthology](https://aclanthology.org/2022.emnlp-main.712/))。大きいモデルほど読み時間への当てはまりが悪く、その原因は固有名などの低頻度語を正確に予測しすぎることにあるという分析もある（Byung-Doh Oh, William Schuler, "Why Does Surprisal From Larger Transformer-Based Language Models Provide a Poorer Fit to Human Reading Times?", TACL。巻と年は未確認）([arXiv](https://arxiv.org/abs/2212.12131))。ただし Kuribayashi らの「全文脈」は文の中の文脈で、段落や物語全体を文脈にした場合としない場合とで文単位の指標の人のデータへの当てはまりを比べた研究は確認できなかった。読み時間の結果から談話の文脈が不要だと推論することはできない。

### 5.2 学習データに本文が含まれること

Gutenberg（PG-19）は The Pile に明示的に含まれ、2.5エポック分の重みで学習に使われている（Gao et al., "The Pile: An 800GB Dataset of Diverse Text for Language Modeling", arXiv:2101.00027）([ar5iv](https://ar5iv.labs.arxiv.org/html/2101.00027))。Llama 3.1 8B（約15T トークン）と Qwen3-8B-Base（約36T トークン）のモデルカードは、学習データの具体的な内容を開示していない ([Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B), [Qwen3](https://huggingface.co/Qwen/Qwen3-8B-Base))。Chang らは、LLM がある本をどの程度記憶しているかが、その本の抜粋が web 上に出現する頻度と対応すると報告した（Chang, Cramer, Soni, Bamman, "Speak, Memory: An Archaeology of Books Known to ChatGPT/GPT-4", EMNLP 2023, pp. 7312–7327）([ACL Anthology](https://aclanthology.org/2023.emnlp-main.453/))。有名な作品ほど記憶されて surprisal が低くなるので、人気から記憶を経て surprisal が低くなるという経路が、人気との関係に交絡として入る。本ごとの記憶の程度を測る方法として、固有名を伏せた抜粋から名前を当てさせる name cloze（Chang et al.）と、学習に使われていないテキストには極端に確率の低いトークンが少数含まれやすいという仮定にもとづく Min-K% Prob（Shi et al., "Detecting Pretraining Data from Large Language Models", arXiv:2310.16789。採録先は未確認）([arXiv](https://arxiv.org/abs/2310.16789)) がある。

### 5.3 計算量

計算量について論文に書かれている数値は少ない。

- **Sun らの評価:** 系列長 8K・1窓あたり予測対象10トークンで PG-19 の検証用データ（約300万トークン）全体を評価すると、RTX8000 1枚で約104時間かかるため、標本に縮めた ([PDF](https://aclanthology.org/2021.emnlp-main.62.pdf))。
- **Wilmot & Keller 2021:** 15万語を超える作品で、すべての機能を有効にした推論に単一の GPU で通常4〜6時間かかった ([ar5iv](https://ar5iv.labs.arxiv.org/html/2109.03754))。
- **Giulianelli らの information value:** 平均にもとづく推定は、代わりの発話の集合が50未満でもデコードの設定の間で相関が0.8を超え、読み時間のコーパスでは集合の大きさの影響が有意でなかった ([ar5iv](https://ar5iv.labs.arxiv.org/html/2310.13676))。代わりの発話の数を減らせる根拠になる。

代わりの文を生成する手法の計算量は、単位の数 × 生成する本数 × 1本の長さに比例し、LM の計算1回で済むトークンの surprisal より大きい。手元の GPU（RTX A6000）での実際の処理速度は、報告が見つからず、実測が必要である。

## 6. まとめ

トークンの surprisal の和が文の内容の意外さを表さないという問題は、文献でも扱われている。各手法は何を除くかで分かれる。

| 除くもの | 方法 |
|---|---|
| 長さ | 正規化する |
| 文脈と無関係な語の珍しさ | 文脈ありとなしの差をとる |
| 同じ内容を表す言い回しへの確率の分散 | 代わりの文を生成して意味の距離をとる |

人の意外さや緊張感の評定には、意味の距離を使う指標がよく対応したが、計算量は大きい。小説の文の意外さを人のデータで直接確かめた研究はない。

評価や人気との関係を調べるときには、手法の選択とは別に、2つの交絡が問題になる。有名な作品ほど学習データで記憶されて surprisal が低くなることと、表層の手がかり（固有名の再出現、場面の転換を示す決まった語句、長さ）である。EventBound-Lit と Sun らの結果は、単位を大きくした指標でも、これらを統制しなければ筋ではなく表層を測ってしまうことを示している。評価や人気との関係が報告されてきたのは、推移の平均ではなく、変化の量と反転である。
